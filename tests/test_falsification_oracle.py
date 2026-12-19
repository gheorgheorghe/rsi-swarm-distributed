"""Independent Falsification Oracle for Project B (Distributed ADMM + ISSf-HOCBF-QP + 6-DOF Quadrotor).

Derived strictly from the frozen specification documents:
  - docs/physics_charter.md
  - docs/interfaces.md

Zero solver internals are copied from `src/` or `baselines/`. Every physical and
algorithmic check uses an independently implemented reference formula:
  - Direct dense N x N linear algebra for exact MVDR + Projected-3D CMT
  - Independent scalar-first Hamilton quaternion arithmetic & exp-map
  - Independent Leishman momentum-theory hover power & wake decay
  - Independent spherical-manifold (R = 80 m) Nyquist array factor & Parseval integral
  - Independent Gilbert-Elliott Markov chain & Cholesky spatial wind kernel checks
  - Independent negative / breakdown tests verifying the suite is NOT vacuous
"""

from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from src.types import SimConfig, SwarmState6DOF
from src.quadrotor_6dof import (
    accel_to_desired_attitude,
    antenna_positions_and_axes,
    compute_downwash_accel,
    compute_nyquist_psl_db,
    exact_steering_vec_6dof,
    quat_exp_integrate,
    quat_mul,
    quat_to_rotmat,
    step_quadrotor_6dof,
)
from src.comm_channel import (
    build_lossy_graph_and_sync_tree,
    make_isotropic_3d_template,
    sample_lca_clock_phases,
    step_spatial_wind_cholesky,
    update_gilbert_elliott,
)
from src.issf_hocbf_qp import solve_issf_hocbf_qp_agent
from src.admm_beamformer import build_local_cmt_factors, solve_consensus_admm_mvdr
from src.runner import (
    _COMPRESSED_BF_PRESETS,
    _CompressedADMMBeamformer,
    make_regime_config,
    run_rollout,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Independent Reference Implementations (derived directly from physics_charter.md)
# ---------------------------------------------------------------------------


def _ref_quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Independent scalar-first Hamilton product [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _ref_quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Independent SO(3) rotation matrix from scalar-first unit quaternion."""
    qw, qx, qy, qz = q / np.linalg.norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _ref_euler_axis_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * axis)], dtype=np.float64)


def _ref_spherical_steering(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    uv: tuple[float, float],
    range_m: float | None,
    k0: float,
) -> np.ndarray:
    """Independent 6-DOF steering vector (near-field spherical if range_m is set, else far-field plane wave)."""
    u, v = uv
    w_dir = math.sqrt(max(1.0 - u * u - v * v, 0.0))
    if range_m is None:
        k_hat = np.broadcast_to(np.array([[u, v, w_dir]], dtype=np.float64), p_ant.shape)
        cos_theta = np.einsum("ij,ij->i", k_hat, z_axes)
        gain = np.power(np.maximum(0.05, cos_theta), 0.75)
        phase = k0 * (p_ant @ np.array([u, v, w_dir], dtype=np.float64))
        return gain * np.exp(1j * phase)
    r_t = range_m * np.array([u, v, w_dir], dtype=np.float64)
    diffs = r_t[None, :] - p_ant  # (N, 3)
    dists = np.linalg.norm(diffs, axis=1)
    k_hat = diffs / dists[:, None]
    cos_theta = np.einsum("ij,ij->i", k_hat, z_axes)
    gain = np.power(np.maximum(0.05, cos_theta), 0.75)
    return gain * np.exp(1j * k0 * (range_m - dists))


def _ref_ruze_coherence(hops: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Independent decentralized marginal Ruze coherence factor c_i (Charter Eq. 3.3)."""
    k0 = 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms
    c = np.zeros(len(hops), dtype=np.float64)
    mask = hops >= 0
    var_i = cfg.sigma_base_rad**2 + hops[mask] * cfg.sigma_hop_rad**2 + (k0 * cfg.sigma_pos_m) ** 2
    c[mask] = np.exp(-0.5 * var_i)
    return c


def _ref_dense_mvdr_cmt(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    hops: np.ndarray,
    target_uv: tuple[float, float],
    jammers_uv: list[tuple[float, float]],
    cfg: SimConfig,
    jammer_range_m: float | None = None,
    jammer_z_axes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Independent exact dense N x N MVDR + Projected-3D CMT reference (Charter Section 5.1).

    Target uses near-field spherical steering at R = target_range_m (80 m) with 6-DOF z_axes.
    Jammers default to far-field plane waves (jammer_range_m=None) matching runner.py / Paper #2,
    and jammer_z_axes defaults to upright [0, 0, 1] matching frozen build_local_cmt_factors signature.
    """
    n = p_ant.shape[0]
    k0 = 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms
    a_s = _ref_spherical_steering(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    z_j = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (n, 1)) if jammer_z_axes is None else jammer_z_axes
    c = _ref_ruze_coherence(hops, cfg)
    alpha = 0.5 * (k0 * cfg.cmt_sigma_u) ** 2

    d_vec = np.full(n, 1.0 + cfg.diag_load_sigma2, dtype=np.float64)
    R_cmt = np.zeros((n, n), dtype=np.complex128)
    for u_m, v_m in jammers_uv:
        w_m = math.sqrt(max(1.0 - u_m * u_m - v_m * v_m, 1e-12))
        a_j = _ref_spherical_steering(p_ant, z_j, (u_m, v_m), jammer_range_m, k0)
        d_vec += cfg.jammer_inr_lin * (1.0 - c * c) * (np.abs(a_j) ** 2)
        bx = p_ant[:, 0] - (u_m / w_m) * p_ant[:, 2]
        by = p_ant[:, 1] - (v_m / w_m) * p_ant[:, 2]
        dx = bx[:, None] - bx[None, :]
        dy = by[:, None] - by[None, :]
        T_m = np.exp(-alpha * (dx * dx + dy * dy))
        c_m = c * a_j
        R_cmt += cfg.jammer_inr_lin * (np.outer(c_m, np.conj(c_m)) * T_m)

    R_full = np.diag(d_vec) + R_cmt
    R_inv_a = np.linalg.solve(R_full, a_s)
    denom = np.vdot(a_s, R_inv_a)
    w_opt = R_inv_a / denom
    sinr_lin = cfg.target_snr_lin * (abs(np.vdot(w_opt, a_s)) ** 2) / float(np.real(np.vdot(w_opt, R_full @ w_opt)))
    sinr_db = 10.0 * math.log10(max(sinr_lin, 1e-15))
    return w_opt, R_full, a_s, sinr_db


def _ref_eval_sinr_db(
    w: np.ndarray,
    a_s: np.ndarray,
    R_full: np.ndarray,
    snr_lin: float,
) -> float:
    num = snr_lin * (abs(np.vdot(w, a_s)) ** 2)
    den = float(np.real(np.vdot(w, R_full @ w)))
    return 10.0 * math.log10(max(num / max(den, 1e-15), 1e-15))


def _make_static_connected_scenario(seed: int = 42, comm_range_m: float = 5.0):
    pos = make_isotropic_3d_template(24, radius_xy=4.5, z_half=1.85, d_xy=1.50, d_z=2.60, seed=seed)
    n = pos.shape[0]
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
    # Give slight non-trivial attitude tilts to test lever-arm & boresight coupling
    rng = np.random.default_rng(seed)
    for i in range(n):
        axis = rng.normal(size=3)
        quat[i] = _ref_euler_axis_quat(axis, rng.uniform(0.0, 0.12))
    vel = np.zeros_like(pos)
    omega = np.zeros_like(pos)
    alive = np.ones(n, dtype=bool)
    thrust = np.full(n, 1.8 * 9.81, dtype=np.float64)
    dw = np.zeros_like(pos)
    state = SwarmState6DOF(pos=pos, vel=vel, quat=quat, omega=omega, alive=alive, thrust_n=thrust, downwash_acc=dw)
    p_ant, z_axes = antenna_positions_and_axes(state, (0.0, 0.0, -0.06))
    cfg = SimConfig(comm_range_m=comm_range_m, packet_drop_prob=0.0, directed_loss=False)
    ge_bad = np.zeros((n, n), dtype=bool)
    adj, hops, parent, root_idx, lam2 = build_lossy_graph_and_sync_tree(pos, ge_bad, cfg, step=0)
    target_uv = (0.12, -0.08)
    jammers_uv = [(0.35, 0.15), (-0.28, 0.30), (0.05, -0.42)]
    return state, p_ant, z_axes, adj, hops, lam2, target_uv, jammers_uv, cfg


def _make_hover_state(pos: np.ndarray, mass_kg: float = 1.8, g: float = 9.81) -> SwarmState6DOF:
    n = pos.shape[0]
    return SwarmState6DOF(
        pos=pos.astype(np.float64).copy(),
        vel=np.zeros((n, 3), dtype=np.float64),
        quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n, 1)),
        omega=np.zeros((n, 3), dtype=np.float64),
        alive=np.ones(n, dtype=bool),
        thrust_n=np.full(n, mass_kg * g, dtype=np.float64),
        downwash_acc=np.zeros((n, 3), dtype=np.float64),
    )


def _ref_hover_power_w(cfg: SimConfig) -> float:
    """Exact Leishman momentum theory hover power per UAV (Charter Eq. 1.1 / 2.3)."""
    weight = cfg.mass_kg * cfg.gravity_ms2
    return (weight**1.5) / (cfg.rotor_fm * math.sqrt(2.0 * cfg.air_rho_kgm3 * cfg.rotor_disk_area_m2))


def _ref_push_sum_step(s: np.ndarray, w: np.ndarray, adj_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent column-stochastic Push-Sum update where adj_in[i, j]=1 means edge j -> i."""
    n = s.shape[0]
    out_deg = adj_in.sum(axis=0)  # number of outgoing neighbors from j (excluding self)
    denom = out_deg + 1.0
    # Include self-loop
    P = adj_in.astype(np.float64) + np.eye(n, dtype=np.float64)
    P = P / denom[None, :]
    return P @ s, P @ w


# ---------------------------------------------------------------------------
# F1: ADMM / Gossip Exactness vs. Independent Dense N x N Reference
# ---------------------------------------------------------------------------


class TestF1DistributedExactness:
    def test_f1_cheb_gossip_matches_dense_mvdr_cmt(self):
        _, p_ant, z_axes, adj, hops, lam2, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=7)
        assert lam2 > 0.1, f"Expected connected graph, got lambda2={lam2}"
        cfg = dataclasses.replace(base_cfg, admm_basis="taylor6", admm_mode="cheb_gossip", admm_rounds=30)

        w_ref, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, cfg)
        out = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj, target_uv, jammers_uv, cfg)

        sinr_out = _ref_eval_sinr_db(out.weights, a_s_ref, R_ref, cfg.target_snr_lin)
        distort_err = abs(np.vdot(a_s_ref, out.weights) - 1.0)
        assert np.all(np.isfinite(out.weights))
        assert distort_err < 1e-6, f"Distortionless constraint violated: |a_s^H w - 1| = {distort_err:.3e}"
        assert abs(sinr_out - sinr_ref) < 1e-3, (
            f"cheb_gossip SINR gap {abs(sinr_out - sinr_ref):.6f} dB exceeds 1e-3 dB "
            f"(got {sinr_out:.6f} vs ref {sinr_ref:.6f})"
        )

    def test_f1_push_sum_gossip_matches_dense_mvdr_cmt(self):
        _, p_ant, z_axes, adj, hops, lam2, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=11)
        assert lam2 > 0.1
        cfg = dataclasses.replace(base_cfg, admm_basis="taylor6", admm_mode="push_sum_gossip", admm_rounds=50)

        _, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, cfg)
        out = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj, target_uv, jammers_uv, cfg)

        sinr_out = _ref_eval_sinr_db(out.weights, a_s_ref, R_ref, cfg.target_snr_lin)
        distort_err = abs(np.vdot(a_s_ref, out.weights) - 1.0)
        assert np.all(np.isfinite(out.weights))
        assert distort_err < 1e-6, f"Distortionless constraint violated: |a_s^H w - 1| = {distort_err:.3e}"
        assert abs(sinr_out - sinr_ref) < 1e-3, (
            f"push_sum_gossip SINR gap {abs(sinr_out - sinr_ref):.6f} dB exceeds 1e-3 dB "
            f"(got {sinr_out:.6f} vs ref {sinr_ref:.6f})"
        )

    def test_f1_dual_admm_converges_with_optimal_rho(self):
        _, p_ant, z_axes, adj, hops, lam2, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=13)
        assert lam2 > 0.1
        _, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, base_cfg)

        gaps = []
        residuals = []
        # Expect monotone convergence across increasing rounds (20 -> 80 -> 200)
        for rounds in (20, 80, 200):
            cfg = dataclasses.replace(
                base_cfg, admm_basis="taylor6", admm_mode="dual_admm", admm_rounds=rounds, admm_rho=0.0714
            )
            out = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj, target_uv, jammers_uv, cfg)
            sinr_out = _ref_eval_sinr_db(out.weights, a_s_ref, R_ref, cfg.target_snr_lin)
            gaps.append(abs(sinr_out - sinr_ref))
            residuals.append(out.consensus_residual)
            assert np.all(np.isfinite(out.weights))
            if rounds >= 80:
                assert abs(np.vdot(a_s_ref, out.weights) - 1.0) < 1e-6

        assert gaps[0] > gaps[1] > gaps[2], f"dual_admm SINR gap did not decrease monotonically: {gaps}"
        assert residuals[0] > residuals[1] > residuals[2], f"dual_admm residual did not decrease monotonically: {residuals}"
        assert gaps[-1] < 1e-3, f"dual_admm at 200 rounds exceeded 1e-3 dB gap: {gaps[-1]:.6e}"

    def test_f1_partitioned_graph_fails_global_equivalence(self):
        """Negative test: lambda_2 = 0 graph partition must fail global SINR equivalence by > 1 dB."""
        _, p_ant, z_axes, adj, hops, _, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=19)
        # Split swarm into two disconnected halves along x-coordinate
        order = np.argsort(p_ant[:, 0])
        g1 = order[: len(order) // 2]
        g2 = order[len(order) // 2 :]
        adj_part = adj.copy()
        adj_part[np.ix_(g1, g2)] = 0
        adj_part[np.ix_(g2, g1)] = 0

        # Ensure zero cross edges and check Laplacian lambda_2 == 0
        deg = np.diag(adj_part.sum(axis=1))
        eigvals = np.linalg.eigvalsh(deg - adj_part)
        assert eigvals[1] < 1e-9, f"Expected partitioned graph lambda_2=0, got {eigvals[1]}"

        cfg = dataclasses.replace(base_cfg, admm_basis="taylor6", admm_mode="cheb_gossip", admm_rounds=40)
        _, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, cfg)
        out = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj_part, target_uv, jammers_uv, cfg)
        sinr_part = _ref_eval_sinr_db(out.weights, a_s_ref, R_ref, cfg.target_snr_lin)
        assert abs(sinr_part - sinr_ref) > 1.0, (
            f"Partitioned graph unexpectedly matched global optimum: gap={abs(sinr_part - sinr_ref):.4f} dB"
        )

    def test_f1_shift_invariance_translated_swarm_7m(self):
        """M1 guardrail (#98): 7.07 m translated swarm must stay shift-invariant vs unshifted dense oracle."""
        _, p_ant, z_axes, adj, hops, lam2, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=37)
        assert lam2 > 0.1
        shift = np.array([5.0, 5.0, 0.0], dtype=np.float64)
        p_shifted = p_ant + shift[None, :]
        assert float(np.linalg.norm(shift)) > 7.0

        # Exact unshifted dense reference evaluated at the translated antenna coordinates
        _, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_shifted, z_axes, hops, target_uv, jammers_uv, base_cfg)

        for basis, mode, rounds, tol_db in (
            ("taylor6", "cheb_gossip", 30, 5e-3),
            ("taylor6", "push_sum_gossip", 50, 5e-3),
            ("nystrom6", "cheb_gossip", 30, 1e-3),
            ("nystrom6", "push_sum_gossip", 50, 1e-3),
        ):
            cfg = dataclasses.replace(base_cfg, admm_basis=basis, admm_mode=mode, admm_rounds=rounds)
            out = solve_consensus_admm_mvdr(p_shifted, z_axes, hops, adj, target_uv, jammers_uv, cfg)
            sinr_out = _ref_eval_sinr_db(out.weights, a_s_ref, R_ref, cfg.target_snr_lin)
            assert np.all(np.isfinite(out.weights))
            assert abs(np.vdot(a_s_ref, out.weights) - 1.0) < 1e-6
            assert abs(sinr_out - sinr_ref) < tol_db, (
                f"{basis}/{mode} failed 7.07 m shift-invariance: gap={abs(sinr_out - sinr_ref):.6f} dB >= {tol_db}"
            )

    def test_f1_woodbury_zero_global_nxn_audit(self):
        """Charter F6: Verify admm_beamformer does not assemble an (N, N) covariance matrix."""
        bf_path = REPO_ROOT / "src" / "admm_beamformer.py"
        src = bf_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Check for prohibited dense matrix solves / outer products of length-N steering vectors
        forbidden_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "outer":
                    forbidden_calls.append(f"line {node.lineno}: .outer(...)")
        assert not forbidden_calls, f"Suspicious dense outer-product calls in admm_beamformer.py: {forbidden_calls}"

        # Runtime check: message bytes per edge scale strictly O(1) in swarm size N
        _, p_ant, z_axes, adj, hops, _, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=23)
        cfg = dataclasses.replace(base_cfg, admm_basis="taylor6", admm_mode="dual_admm", admm_rounds=10)
        out_full = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj, target_uv, jammers_uv, cfg)
        edges_full = int((adj > 0).sum())

        p_sub, z_sub = p_ant[:16], z_axes[:16]
        adj_sub = adj[:16, :16]
        hops_sub = hops[:16]
        # Ensure non-zero edges in sub-array
        edges_sub = int((adj_sub > 0).sum())
        assert edges_full > 0 and edges_sub > 0
        out_sub = solve_consensus_admm_mvdr(p_sub, z_sub, hops_sub, adj_sub, target_uv, jammers_uv, cfg)

        bpe_full = out_full.bytes_exchanged / max(edges_full * out_full.rounds_run, 1)
        bpe_sub = out_sub.bytes_exchanged / max(edges_sub * out_sub.rounds_run, 1)
        assert abs(bpe_full - bpe_sub) / max(bpe_full, 1.0) < 0.05, (
            f"Bytes per edge-round scaled with N: N=24 -> {bpe_full:.1f} B, N=16 -> {bpe_sub:.1f} B"
        )


# ---------------------------------------------------------------------------
# F2: Directed Gilbert-Elliott Push-Sum Conservation & Wind/GE Stationarity
# ---------------------------------------------------------------------------


class TestF2DirectedPushSumAndChannel:
    def test_f2_push_sum_conserves_mass_under_directed_drops_while_naive_drifts(self):
        rng = np.random.default_rng(101)
        n = 16
        # Strongly connected base directed ring + chords
        base = np.zeros((n, n), dtype=bool)
        for i in range(n):
            base[(i + 1) % n, i] = True
            base[(i + 2) % n, i] = True

        x0 = rng.normal(loc=2.5, scale=4.0, size=(n,))
        true_mean = float(np.mean(x0))

        # Push-Sum state (s, omega)
        s = x0.copy()
        w = np.ones(n, dtype=np.float64)
        # Naive row-stochastic / undirected-style average under directed loss (breaks conservation)
        y_naive = x0.copy()

        ge_bad = np.zeros((n, n), dtype=bool)
        for _ in range(180):
            ge_bad = update_gilbert_elliott(ge_bad, p_drop=0.35, p_gb=0.08, directed=True, rng=rng)
            adj_in = base & (~ge_bad)
            s, w = _ref_push_sum_step(s, w, adj_in)
            # Exact mass conservation invariant at every single step
            assert abs(float(s.sum()) - float(x0.sum())) < 1e-10
            assert abs(float(w.sum()) - float(n)) < 1e-10

            # Naive equal-weight neighbor averaging over incoming links only
            P_naive = adj_in.astype(np.float64) + np.eye(n, dtype=np.float64)
            P_naive = P_naive / P_naive.sum(axis=1, keepdims=True)
            y_naive = P_naive @ y_naive

        push_sum_est = s / w
        push_sum_err = float(np.max(np.abs(push_sum_est - true_mean)))
        naive_bias = abs(float(np.mean(y_naive)) - true_mean)
        assert push_sum_err < 1e-3, f"Push-Sum failed to converge to true mean: max err={push_sum_err:.3e}"
        assert naive_bias > 1e-2, (
            f"Expected naive directed averaging to exhibit conservation bias, got {naive_bias:.3e}"
        )

        # Verify Push-Sum inside src/admm_beamformer.py itself on a directed asymmetric graph
        _, p_ant, z_axes, adj, hops, _, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=29)
        rng_dir = np.random.default_rng(404)
        adj_dir = adj.copy()
        # Randomly drop ~25% of directed edges asymmetrically while preserving connectivity check via union/strong deg
        drop_mask = (rng_dir.random(adj_dir.shape) < 0.25) & (adj_dir > 0)
        np.fill_diagonal(drop_mask, False)
        adj_dir[drop_mask] = 0
        # Ensure it is genuinely asymmetric
        assert not np.array_equal(adj_dir, adj_dir.T)
        cfg_ps = dataclasses.replace(base_cfg, admm_basis="taylor6", admm_mode="push_sum_gossip", admm_rounds=60)
        _, R_ref, a_s_ref, sinr_ref = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, cfg_ps)
        out_ps = solve_consensus_admm_mvdr(p_ant, z_axes, hops, adj_dir, target_uv, jammers_uv, cfg_ps)
        sinr_ps = _ref_eval_sinr_db(out_ps.weights, a_s_ref, R_ref, cfg_ps.target_snr_lin)
        assert np.all(np.isfinite(out_ps.weights))
        assert abs(np.vdot(a_s_ref, out_ps.weights) - 1.0) < 1e-5
        assert abs(sinr_ps - sinr_ref) < 0.05, (
            f"admm_beamformer push_sum_gossip degraded on asymmetric directed graph: "
            f"got {sinr_ps:.4f} vs ref {sinr_ref:.4f} dB"
        )

    def test_f2_lca_clock_phase_pairwise_variance(self):
        """Verify exact LCA-correlated clock phase variance (Charter Eq. 128)."""
        cfg = SimConfig()
        # Build a simple 4-node Y-tree: 0 (root) -> 1 (depth 1) -> 2 (depth 2), 3 (depth 2)
        hops = np.array([0, 1, 2, 2], dtype=np.int64)
        parent = np.array([-1, 0, 1, 1], dtype=np.int64)
        rng = np.random.default_rng(505)
        n_trials = 6000
        samples = np.empty((n_trials, 4), dtype=np.float64)
        for k in range(n_trials):
            samples[k] = sample_lca_clock_phases(hops, parent, cfg, rng)

        # Siblings (2, 3): d_LCA = 1 => Var(phi_2 - phi_3) = (2 + 2 - 2*1)*sigma_hop^2 + 2*sigma_base^2
        var_23_emp = float(np.var(samples[:, 2] - samples[:, 3]))
        var_23_theo = 2.0 * cfg.sigma_hop_rad**2 + 2.0 * cfg.sigma_base_rad**2
        # Root vs depth-2 (0, 2): d_LCA = 0 => Var(phi_0 - phi_2) = 2*sigma_hop^2 + 2*sigma_base^2
        var_02_emp = float(np.var(samples[:, 0] - samples[:, 2]))
        var_02_theo = 2.0 * cfg.sigma_hop_rad**2 + 2.0 * cfg.sigma_base_rad**2
        # Marginal variance at depth 2 MUST be sigma_base^2 + 2*sigma_hop^2 (NOT 3*sigma_base^2!)
        var_2_emp = float(np.var(samples[:, 2]))
        var_2_theo = cfg.sigma_base_rad**2 + 2.0 * cfg.sigma_hop_rad**2

        assert abs(var_23_emp - var_23_theo) / var_23_theo < 0.10, (
            f"LCA sibling variance mismatch: emp={var_23_emp:.6e} vs theo={var_23_theo:.6e}"
        )
        assert abs(var_02_emp - var_02_theo) / var_02_theo < 0.10, (
            f"LCA root-leaf variance mismatch: emp={var_02_emp:.6e} vs theo={var_02_theo:.6e}"
        )
        assert abs(var_2_emp - var_2_theo) / var_2_theo < 0.10, (
            f"Marginal depth-2 variance mismatch (check base jitter accumulation bug!): "
            f"emp={var_2_emp:.6e} vs theo={var_2_theo:.6e}"
        )

    def test_f2_gilbert_elliott_stationary_drop_rate(self):
        rng = np.random.default_rng(202)
        n = 12
        for p_drop in (0.20, 0.35):
            ge_bad = np.zeros((n, n), dtype=bool)
            # Burn-in
            for _ in range(100):
                ge_bad = update_gilbert_elliott(ge_bad, p_drop=p_drop, p_gb=0.08, directed=False, rng=rng)
            tri = np.triu_indices(n, k=1)
            rates = []
            for _ in range(1500):
                ge_bad = update_gilbert_elliott(ge_bad, p_drop=p_drop, p_gb=0.08, directed=False, rng=rng)
                rates.append(float(np.mean(ge_bad[tri])))
            emp_rate = float(np.mean(rates))
            assert abs(emp_rate - p_drop) < 0.015, (
                f"GE empirical drop rate {emp_rate:.4f} differs from target {p_drop:.4f} by > 0.015"
            )

    def test_f2_cholesky_spatial_wind_correlation(self):
        """Charter F7: Empirical spatial wind correlation matches exp(-d/L_c) within 0.05."""
        rng = np.random.default_rng(303)
        cfg = SimConfig(wind_corr_len_m=12.0, wind_phi=0.0, wind_amp_ms2=2.0)  # phi=0 isolates spatial kernel K_ij
        pos = make_isotropic_3d_template(10, radius_xy=4.5, z_half=1.85, seed=3)
        n = pos.shape[0]
        n_draws = 5000
        samples = np.empty((n_draws, n), dtype=np.float64)
        wind_state = np.zeros((n, 3), dtype=np.float64)
        for t in range(n_draws):
            wind_state = step_spatial_wind_cholesky(wind_state, pos, cfg, step=t, rng=rng)
            samples[t] = wind_state[:, 0]

        emp_corr = np.corrcoef(samples, rowvar=False)
        dists = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
        theo_corr = np.exp(-dists / cfg.wind_corr_len_m)
        tri = np.triu_indices(n, k=1)
        max_err = float(np.max(np.abs(emp_corr[tri] - theo_corr[tri])))
        assert max_err < 0.05, f"Spatial wind correlation max error {max_err:.4f} exceeds 0.05"

        # Negative check: i.i.d. wind fails spatial correlation test
        iid_corr = np.corrcoef(rng.normal(size=(n_draws, n)), rowvar=False)
        iid_err = float(np.max(np.abs(iid_corr[tri] - theo_corr[tri])))
        assert iid_err > 0.25, f"Expected i.i.d. wind to fail spatial correlation check, err={iid_err:.4f}"


# ---------------------------------------------------------------------------
# F3: Certified ISSf-HOCBF Forward Invariance AND Explicit Breakdown
# ---------------------------------------------------------------------------


class TestF3ISSfHOCBFForwardInvariance:
    def test_f3_r2_issf_zero_violations_or_strictly_improves_over_paper2(self):
        seeds = (12000, 12001, 12002)
        issf_results = [run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", s) for s in seeds]
        paper2_results = [run_rollout("Paper2NonISSfHOCBF", "R2_bursty_wind_downwash", s) for s in seeds]

        issf_safe_euclid = sum(r.safe_euclid for r in issf_results)
        issf_safe_ellip = sum(r.safe_ellip for r in issf_results)
        issf_worst_ellip = min(r.min_ellip_m for r in issf_results)
        paper2_worst_ellip = min(r.min_ellip_m for r in paper2_results)

        assert issf_safe_euclid == len(seeds), (
            f"proposed_admm_issf had Euclidean violation on R2: {[r.min_euclid_m for r in issf_results]}"
        )
        assert issf_safe_ellip == len(seeds) or issf_worst_ellip > paper2_worst_ellip, (
            f"proposed_admm_issf neither achieved 100% ellipsoidal safety nor beat Paper2: "
            f"ISSf min_ellip={issf_worst_ellip:.3f} vs Paper2 min_ellip={paper2_worst_ellip:.3f}"
        )

    def test_f3_r4_adversarial_gust_exposes_breakdown(self):
        """Non-vacuous test: R4 (2.5 * w_max gust + partition) MUST trigger margin erosion or slack/infeasibility."""
        seeds = (12000, 12001, 12002)
        r1_min = min(run_rollout("proposed_admm_issf", "R1_nominal_connected", s).min_ellip_m for s in seeds)
        r4_results = [run_rollout("proposed_admm_issf", "R4_adversarial_gust_partition", s) for s in seeds]

        any_infeasible = any(r.qp_infeasible_total > 0 for r in r4_results)
        any_violation = any((not r.safe_ellip) or (not r.safe_euclid) for r in r4_results)
        r4_min = min(r.min_ellip_m for r in r4_results)
        margin_eroded = r4_min < (r1_min - 0.15)

        assert any_infeasible or any_violation or margin_eroded, (
            f"Falsification oracle failed to detect any R4 breakdown! "
            f"r1_min={r1_min:.3f}, r4_min={r4_min:.3f}, "
            f"qp_infeasible={[r.qp_infeasible_total for r in r4_results]}"
        )

    def test_f3_direct_3way_pinch_logs_infeasibility_and_slack(self):
        """Directly construct an infeasible 3-way geometric pinch around agent i and confirm elastic fallback."""
        cfg = SimConfig(a_max_ms2=6.0, d_xy_m=1.50, d_z_m=2.60, w_max_ms2=2.5)
        p_i = np.array([0.0, 0.0, 0.0])
        v_i = np.array([0.0, 0.0, 0.0])
        a_nom_i = np.array([0.0, 0.0, 0.0])
        # Surround UAV i tightly on +/-x and +/-y at 1.45 m closing in at 2.0 m/s
        nbrs = [
            (np.array([1.45, 0.0, 0.0]), np.array([-2.0, 0.0, 0.0]), 0, True),
            (np.array([-1.45, 0.0, 0.0]), np.array([2.0, 0.0, 0.0]), 0, True),
            (np.array([0.0, 1.45, 0.0]), np.array([0.0, -2.0, 0.0]), 0, True),
            (np.array([0.0, -1.45, 0.0]), np.array([0.0, 2.0, 0.0]), 0, True),
        ]
        a_safe, hard_feasible, max_slack, prox_cnt = solve_issf_hocbf_qp_agent(p_i, v_i, a_nom_i, nbrs, cfg)
        assert np.all(np.isfinite(a_safe))
        assert np.linalg.norm(a_safe) <= cfg.a_max_ms2 + 1e-6
        assert not hard_feasible, "Expected tight symmetric 4-neighbor pinch to be hard-infeasible"
        assert max_slack > 0.0, "Expected positive elastic slack on infeasible pinch"
        assert prox_cnt == 4


# ---------------------------------------------------------------------------
# F4: 6-DOF Quaternion Unit-Norm, Lever-Arm Phase Coupling, Downwash & Power
# ---------------------------------------------------------------------------


class TestF4Quadrotor6DOFAndDownwash:
    def test_f4_quaternion_unit_norm_over_120_steps(self):
        res = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12000, keep_telemetry=True)
        assert len(res.telemetry) == 120
        assert res.max_quat_norm_err < 1e-10, f"max_quat_norm_err={res.max_quat_norm_err:.3e} >= 1e-10"
        for step_t in res.telemetry:
            assert step_t.max_quat_norm_err < 1e-10

        # Negative test: naive Euler quaternion integration without renormalization violates norm bound
        q_naive = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        omega = np.array([1.5, -2.0, 0.8], dtype=np.float64)
        h = 0.01
        for _ in range(600):
            dq = 0.5 * _ref_quat_mul(q_naive, np.array([0.0, *omega]))
            q_naive = q_naive + h * dq
        assert abs(np.linalg.norm(q_naive) - 1.0) > 1e-2, "Naive Euler quat integration should drift off S^3"

    def test_f4_quat_exp_map_matches_independent_hamilton_math(self):
        q0 = _ref_euler_axis_quat(np.array([1.0, 2.0, -1.0]), 0.7)
        omega = np.array([0.6, -0.4, 0.9], dtype=np.float64)
        dt = 0.01
        angle = float(np.linalg.norm(omega)) * dt
        dq_ref = _ref_euler_axis_quat(omega, angle)
        q_ref = _ref_quat_mul(q0, dq_ref)
        q_got = quat_exp_integrate(q0, omega, dt)
        assert np.allclose(q_got, q_ref, atol=1e-12)
        assert np.allclose(quat_to_rotmat(q_ref), _ref_quat_to_rotmat(q_ref), atol=1e-12)
        assert np.allclose(quat_mul(q0, dq_ref), q_ref, atol=1e-12)

    def test_f4_ventral_6cm_lever_arm_phase_shift(self):
        cfg = SimConfig()
        k0 = 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms
        lever = (0.0, 0.0, -0.06)
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        q_level = np.array([1.0, 0.0, 0.0, 0.0])
        q_tilt20 = _ref_euler_axis_quat(np.array([0.0, 1.0, 0.0]), math.radians(20.0))
        state = SwarmState6DOF(
            pos=pos,
            vel=np.zeros_like(pos),
            quat=np.vstack([q_level, q_tilt20]),
            omega=np.zeros_like(pos),
            alive=np.ones(2, dtype=bool),
            thrust_n=np.full(2, cfg.mass_kg * cfg.gravity_ms2),
            downwash_acc=np.zeros_like(pos),
        )
        p_ant, z_axes = antenna_positions_and_axes(state, lever)

        # Independent check of lever-arm displacement under 20 deg pitch
        p_ant_ref_0 = np.array([0.0, 0.0, -0.06])
        p_ant_ref_1 = _ref_quat_to_rotmat(q_tilt20) @ np.array([0.0, 0.0, -0.06])
        assert np.allclose(p_ant[0], p_ant_ref_0, atol=1e-12)
        assert np.allclose(p_ant[1], p_ant_ref_1, atol=1e-12)
        assert abs(p_ant[1, 0] - (-0.06 * math.sin(math.radians(20.0)))) < 1e-12  # ~2.052 cm

        # Check RF phase coupling along x-axis direction (u=1, v=0)
        a_got = exact_steering_vec_6dof(p_ant, z_axes, (0.5, 0.0), cfg.target_range_m, k0)
        a_ref = _ref_spherical_steering(p_ant, z_axes, (0.5, 0.0), cfg.target_range_m, k0)
        assert np.allclose(a_got, a_ref, atol=1e-12)
        # 20 deg tilt moves phase center ~2.052 cm horizontally -> meaningful phase shift relative to level
        phase_diff_deg = abs(math.degrees(np.angle(a_got[1] * np.conj(a_got[0]))))
        assert phase_diff_deg > 10.0, f"Expected substantial lever-arm phase shift under 20 deg tilt, got {phase_diff_deg:.2f} deg"

    def test_f4_hover_power_momentum_theory_exact(self):
        cfg = SimConfig(downwash_enabled=False)
        p_hover_ref = _ref_hover_power_w(cfg)
        assert abs(p_hover_ref - 146.13) < 0.5, f"Reference hover power mismatch: {p_hover_ref:.4f} W"

        pos = np.array([[0.0, 0.0, 0.0]])
        state = _make_hover_state(pos, cfg.mass_kg, cfg.gravity_ms2)
        a_cmd = np.zeros((1, 3), dtype=np.float64)
        wind = np.zeros((1, 3), dtype=np.float64)
        _, step_energy_j, _, _ = step_quadrotor_6dof(state, a_cmd, wind, cfg)
        power_got_w = step_energy_j / cfg.dt_s
        assert abs(power_got_w - p_hover_ref) < 0.5, (
            f"Hover power got {power_got_w:.3f} W vs momentum theory {p_hover_ref:.3f} W"
        )

    def test_f4_substep_mechanical_work_energy_balance(self):
        """Check sub-step mechanical work-energy balance residual < 1e-3 J (Charter Eq. 2.3 / F3)."""
        cfg = SimConfig(downwash_enabled=False, n_substeps=5, dt_s=0.05)
        pos = np.array([[0.0, 0.0, 0.0]])
        state0 = _make_hover_state(pos, cfg.mass_kg, cfg.gravity_ms2)
        state0.vel[0] = np.array([1.2, -0.5, 0.3])
        a_cmd = np.array([[2.0, 1.0, 1.5]], dtype=np.float64)
        wind = np.array([[0.4, -0.2, 0.1]], dtype=np.float64)
        R_des, T_cmd = accel_to_desired_attitude(a_cmd[0], cfg.mass_kg, cfg.gravity_ms2)
        assert 0.0 <= T_cmd <= 2.0 * cfg.mass_kg * cfg.gravity_ms2
        assert abs(np.linalg.det(R_des) - 1.0) < 1e-10

        # Run single substep (dt = 0.01 s) and verify translational work-energy balance via trapezoidal rule
        cfg_sub = dataclasses.replace(cfg, n_substeps=1, dt_s=0.01)
        state1, _, _, _ = step_quadrotor_6dof(
            SwarmState6DOF(
                pos=state0.pos.copy(),
                vel=state0.vel.copy(),
                quat=state0.quat.copy(),
                omega=state0.omega.copy(),
                alive=state0.alive.copy(),
                thrust_n=state0.thrust_n.copy(),
                downwash_acc=state0.downwash_acc.copy(),
            ),
            a_cmd,
            wind,
            cfg_sub,
        )
        m, g, cd = cfg.mass_kg, cfg.gravity_ms2, cfg.drag_coeff_s1
        v0, v1 = state0.vel[0], state1.vel[0]
        v_mid = 0.5 * (v0 + v1)
        b3_0 = _ref_quat_to_rotmat(state0.quat[0])[:, 2]
        b3_1 = _ref_quat_to_rotmat(state1.quat[0])[:, 2]
        b3_mid = 0.5 * (b3_0 + b3_1)
        dE_trans = (
            0.5 * m * (float(np.dot(v1, v1)) - float(np.dot(v0, v0)))
            + m * g * float(state1.pos[0, 2] - state0.pos[0, 2])
        )
        work_trans = float(np.dot(T_cmd * b3_mid + m * (wind[0] - cd * v_mid), v_mid)) * cfg_sub.dt_s
        residual_j = abs(dE_trans - work_trans)
        assert residual_j < 1e-3, (
            f"Sub-step mechanical work-energy residual {residual_j:.3e} J exceeds 1e-3 J "
            f"(dE={dE_trans:.6f} J, work={work_trans:.6f} J)"
        )
        assert abs(np.linalg.norm(state1.quat[0]) - 1.0) < 1e-12

    def test_f4_leishman_downwash_direction_and_monotonic_decay(self):
        cfg = SimConfig(downwash_enabled=True)
        # Rotor 0 at origin, rotor 1 directly below at varying s_parallel
        s_pars = [1.0, 1.5, 2.6, 4.0]
        mags = []
        for s_par in s_pars:
            pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -s_par]])
            st = _make_hover_state(pos, cfg.mass_kg, cfg.gravity_ms2)
            f_dw, _ = compute_downwash_accel(st, cfg)
            # Upper UAV gets zero downwash from lower UAV
            assert np.allclose(f_dw[0], 0.0, atol=1e-12), f"Upper UAV experienced non-zero downwash: {f_dw[0]}"
            assert f_dw[1, 2] < 0.0, f"Expected negative z downwash below rotor, got {f_dw[1]}"
            mags.append(abs(float(f_dw[1, 2])))

        # Strictly monotonic decay with downstream axial distance s_parallel
        for k in range(len(mags) - 1):
            assert mags[k] > mags[k + 1], f"Downwash failed monotonic axial decay: {list(zip(s_pars, mags))}"

        # Radial decay at fixed s_par = 1.5 m
        rad_mags = []
        for s_perp in (0.0, 0.5, 1.2):
            pos = np.array([[0.0, 0.0, 0.0], [s_perp, 0.0, -1.5]])
            st = _make_hover_state(pos, cfg.mass_kg, cfg.gravity_ms2)
            f_dw, _ = compute_downwash_accel(st, cfg)
            rad_mags.append(abs(float(f_dw[1, 2])))
        assert rad_mags[0] > rad_mags[1] > rad_mags[2], f"Downwash failed radial Gaussian decay: {rad_mags}"

        # Check representative hover magnitude at s_par = 1.0 m (~ -0.52 m/s^2 per Charter Section 2.5)
        pos1 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        f_dw1, _ = compute_downwash_accel(_make_hover_state(pos1, cfg.mass_kg, cfg.gravity_ms2), cfg)
        assert -0.80 < f_dw1[1, 2] < -0.30, f"Unexpected s_par=1.0 m downwash magnitude: {f_dw1[1, 2]:.4f} m/s^2"


# ---------------------------------------------------------------------------
# F5: Independent Spherical-Manifold Nyquist PSL & Parseval Check
# ---------------------------------------------------------------------------


class TestF5NyquistPSLAndParseval:
    def test_f5_spherical_nyquist_psl_unity_gain_and_pd_cov(self):
        _, p_ant, z_axes, _, hops, _, target_uv, jammers_uv, cfg = _make_static_connected_scenario(seed=31)
        k0 = 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms
        lambda_m = cfg.c0_ms / cfg.f0_hz
        w_opt, R_full, a_s, _ = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, cfg)

        # Positive-definite covariance matrix check
        eigvals = np.linalg.eigvalsh(0.5 * (R_full + R_full.conj().T))
        assert eigvals[0] > 0.0, f"Covariance matrix not PD: min eig = {eigvals[0]:.3e}"

        # Distortionless unity gain at target
        assert abs(np.vdot(w_opt, a_s) - 1.0) < 1e-9

        # Nyquist resolution requirement: du <= lambda / (2 * D)
        aperture_d = float(np.max(np.linalg.norm(p_ant[:, None, :] - p_ant[None, :, :], axis=2)))
        du_req = lambda_m / (2.0 * aperture_d)
        grid_n = 211
        u_vals = np.linspace(-0.9, 0.9, grid_n)
        du = float(u_vals[1] - u_vals[0])
        assert du <= du_req, f"Grid step du={du:.5f} exceeds Nyquist lambda/(2D)={du_req:.5f}"

        # Independent spherical-manifold pattern check
        q_psl, a_psl, bw_deg = compute_nyquist_psl_db(p_ant, w_opt, target_uv, k0, lambda_m, grid_n=grid_n)
        assert np.isfinite(q_psl) and np.isfinite(a_psl) and np.isfinite(bw_deg)
        assert q_psl < 0.0, f"Quiescent PSL should be negative dBc, got {q_psl:.2f}"
        assert a_psl <= 0.0, f"Adaptive PSL should be non-positive (no plane-wave defocus), got {a_psl:.2f}"

        # Verify target response and independent spherical-manifold A-PSL on grid_n = 211
        r_t = cfg.target_range_m * np.array(
            [target_uv[0], target_uv[1], math.sqrt(1.0 - target_uv[0] ** 2 - target_uv[1] ** 2)]
        )
        dists = np.linalg.norm(r_t[None, :] - p_ant, axis=1)
        k_hat = (r_t[None, :] - p_ant) / dists[:, None]
        gain = np.power(np.maximum(0.05, np.einsum("ij,ij->i", k_hat, z_axes)), 0.75)
        af_target = np.vdot(w_opt, gain * np.exp(1j * k0 * (cfg.target_range_m - dists)))
        assert abs(af_target - 1.0) < 1e-9

        # Independent full spherical-manifold AF evaluation (masking mainlobe radius 0.08 in uv)
        uu, vv = np.meshgrid(u_vals, u_vals)
        rad2 = uu * uu + vv * vv
        vis = rad2 <= 0.90**2
        sidelobe = vis & ((uu - target_uv[0]) ** 2 + (vv - target_uv[1]) ** 2 > 0.08**2)
        u_sl, v_sl = uu[sidelobe], vv[sidelobe]
        w_sl = np.sqrt(1.0 - u_sl * u_sl - v_sl * v_sl)
        pts_sl = cfg.target_range_m * np.column_stack([u_sl, v_sl, w_sl])  # (M, 3)
        # Compute |w^H a(u,v)|^2 in chunks to keep memory small
        max_sl_pow = 0.0
        chunk = 4000
        for s0 in range(0, pts_sl.shape[0], chunk):
            pts = pts_sl[s0 : s0 + chunk]  # (C, 3)
            df = pts[:, None, :] - p_ant[None, :, :]  # (C, N, 3)
            ds = np.linalg.norm(df, axis=2)  # (C, N)
            g_sl = np.power(np.maximum(0.05, (df[:, :, 2] / ds)), 0.75)
            steer_sl = g_sl * np.exp(1j * k0 * (cfg.target_range_m - ds))
            af_sl = steer_sl @ np.conj(w_opt)
            max_sl_pow = max(max_sl_pow, float(np.max(np.abs(af_sl) ** 2)))
        indep_a_psl_dbc = 10.0 * math.log10(max(max_sl_pow, 1e-15))
        assert indep_a_psl_dbc <= 0.5, f"Independent spherical A-PSL suspiciously high: {indep_a_psl_dbc:.2f} dBc"

    def test_f5_parseval_and_nearfield_plane_wave_defocus(self):
        """Verify Parseval power identity (isotropic AF on unit disk) and plane-wave defocus failure."""
        rng = np.random.default_rng(77)
        cfg = SimConfig()
        k0 = 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms
        # Well-spaced random 2D planar array (D >> lambda) for exact Parseval test
        pos = np.column_stack([rng.uniform(-3.0, 3.0, size=24), rng.uniform(-3.0, 3.0, size=24), np.zeros(24)])
        w = rng.normal(size=24) + 1j * rng.normal(size=24)
        w = w / np.linalg.norm(w)
        sum_w2 = float(np.sum(np.abs(w) ** 2))

        grid_n = 161
        uv = np.linspace(-1.0, 1.0, grid_n)
        uu, vv = np.meshgrid(uv, uv)
        mask = (uu * uu + vv * vv) <= 1.0
        u_pts, v_pts = uu[mask], vv[mask]
        phase = k0 * (pos[:, 0:1] * u_pts[None, :] + pos[:, 1:2] * v_pts[None, :])
        af = np.conj(w) @ np.exp(1j * phase)
        mean_pow = float(np.mean(np.abs(af) ** 2))
        rel_err = abs(mean_pow - sum_w2) / sum_w2
        assert rel_err < 0.05, f"Parseval identity violated: mean|AF|^2={mean_pow:.4f} vs sum|w|^2={sum_w2:.4f}"

        # Negative test: plane-wave steering at R = 80 m near-field exhibits measurable gain loss vs exact spherical
        z_axes = np.tile(np.array([0.0, 0.0, 1.0]), (24, 1))
        pos_wide = np.column_stack([np.linspace(-5.0, 5.0, 24), np.zeros(24), np.zeros(24)])
        a_sph = _ref_spherical_steering(pos_wide, z_axes, (0.0, 0.0), cfg.target_range_m, k0)
        a_pw = np.ones(24, dtype=np.complex128)  # broadside plane-wave weights
        gain_sph = abs(np.vdot(a_sph / np.linalg.norm(a_sph), a_sph)) ** 2
        gain_pw = abs(np.vdot(a_pw / np.linalg.norm(a_pw), a_sph)) ** 2
        loss_db = 10.0 * math.log10(gain_sph / max(gain_pw, 1e-12))
        assert loss_db > 0.5, f"Expected near-field plane-wave defocus loss > 0.5 dB, got {loss_db:.3f} dB"


# ---------------------------------------------------------------------------
# F6: Strict RNG Separation & Paired Determinism
# ---------------------------------------------------------------------------


class TestF6RNGSeparationAndDeterminism:
    def test_f6_same_seed_bit_identical_determinism(self):
        r1 = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12005, keep_telemetry=True)
        r2 = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12005, keep_telemetry=True)

        assert r1.sinr_post_mean_db == r2.sinr_post_mean_db
        assert r1.min_euclid_m == r2.min_euclid_m
        assert r1.min_ellip_m == r2.min_ellip_m
        assert r1.rotor_energy_kj == r2.rotor_energy_kj
        assert r1.qp_infeasible_total == r2.qp_infeasible_total
        assert r1.mean_bytes_per_step == r2.mean_bytes_per_step
        assert np.array_equal(r1.telemetry[0].pos_alive, r2.telemetry[0].pos_alive)
        assert np.array_equal(r1.telemetry[-1].pos_alive, r2.telemetry[-1].pos_alive)

    def test_f6_paired_methods_share_identical_environment_streams(self):
        """Paired methods on the same (regime_id, seed) must receive identical RNG streams."""
        cfg_ps = make_regime_config("R2_bursty_wind_downwash", {"admm_mode": "push_sum_gossip"})
        cfg_ch = make_regime_config("R2_bursty_wind_downwash", {"admm_mode": "cheb_gossip"})
        r_ps = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12007, cfg=cfg_ps, keep_telemetry=True)
        r_ch = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12007, cfg=cfg_ch, keep_telemetry=True)
        r_stat = run_rollout("StaticMatchedFilter", "R2_bursty_wind_downwash", 12007, keep_telemetry=True)

        # Two different beamformers on the same flight controller -> bit-identical 120-step flight/wind/links/attrition
        assert r_ps.min_euclid_m == r_ch.min_euclid_m
        assert r_ps.min_ellip_m == r_ch.min_ellip_m
        assert r_ps.rotor_energy_kj == r_ch.rotor_energy_kj
        assert r_ps.sync_conn_pct == r_ch.sync_conn_pct
        assert r_ps.qp_infeasible_total == r_ch.qp_infeasible_total
        assert r_ps.mean_bytes_per_step != r_ch.mean_bytes_per_step
        assert np.array_equal(r_ps.telemetry[0].pos_alive, r_ch.telemetry[0].pos_alive)
        assert np.array_equal(r_ps.telemetry[35].pos_alive, r_ch.telemetry[35].pos_alive)  # post-attrition
        assert np.array_equal(r_ps.telemetry[-1].pos_alive, r_ch.telemetry[-1].pos_alive)
        assert r_ps.telemetry[35].graph_lambda2 == r_ch.telemetry[35].graph_lambda2

        # Different flight controllers on same seed share identical initial formation & step-0 comms graph
        # (telemetry[0].pos_alive is recorded AFTER step 0's 0.05 s motion under each controller's a_cmd)
        assert r_ps.telemetry[0].graph_lambda2 == r_stat.telemetry[0].graph_lambda2
        assert r_ps.telemetry[0].sync_conn_frac == r_stat.telemetry[0].sync_conn_frac
        assert r_ps.telemetry[0].prox_active_count == r_stat.telemetry[0].prox_active_count
        assert np.allclose(r_ps.telemetry[0].pos_alive, r_stat.telemetry[0].pos_alive, atol=5e-3)

        # M5 regression: LocalDiagonalBeamformer shares the exact bit-identical flight stack with proposed_admm_issf
        r_diag = run_rollout("LocalDiagonalBeamformer", "R2_bursty_wind_downwash", 12007, keep_telemetry=True)
        assert r_ps.min_euclid_m == r_diag.min_euclid_m
        assert r_ps.min_ellip_m == r_diag.min_ellip_m
        assert r_ps.rotor_energy_kj == r_diag.rotor_energy_kj
        assert r_ps.qp_infeasible_total == r_diag.qp_infeasible_total
        assert np.array_equal(r_ps.telemetry[35].pos_alive, r_diag.telemetry[35].pos_alive)
        assert np.array_equal(r_ps.telemetry[-1].pos_alive, r_diag.telemetry[-1].pos_alive)

        # Different seed must produce distinct initial conditions / results
        r_diff = run_rollout("proposed_admm_issf", "R2_bursty_wind_downwash", 12008, cfg=cfg_ps, keep_telemetry=True)
        assert not np.array_equal(r_ps.telemetry[0].pos_alive, r_diff.telemetry[0].pos_alive)

    def test_f6_seed_sequence_spawn_independence(self):
        ss = np.random.SeedSequence(12000)
        ss_flight, ss_rf, ss_comms = ss.spawn(3)
        a = np.random.default_rng(ss_flight).normal(size=10)
        b = np.random.default_rng(ss_rf).normal(size=10)
        c = np.random.default_rng(ss_comms).normal(size=10)
        assert not np.allclose(a, b)
        assert not np.allclose(a, c)
        assert not np.allclose(b, c)


# ---------------------------------------------------------------------------
# F7: Physical Stability & No-NaN Stress
# ---------------------------------------------------------------------------


class TestF7StabilityAndNoNaNStress:
    @pytest.mark.parametrize(
        "regime_id",
        [
            "R1_nominal_connected",
            "R2_bursty_wind_downwash",
            "R3_extreme_blackout_attrition",
            "R4_adversarial_gust_partition",
        ],
    )
    def test_f7_no_nan_inf_across_all_regimes(self, regime_id: str):
        res = run_rollout("proposed_admm_issf", regime_id, 12000, keep_telemetry=True)
        scalar_fields = [
            res.sinr_post_mean_db,
            res.sinr_post_p10_db,
            res.sinr_vs_oracle_gap_db,
            res.min_euclid_m,
            res.min_ellip_m,
            res.sync_conn_pct,
            res.avg_max_hop,
            res.max_quat_norm_err,
            res.rotor_energy_kj,
            res.maneuver_effort,
            res.nyquist_q_psl_dbc,
            res.nyquist_a_psl_dbc,
            res.beamwidth_deg,
            res.aperture_d_m,
            res.mean_bytes_per_step,
            res.mean_ctrl_ms,
            res.mean_bf_ms,
            res.peak_mem_mb,
        ]
        for val in scalar_fields:
            assert math.isfinite(val), f"Non-finite scalar metric in {regime_id}: {val}"

        assert len(res.telemetry) == 120
        for st in res.telemetry:
            assert math.isfinite(st.sinr_db)
            assert math.isfinite(st.min_euclid_m)
            assert math.isfinite(st.min_ellip_m)
            assert math.isfinite(st.max_quat_norm_err)
            assert math.isfinite(st.max_tilt_deg)
            assert math.isfinite(st.max_downwash_ms2)
            assert math.isfinite(st.rotor_power_w)
            assert np.all(np.isfinite(st.pos_alive))
            assert np.all(np.isfinite(st.pos_ant_alive))
            assert st.max_quat_norm_err < 1e-10


# ---------------------------------------------------------------------------
# F8: Follow-Up Ablations (2x2 Safety Isolation & <100 KB/step Compression)
# ---------------------------------------------------------------------------


class TestF8FollowUpAblations:
    def test_f8_safety_isolation_arms_distinct_and_honest(self):
        """Verify 2x2 safety isolation arms toggle r_prox cleanly and match proposed flight stack."""
        seed = 12002
        reg = "R2_bursty_wind_downwash"
        r_p2_no = run_rollout("NonISSf_NoProx", reg, seed)
        r_p2_pr = run_rollout("NonISSf_PlusProx", reg, seed)
        r_is_no = run_rollout("ISSf_NoProx", reg, seed)
        r_is_pr = run_rollout("ISSf_PlusProx", reg, seed)
        r_prop = run_rollout("proposed_admm_issf", reg, seed)

        assert r_p2_no.prox_activations_total == 0
        assert r_is_no.prox_activations_total == 0
        assert r_p2_pr.prox_activations_total > 0
        assert r_is_pr.prox_activations_total > 0

        for r in (r_p2_no, r_p2_pr, r_is_no, r_is_pr):
            assert math.isfinite(r.sinr_post_mean_db)
            assert math.isfinite(r.min_euclid_m)
            assert math.isfinite(r.min_ellip_m)
            assert r.max_quat_norm_err < 1e-10

        # ISSf_PlusProx must share the bit-identical flight stack with proposed_admm_issf
        assert r_is_pr.min_euclid_m == r_prop.min_euclid_m
        assert r_is_pr.min_ellip_m == r_prop.min_ellip_m
        assert r_is_pr.rotor_energy_kj == r_prop.rotor_energy_kj
        assert r_is_pr.qp_infeasible_total == r_prop.qp_infeasible_total
        assert r_is_pr.prox_activations_total == r_prop.prox_activations_total

    def test_f8_fitc_lowrank_preserves_exact_diagonal_and_shift_invariance(self):
        """Verify row-local FITC correction restores exact R_ii and stays 7.07 m shift-invariant."""
        _, p_ant, z_axes, _, hops, _, target_uv, jammers_uv, base_cfg = _make_static_connected_scenario(seed=41)
        _, R_ref, _, _ = _ref_dense_mvdr_cmt(p_ant, z_axes, hops, target_uv, jammers_uv, base_cfg)
        diag_ref = np.real(np.diag(R_ref))

        shift = np.array([5.0, 5.0, 0.0], dtype=np.float64)
        p_shifted = p_ant + shift[None, :]

        for basis, expected_rank in (("taylor2_fitc", 18), ("nystrom4_fitc", 12)):
            cfg = dataclasses.replace(base_cfg, admm_basis=basis)  # type: ignore[arg-type]
            U, d_diag, _ = build_local_cmt_factors(p_ant, hops, jammers_uv, cfg)
            U_s, d_diag_s, _ = build_local_cmt_factors(p_shifted, hops, jammers_uv, cfg)
            assert U.shape[1] == expected_rank
            diag_got = d_diag + np.sum(np.abs(U) ** 2, axis=1)
            assert np.allclose(diag_got, diag_ref, rtol=1e-10, atol=1e-10), (
                f"{basis} failed exact diagonal preservation: max err={np.max(np.abs(diag_got - diag_ref)):.3e}"
            )
            assert np.allclose(d_diag, d_diag_s, rtol=1e-10, atol=1e-10)
            assert np.allclose(np.abs(U), np.abs(U_s), rtol=1e-10, atol=1e-10)

    def test_f8_warm_precond_dual_admm_under_100kb_and_beats_local1hop(self):
        """Verify <100 KB/step under BOTH unicast and broadcast, zero-NaN on R1-R3, and beats Local 1-Hop."""
        for reg in ("R1_nominal_connected", "R2_bursty_wind_downwash", "R3_extreme_blackout_attrition"):
            bf_r4 = _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS["warm_precond_dual_admm_r4_f32"])
            r_r4 = run_rollout("warm_precond_dual_admm_r4_f32", reg, 12000, beamformer=bf_r4)
            uni_r4 = float(np.mean([d["unicast_bytes"] for d in bf_r4.step_byte_stats]))
            bc_r4 = float(np.mean([d["broadcast_bytes"] for d in bf_r4.step_byte_stats]))
            assert math.isfinite(r_r4.sinr_post_mean_db)
            assert uni_r4 >= bc_r4 > 0.0
            assert uni_r4 < 100_000.0, f"r4_f32 exceeded 100 KB/step unicast on {reg}: {uni_r4:.1f} B"
            assert bc_r4 < 100_000.0, f"r4_f32 exceeded 100 KB/step broadcast on {reg}: {bc_r4:.1f} B"

        # Regression: seed 12005 previously resonated to 2.3e20 at over_relax=1.8; must stay bounded at 1.2
        bf_s5 = _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS["warm_precond_dual_admm_r4_f32"])
        r_s5 = run_rollout("warm_precond_dual_admm_r4_f32", "R1_nominal_connected", 12005, beamformer=bf_s5, keep_telemetry=True)
        max_res_s5 = max(t.consensus_residual for t in r_s5.telemetry[20:])
        assert max_res_s5 < 1.0, f"warm_precond_dual_admm_r4_f32 resonated on R1 seed 12005: res={max_res_s5:.2e}"
        assert r_s5.sinr_post_mean_db > -6.5, f"Unexpectedly poor R1 seed 12005 SINR: {r_s5.sinr_post_mean_db:.2f} dB"

        bf_d2 = _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS["warm_precond_dual_admm_d2_f32"])
        r_d2 = run_rollout("warm_precond_dual_admm_d2_f32", "R2_bursty_wind_downwash", 12000, beamformer=bf_d2)
        r_loc = run_rollout("LocalDiagonalBeamformer", "R2_bursty_wind_downwash", 12000)
        uni_d2 = float(np.mean([d["unicast_bytes"] for d in bf_d2.step_byte_stats]))
        bc_d2 = float(np.mean([d["broadcast_bytes"] for d in bf_d2.step_byte_stats]))
        assert uni_d2 < 100_000.0, f"d2_f32 exceeded 100 KB/step unicast on R2: {uni_d2:.1f} B"
        assert bc_d2 < 100_000.0, f"d2_f32 exceeded 100 KB/step broadcast on R2: {bc_d2:.1f} B"
        # Bit-identical flight trajectory
        assert r_d2.min_euclid_m == r_loc.min_euclid_m
        assert r_d2.rotor_energy_kj == r_loc.rotor_energy_kj
        assert r_d2.sinr_post_mean_db > r_loc.sinr_post_mean_db, (
            f"d2_f32 ({r_d2.sinr_post_mean_db:.2f} dB) failed to beat Local 1-Hop ({r_loc.sinr_post_mean_db:.2f} dB)"
        )

    def test_f8_compressed_push_sum_f32_wire_bytes_and_r3_stability(self):
        """Verify exact wire payload bytes and stability under R3 directed Gilbert-Elliott drops."""
        for key, expected_bpm in (
            ("push_sum_lowrank_d2_f32", (18 * 19 // 2 + 18) * 8 + 8),
            ("push_sum_nystrom_r4_f32", (12 * 13 // 2 + 12) * 8 + 8),
        ):
            bf = _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS[key])
            r = run_rollout(key, "R3_extreme_blackout_attrition", 12000, beamformer=bf)
            assert math.isfinite(r.sinr_post_mean_db)
            assert bf.step_byte_stats[0]["bytes_per_msg"] == expected_bpm
            uni = float(np.mean([d["unicast_bytes"] for d in bf.step_byte_stats]))
            bc = float(np.mean([d["broadcast_bytes"] for d in bf.step_byte_stats]))
            assert uni >= bc > 0.0
