"""Coupled 120-step 6-DOF rollout loop for Project B with strict SeedSequence.spawn(3)
RNG separation across flight, RF, and communications subsystems.
"""

from __future__ import annotations

import dataclasses
import math
import resource
import time
import numpy as np

from .admm_beamformer import solve_consensus_admm_mvdr
from .comm_channel import (
    build_lossy_graph_and_sync_tree,
    make_isotropic_3d_template,
    sample_lca_clock_phases,
    step_spatial_wind_cholesky,
    update_gilbert_elliott,
)
from .issf_hocbf_qp import compute_local_flock_nominal, solve_issf_hocbf_qp_agent
from .quadrotor_6dof import (
    antenna_positions_and_axes,
    compute_min_separations,
    compute_nyquist_psl_db,
    exact_steering_vec_6dof,
    quat_to_rotmat,
    step_quadrotor_6dof,
)
from .types import (
    Beamformer,
    BeamformerOutput,
    ControllerOutput,
    FlightController,
    RegimeId,
    RolloutResult,
    SimConfig,
    StepTelemetry,
    SwarmState6DOF,
)

DOA_NOISE_UV = 0.0044  # ~0.25 deg std at 4 Hz


def make_regime_config(regime_id: RegimeId, overrides: dict | None = None) -> SimConfig:
    """Construct frozen SimConfig for one of the four canonical benchmark regimes."""
    base: dict
    if regime_id == "R1_nominal_connected":
        base = dict(
            regime_id=regime_id,
            packet_drop_prob=0.0,
            directed_loss=False,
            n_drop=0,
            wind_amp_ms2=1.0,
            downwash_enabled=True,
            gust_spike_mult=0.0,
            force_partition_step=None,
            admm_mode="cheb_gossip",
            admm_rounds=24,
        )
    elif regime_id == "R2_bursty_wind_downwash":
        base = dict(
            regime_id=regime_id,
            packet_drop_prob=0.20,
            directed_loss=False,
            n_drop=8,
            wind_amp_ms2=2.0,
            downwash_enabled=True,
            gust_spike_mult=0.0,
            force_partition_step=None,
            admm_mode="push_sum_gossip",
            admm_rounds=40,
        )
    elif regime_id == "R3_extreme_blackout_attrition":
        base = dict(
            regime_id=regime_id,
            packet_drop_prob=0.35,
            directed_loss=True,
            n_drop=8,
            wind_amp_ms2=2.2,
            downwash_enabled=True,
            gust_spike_mult=0.0,
            force_partition_step=None,
            admm_mode="push_sum_gossip",
            admm_rounds=40,
        )
    elif regime_id == "R4_adversarial_gust_partition":
        base = dict(
            regime_id=regime_id,
            packet_drop_prob=0.25,
            directed_loss=False,
            n_drop=8,
            wind_amp_ms2=2.0,
            downwash_enabled=True,
            gust_spike_mult=2.5,
            force_partition_step=60,
            admm_mode="push_sum_gossip",
            admm_rounds=40,
        )
    else:
        raise ValueError(f"Unknown regime_id: {regime_id}")

    if overrides:
        base.update(overrides)
    return SimConfig(**base)


def _build_lca_taper_oracle(
    hops: np.ndarray,
    parent: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """Exact generalized Theorem 2 LCA covariance taper (used ONLY for oracle gap diagnostic)."""
    na = hops.shape[0]
    k0 = 2.0 * math.pi / (cfg.c0_ms / cfg.f0_hz)
    diag_base = cfg.sigma_base_rad ** 2 + (k0 * cfg.sigma_pos_m) ** 2
    ancestors: list[list[int]] = [[] for _ in range(na)]
    for i in range(na):
        if hops[i] < 0:
            continue
        chain: list[int] = []
        cur = i
        while cur >= 0:
            chain.append(cur)
            cur = int(parent[cur])
        chain.reverse()
        ancestors[i] = chain

    sig_mat = np.zeros((na, na), dtype=np.float64)
    sh2 = cfg.sigma_hop_rad ** 2
    for i in range(na):
        if hops[i] < 0:
            continue
        sig_mat[i, i] = diag_base + int(hops[i]) * sh2
        for j in range(i + 1, na):
            if hops[j] < 0:
                continue
            lca_depth = 0
            for ai, aj in zip(ancestors[i], ancestors[j]):
                if ai == aj:
                    lca_depth += 1
                else:
                    break
            shared = max(0, lca_depth - 1)
            sig_mat[i, j] = shared * sh2
            sig_mat[j, i] = shared * sh2

    d = np.diag(sig_mat)
    var_diff = np.maximum(d[:, None] + d[None, :] - 2.0 * sig_mat, 0.0)
    T = np.exp(-0.5 * var_diff)
    conn = hops >= 0
    T[~conn, :] = 0.0
    T[:, ~conn] = 0.0
    return T


def _compute_oracle_mvdr_weights(
    p_ant_est: np.ndarray,
    z_axes: np.ndarray,
    hops: np.ndarray,
    parent: np.ndarray,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
) -> np.ndarray:
    """Exact centralized Ruze-Exact MVDR+CMT reference weights (for oracle gap logging)."""
    na = p_ant_est.shape[0]
    k0 = 2.0 * math.pi / (cfg.c0_ms / cfg.f0_hz)
    alpha = 0.5 * (k0 * cfg.cmt_sigma_u) ** 2
    a_s = exact_steering_vec_6dof(p_ant_est, z_axes, target_uv, cfg.target_range_m, k0)
    z_up = np.broadcast_to(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (na, 3))

    # Marginal Ruze taper matches ADMM's decentralized factorization target
    var_i = cfg.sigma_base_rad ** 2 + np.maximum(hops, 0) * (cfg.sigma_hop_rad ** 2) + (k0 * cfg.sigma_pos_m) ** 2
    c = np.where(hops >= 0, np.exp(-0.5 * var_i), 0.0)
    cc = np.outer(c, c)
    R = (1.0 + cfg.diag_load_sigma2) * np.eye(na, dtype=np.complex128)
    for u_m, v_m in jammers_est:
        u_f, v_f = float(u_m), float(v_m)
        w_m = math.sqrt(max(1.0 - u_f * u_f - v_f * v_f, 1e-12))
        aj = exact_steering_vec_6dof(p_ant_est, z_up, (u_f, v_f), None, k0)
        bx = p_ant_est[:, 0] - (u_f / w_m) * p_ant_est[:, 2]
        by = p_ant_est[:, 1] - (v_f / w_m) * p_ant_est[:, 2]
        d2 = (bx[:, None] - bx[None, :]) ** 2 + (by[:, None] - by[None, :]) ** 2
        T3 = np.exp(-alpha * d2)
        R += cfg.jammer_inr_lin * (cc * np.outer(aj, aj.conj()) * T3)
        R += cfg.jammer_inr_lin * np.diag((1.0 - c * c) * (np.abs(aj) ** 2))

    R_inv_a = np.linalg.solve(R, a_s)
    denom = np.vdot(a_s, R_inv_a)
    if abs(denom) < 1e-15:
        return a_s / max(float(np.vdot(a_s, a_s).real), 1e-15)
    return R_inv_a / denom


def _eval_sinr_db(
    w_vec: np.ndarray,
    a_s_true: np.ndarray,
    a_j_true_list: list[np.ndarray],
    cfg: SimConfig,
) -> float:
    sig_p = cfg.target_snr_lin * float(abs(np.vdot(w_vec, a_s_true)) ** 2)
    jam_p = sum(cfg.jammer_inr_lin * float(abs(np.vdot(w_vec, aj)) ** 2) for aj in a_j_true_list)
    noise_p = float(np.vdot(w_vec, w_vec).real)
    return 10.0 * math.log10(max(sig_p, 1e-15) / max(jam_p + noise_p, 1e-15))


def _doa_predict_quad(
    doa_hist: list[list[tuple[float, float]]],
    step: int,
) -> list[tuple[float, float]]:
    """Causal 3-point quadratic DOA predictor from 4 Hz (every 5 steps) measurements."""
    lag_steps = step % 5
    frac = lag_steps / 5.0
    out: list[tuple[float, float]] = []
    for hist in doa_hist:
        if len(hist) >= 3:
            p0, p1, p2 = hist[-3], hist[-2], hist[-1]
            # Uniformly spaced samples at s = -2, -1, 0; evaluate at s = frac
            # Lagrange weights at frac
            l0 = 0.5 * frac * (frac + 1.0)
            l1 = -frac * (frac + 2.0)
            l2 = 0.5 * (frac + 1.0) * (frac + 2.0)
            # Clamp extrapolation velocity conservatively to prevent runaway overshoot
            u_p = l0 * p0[0] + l1 * p1[0] + l2 * p2[0]
            v_p = l0 * p0[1] + l1 * p1[1] + l2 * p2[1]
            u_p = float(np.clip(u_p, -0.82, 0.82))
            v_p = float(np.clip(v_p, -0.82, 0.82))
            out.append((u_p, v_p))
        elif len(hist) == 2:
            p1, p2 = hist[-2], hist[-1]
            u_p = float(np.clip(p2[0] + frac * (p2[0] - p1[0]), -0.82, 0.82))
            v_p = float(np.clip(p2[1] + frac * (p2[1] - p1[1]), -0.82, 0.82))
            out.append((u_p, v_p))
        elif len(hist) == 1:
            out.append(hist[-1])
        else:
            out.append((0.0, 0.0))
    return out


class _ProposedISSfController:
    """Default Project B decentralized controller: relay-tether flock + Certified ISSf-HOCBF-QP."""

    def compute(
        self,
        *,
        step: int,
        state: SwarmState6DOF,
        idx_alive: np.ndarray,
        pos_init: np.ndarray,
        hops: np.ndarray,
        local_cache: list[dict[int, tuple[np.ndarray, np.ndarray, int, int]]],
        prox_neighbors: list[list[tuple[np.ndarray, np.ndarray]]],
        cfg: SimConfig,
    ) -> ControllerOutput:
        _ = hops
        t0 = time.perf_counter()
        na = idx_alive.size
        a_cmd = np.zeros((na, 3), dtype=np.float64)
        qp_feas = np.ones(na, dtype=bool)
        infeas_cnt = 0
        max_slack = 0.0
        prox_total = 0

        for li, ui in enumerate(idx_alive):
            ui_i = int(ui)
            p_i = state.pos[ui_i]
            v_i = state.vel[ui_i]
            cache_i = local_cache[ui_i]

            nbrs_coh = [
                (pn, vn, hn)
                for (pn, vn, last_s, hn) in cache_i.values()
                if (step - last_s) <= cfg.cohesion_cache_ttl_steps
            ]
            a_nom = compute_local_flock_nominal(p_i, v_i, float(pos_init[ui_i, 2]), nbrs_coh, cfg)

            # Merge cached RF state with zero-latency r_prox optical/radar measurements
            prox_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for entry in prox_neighbors[li]:
                # Support both (p_j, v_j) and (uj, p_j, v_j) if caller adds ID
                if len(entry) == 3:
                    uj_p, pj_p, vj_p = entry  # type: ignore[misc]
                    prox_map[int(uj_p)] = (pj_p, vj_p)

            nbr_packets: list[tuple[np.ndarray, np.ndarray, int, bool]] = []
            if prox_map:
                for uj_id, (pj_rf, vj_rf, last_s, _) in cache_i.items():
                    age = max(1, step - last_s)
                    if uj_id in prox_map:
                        pj_pr, vj_pr = prox_map.pop(uj_id)
                        nbr_packets.append((pj_pr, vj_pr, age, True))
                    else:
                        nbr_packets.append((pj_rf, vj_rf, age, False))
                # Any uncached neighbor currently inside r_prox is STILL seen locally!
                uncached_age = 0 if step <= cfg.coop_timeout_steps else (cfg.coop_timeout_steps + 1)
                for _, (pj_pr, vj_pr) in prox_map.items():
                    nbr_packets.append((pj_pr, vj_pr, uncached_age, True))
            else:
                for pj_rf, vj_rf, last_s, _ in cache_i.values():
                    age = max(1, step - last_s)
                    nbr_packets.append((pj_rf, vj_rf, age, False))
                for pj_pr, vj_pr in prox_neighbors[li]:
                    nbr_packets.append((pj_pr, vj_pr, 0, True))

            u_safe, feas, slk, pc = solve_issf_hocbf_qp_agent(p_i, v_i, a_nom, nbr_packets, cfg)
            a_cmd[li] = u_safe
            qp_feas[li] = feas
            if not feas:
                infeas_cnt += 1
            if slk > max_slack:
                max_slack = slk
            prox_total += pc

        dt_ms = (time.perf_counter() - t0) * 1e3
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feas,
            qp_infeasible_count=infeas_cnt,
            max_slack=max_slack,
            prox_active_count=prox_total,
            ctrl_time_ms=dt_ms,
        )


class _ProposedADMMBeamformer:
    """Default Project B zero-(N x N) consensus ADMM / Push-Sum Gossip beamformer."""

    def compute(
        self,
        *,
        p_ant: np.ndarray,
        z_axes: np.ndarray,
        hops: np.ndarray,
        parent: np.ndarray,
        adj_lossy: np.ndarray,
        target_uv: tuple[float, float],
        jammers_est: list[tuple[float, float]],
        cfg: SimConfig,
        rng_comms: np.random.Generator | None = None,
    ) -> BeamformerOutput:
        _ = parent
        return solve_consensus_admm_mvdr(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            adj_lossy=adj_lossy,
            target_uv=target_uv,
            jammers_est=jammers_est,
            cfg=cfg,
            rng_comms=rng_comms,
        )


class _CompressedADMMBeamformer:
    """Stateful wrapper around solve_consensus_admm_mvdr for low-rank / warm-started ablations.

    Tracks exact unicast edge bytes AND wireless 1-hop broadcast bytes honestly per step,
    including scalar kappa normalization overhead.
    """

    def __init__(
        self,
        *,
        admm_basis: str,
        admm_mode: str,
        admm_rounds: int,
        admm_rho: float = 0.08,
        k_overlay: int | None = 4,
        over_relax: float = 1.2,
    ) -> None:
        self.admm_basis = admm_basis
        self.admm_mode = admm_mode
        self.admm_rounds = int(admm_rounds)
        self.admm_rho = float(admm_rho)
        self.k_overlay = k_overlay
        self.over_relax = float(over_relax)
        self.warm_state: dict = {}
        self.step_byte_stats: list[dict[str, int]] = []

    def compute(
        self,
        *,
        p_ant: np.ndarray,
        z_axes: np.ndarray,
        hops: np.ndarray,
        parent: np.ndarray,
        adj_lossy: np.ndarray,
        target_uv: tuple[float, float],
        jammers_est: list[tuple[float, float]],
        cfg: SimConfig,
        rng_comms: np.random.Generator | None = None,
        idx_alive: np.ndarray | None = None,
    ) -> BeamformerOutput:
        _ = parent
        eff_cfg = dataclasses.replace(
            cfg,
            admm_basis=self.admm_basis,  # type: ignore[arg-type]
            admm_mode=self.admm_mode,    # type: ignore[arg-type]
            admm_rounds=self.admm_rounds,
            admm_rho=self.admm_rho,
        )
        stats_d: dict[str, int] = {}
        use_warm = self.admm_mode == "warm_precond_dual_admm_f32"
        out = solve_consensus_admm_mvdr(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            adj_lossy=adj_lossy,
            target_uv=target_uv,
            jammers_est=jammers_est,
            cfg=eff_cfg,
            rng_comms=rng_comms,
            k_overlay=self.k_overlay,
            idx_alive=idx_alive,
            warm_state=self.warm_state if use_warm else None,
            over_relax=self.over_relax,
            byte_stats=stats_d,
        )
        self.step_byte_stats.append(stats_d)
        return out


_COMPRESSED_BF_PRESETS: dict[str, dict] = {
    "push_sum_taylor6_f64": dict(
        admm_basis="taylor6",
        admm_mode="push_sum_gossip",
        admm_rounds=40,
        admm_rho=0.0714,
        k_overlay=None,
        over_relax=1.0,
    ),
    "push_sum_lowrank_d2_f32": dict(
        admm_basis="taylor2_fitc",
        admm_mode="push_sum_gossip_f32",
        admm_rounds=15,
        admm_rho=0.0714,
        k_overlay=4,
        over_relax=1.0,
    ),
    "push_sum_nystrom_r4_f32": dict(
        admm_basis="nystrom4_fitc",
        admm_mode="push_sum_gossip_f32",
        admm_rounds=15,
        admm_rho=0.0714,
        k_overlay=4,
        over_relax=1.0,
    ),
    "warm_precond_dual_admm_d2_f32": dict(
        admm_basis="taylor2_fitc",
        admm_mode="warm_precond_dual_admm_f32",
        admm_rounds=10,
        admm_rho=0.08,
        k_overlay=4,
        over_relax=1.2,
    ),
    "warm_precond_dual_admm_r4_f32": dict(
        admm_basis="nystrom4_fitc",
        admm_mode="warm_precond_dual_admm_f32",
        admm_rounds=8,
        admm_rho=0.08,
        k_overlay=4,
        over_relax=1.2,
    ),
}


def _resolve_method(
    method: str,
    cfg: SimConfig,
    controller: FlightController | None,
    beamformer: Beamformer | None,
) -> tuple[FlightController, Beamformer]:
    if controller is not None and beamformer is not None:
        return controller, beamformer

    if method in (
        "proposed_admm_issf",
        "proposed_cheb_issf",
        "proposed_push_sum_issf",
        "proposed_dual_admm_issf",
    ):
        return controller or _ProposedISSfController(), beamformer or _ProposedADMMBeamformer()

    if method in _COMPRESSED_BF_PRESETS:
        return controller or _ProposedISSfController(), beamformer or _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS[method])

    # Lazy import from baselines.controllers so src/ remains independent
    from baselines.controllers import get_baseline  # type: ignore[import-not-found]

    b_ctrl, b_bf = get_baseline(method, cfg)
    return controller or b_ctrl, beamformer or b_bf


def run_rollout(
    method: str,
    regime_id: RegimeId,
    seed: int,
    cfg: SimConfig | None = None,
    keep_telemetry: bool = False,
    controller: FlightController | None = None,
    beamformer: Beamformer | None = None,
) -> RolloutResult:
    """Execute one complete 120-step coupled 6-DOF swarm rollout."""
    if cfg is None:
        cfg = make_regime_config(regime_id)

    # Override admm_mode smoothly if user specifies an explicit proposed variant key
    if method == "proposed_cheb_issf" and cfg.admm_mode != "cheb_gossip":
        cfg = dataclasses.replace(cfg, admm_mode="cheb_gossip")
    elif method == "proposed_push_sum_issf" and cfg.admm_mode != "push_sum_gossip":
        cfg = dataclasses.replace(cfg, admm_mode="push_sum_gossip")
    elif method == "proposed_dual_admm_issf" and cfg.admm_mode != "dual_admm":
        cfg = dataclasses.replace(cfg, admm_mode="dual_admm")

    ctrl_obj, bf_obj = _resolve_method(method, cfg, controller, beamformer)

    # Strict SeedSequence.spawn(3) RNG separation (interfaces.md Section 2)
    ss = np.random.SeedSequence(seed)
    ss_flight, ss_rf, ss_comms = ss.spawn(3)
    rng_flight = np.random.default_rng(ss_flight)
    rng_rf = np.random.default_rng(ss_rf)
    rng_comms = np.random.default_rng(ss_comms)

    N = cfg.n_drones
    lambda_m = cfg.c0_ms / cfg.f0_hz
    k0 = 2.0 * math.pi / lambda_m

    # Initial 3D safe template (rng_flight)
    pos_init = make_isotropic_3d_template(
        N, radius_xy=4.5, z_half=1.85, d_xy=cfg.d_xy_m, d_z=cfg.d_z_m, seed=int(rng_flight.integers(0, 1_000_000))
    )
    # Contiguous quadrant cluster attrition IDs chosen purely from rng_flight
    anchor_idx = int(rng_flight.integers(0, N))
    d_anchor = np.linalg.norm(pos_init - pos_init[anchor_idx][None, :], axis=1)
    drop_ids = np.argsort(d_anchor)[: cfg.n_drop]

    quat_init = np.zeros((N, 4), dtype=np.float64)
    quat_init[:, 0] = 1.0  # identity scalar-first Hamilton quaternion
    mg = cfg.mass_kg * cfg.gravity_ms2

    state = SwarmState6DOF(
        pos=pos_init.copy(),
        vel=np.zeros((N, 3), dtype=np.float64),
        quat=quat_init,
        omega=np.zeros((N, 3), dtype=np.float64),
        alive=np.ones(N, dtype=bool),
        thrust_n=np.full(N, mg, dtype=np.float64),
        downwash_acc=np.zeros((N, 3), dtype=np.float64),
    )

    # Target & weaving jammer parameters (rng_rf)
    target_uv = (float(rng_rf.uniform(-0.18, 0.18)), float(rng_rf.uniform(-0.18, 0.18)))
    jam_base = [
        (0.38 + float(rng_rf.uniform(-0.05, 0.05)), 0.28 + float(rng_rf.uniform(-0.05, 0.05))),
        (-0.40 + float(rng_rf.uniform(-0.05, 0.05)), 0.25 + float(rng_rf.uniform(-0.05, 0.05))),
        (0.05 + float(rng_rf.uniform(-0.05, 0.05)), -0.45 + float(rng_rf.uniform(-0.05, 0.05))),
    ][: cfg.n_jammers]
    jam_omega = [float(rng_rf.uniform(0.55, 0.95)) for _ in range(cfg.n_jammers)]
    jam_phase = [float(rng_rf.uniform(0.0, 2.0 * math.pi)) for _ in range(cfg.n_jammers)]
    doa_hist: list[list[tuple[float, float]]] = [[] for _ in range(cfg.n_jammers)]

    # Persistent channel & spatial wind states
    ge_bad = np.zeros((N, N), dtype=bool)
    wind_state = np.zeros((N, 3), dtype=np.float64)

    # 1-step-delayed RF packet cache per UAV
    local_cache: list[dict[int, tuple[np.ndarray, np.ndarray, int, int]]] = [{} for _ in range(N)]
    prev_pos_noisy = pos_init.copy()
    prev_vel_noisy = np.zeros((N, 3), dtype=np.float64)
    prev_hops_global = np.zeros(N, dtype=np.int32)
    prev_alive = np.ones(N, dtype=bool)

    sinr_post_list: list[float] = []
    oracle_gap_list: list[float] = []
    sync_conn_list: list[float] = []
    max_hop_list: list[int] = []
    bytes_list: list[int] = []
    ctrl_ms_list: list[float] = []
    bf_ms_list: list[float] = []
    psl_q_snaps: list[float] = []
    psl_a_snaps: list[float] = []
    bw_snaps: list[float] = []
    telemetry: list[StepTelemetry] = []

    min_euclid_global = 1e9
    min_ellip_global = 1e9
    max_quat_norm_err = 0.0
    qp_infeasible_total = 0
    prox_activations_total = 0
    rotor_energy_j = 0.0
    maneuver_effort = 0.0
    aperture_d_final = 0.0

    for step in range(cfg.n_steps):
        t_s = step * cfg.dt_s

        # Apply contiguous cluster attrition at cfg.attrit_step
        if step == cfg.attrit_step and cfg.n_drop > 0:
            state.alive[drop_ids] = False

        idx_a = np.where(state.alive)[0]
        na = idx_a.size
        p_a = state.pos[idx_a]
        v_a = state.vel[idx_a]

        # Weaving jammers & 4 Hz noisy DOA measurements (strictly consumes rng_rf)
        jam_true: list[tuple[float, float]] = []
        for m in range(cfg.n_jammers):
            du = 0.085 * math.sin(jam_omega[m] * t_s + jam_phase[m])
            dv = 0.065 * math.sin(2.0 * jam_omega[m] * t_s + jam_phase[m])
            jam_true.append((
                float(np.clip(jam_base[m][0] + du, -0.78, 0.78)),
                float(np.clip(jam_base[m][1] + dv, -0.78, 0.78)),
            ))
        if step % 5 == 0:
            for m in range(cfg.n_jammers):
                doa_hist[m].append((
                    jam_true[m][0] + float(rng_rf.normal(0.0, DOA_NOISE_UV)),
                    jam_true[m][1] + float(rng_rf.normal(0.0, DOA_NOISE_UV)),
                ))
                if len(doa_hist[m]) > 3:
                    doa_hist[m].pop(0)
        jam_est = _doa_predict_quad(doa_hist, step)

        # Advance Gilbert-Elliott Markov channel (strictly consumes rng_comms)
        ge_bad = update_gilbert_elliott(ge_bad, cfg.packet_drop_prob, cfg.ge_p_gb, cfg.directed_loss, rng_comms)
        ge_alive = ge_bad[np.ix_(idx_a, idx_a)]

        # Lossy graph + centroid-rooted BFS sync tree
        adj_lossy, hops_a, parent_a, _root, lambda2 = build_lossy_graph_and_sync_tree(p_a, ge_alive, cfg, step)

        if step >= cfg.attrit_step:
            sync_conn_list.append(float(np.mean(hops_a >= 0)))
            if np.any(hops_a >= 0):
                max_hop_list.append(int(np.max(hops_a)))

        # Deliver 1-step-delayed noisy RF packets into safety cache
        for li, ui in enumerate(idx_a):
            ui_i = int(ui)
            stale = [uj for uj, (_, _, ls, _) in local_cache[ui_i].items() if (step - ls) > cfg.safety_cache_ttl_steps]
            for uj in stale:
                del local_cache[ui_i][uj]
            for lj, uj in enumerate(idx_a):
                uj_i = int(uj)
                # Node ui receives from uj iff edge (uj -> ui) succeeds
                if li != lj and adj_lossy[lj, li] and prev_alive[uj_i]:
                    local_cache[ui_i][uj_i] = (
                        prev_pos_noisy[uj_i].copy(),
                        prev_vel_noisy[uj_i].copy(),
                        step - 1,
                        int(prev_hops_global[uj_i]),
                    )

        # Zero-latency onboard optical/radar proximity fallback (r_prox = 4.0 m)
        dists_a = np.linalg.norm(p_a[:, None, :] - p_a[None, :, :], axis=-1)
        prox_p_noise = rng_comms.normal(0.0, cfg.prox_sigma_pos_m, size=(na, na, 3))
        prox_v_noise = rng_comms.normal(0.0, cfg.prox_sigma_vel_ms, size=(na, na, 3))
        prox_neighbors: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(na)]
        for li in range(na):
            for lj in range(na):
                if li != lj and dists_a[li, lj] <= cfg.r_prox_m:
                    # Pack (uj_global, p_prox, v_prox) so controller can match & override RF cache
                    prox_neighbors[li].append((
                        int(idx_a[lj]),  # type: ignore[arg-type]
                        p_a[lj] + prox_p_noise[li, lj],
                        v_a[lj] + prox_v_noise[li, lj],
                    ))

        # Snapshot current noisy telemetry for next step's 1-step-delayed packets (rng_comms)
        cur_pos_noisy = state.pos + rng_comms.normal(0.0, cfg.sigma_pos_m, size=(N, 3))
        cur_vel_noisy = state.vel + rng_comms.normal(0.0, cfg.sigma_vel_ms, size=(N, 3))
        cur_hops_global = np.full(N, -1, dtype=np.int32)
        cur_hops_global[idx_a] = hops_a
        cur_alive = state.alive.copy()

        # Run flight controller
        ctrl_out = ctrl_obj.compute(
            step=step,
            state=state,
            idx_alive=idx_a,
            pos_init=pos_init,
            hops=hops_a,
            local_cache=local_cache,
            prox_neighbors=prox_neighbors,
            cfg=cfg,
        )
        qp_infeasible_total += ctrl_out.qp_infeasible_count
        prox_activations_total += ctrl_out.prox_active_count
        ctrl_ms_list.append(ctrl_out.ctrl_time_ms)
        maneuver_effort += float(np.sum(np.linalg.norm(ctrl_out.a_cmd, axis=1) * np.linalg.norm(v_a, axis=1))) * cfg.mass_kg * cfg.dt_s

        # RF phase-center evaluation (strictly consumes rng_rf)
        p_ant_all, z_axes_all = antenna_positions_and_axes(state, cfg.ant_lever_body_m)
        p_ant_a = p_ant_all[idx_a]
        z_axes_a = z_axes_all[idx_a]
        p_ant_est = p_ant_a + rng_rf.normal(0.0, cfg.sigma_pos_m, size=(na, 3))
        phi_clk = sample_lca_clock_phases(hops_a, parent_a, cfg, rng_rf)
        phase_err = np.exp(1j * phi_clk)

        # Beamformer step
        if isinstance(bf_obj, _CompressedADMMBeamformer):
            bf_out = bf_obj.compute(
                p_ant=p_ant_est,
                z_axes=z_axes_a,
                hops=hops_a,
                parent=parent_a,
                adj_lossy=adj_lossy,
                target_uv=target_uv,
                jammers_est=jam_est,
                cfg=cfg,
                rng_comms=None,
                idx_alive=idx_a,
            )
        else:
            bf_out = bf_obj.compute(
                p_ant=p_ant_est,
                z_axes=z_axes_a,
                hops=hops_a,
                parent=parent_a,
                adj_lossy=adj_lossy,
                target_uv=target_uv,
                jammers_est=jam_est,
                cfg=cfg,
                rng_comms=None,
            )
        bytes_list.append(bf_out.bytes_exchanged)
        bf_ms_list.append(bf_out.bf_time_ms)

        # True RF SINR evaluation using 6-DOF lever-arm phase center & true boresight tilt
        a_s_true = exact_steering_vec_6dof(p_ant_a, z_axes_a, target_uv, cfg.target_range_m, k0) * phase_err
        a_j_true_list = [exact_steering_vec_6dof(p_ant_a, z_axes_a, juv, None, k0) * phase_err for juv in jam_true]
        sinr_db = _eval_sinr_db(bf_out.weights, a_s_true, a_j_true_list, cfg)

        # Post-attrition steady-state metrics & oracle SINR gap
        if step >= 80 or (cfg.n_drop == 0 and step >= 20):
            sinr_post_list.append(sinr_db)
            w_oracle = _compute_oracle_mvdr_weights(p_ant_est, z_axes_a, hops_a, parent_a, target_uv, jam_est, cfg)
            sinr_oracle_db = _eval_sinr_db(w_oracle, a_s_true, a_j_true_list, cfg)
            oracle_gap_list.append(sinr_db - sinr_oracle_db)

        if step in (85, 100, 119):
            pq, pa, bw = compute_nyquist_psl_db(
                p_ant_a, bf_out.weights, target_uv, k0, lambda_m, grid_n=211, range_m=cfg.target_range_m
            )
            psl_q_snaps.append(pq)
            psl_a_snaps.append(pa)
            bw_snaps.append(bw)
            if na > 1:
                aperture_d_final = float(np.max(dists_a))

        # Spatial wind Cholesky step (strictly consumes rng_flight)
        wind_alive_prev = wind_state[idx_a]
        wind_alive = step_spatial_wind_cholesky(wind_alive_prev, p_a, cfg, step, rng_flight)
        wind_state[idx_a] = wind_alive

        # Advance 6-DOF rigid-body quadrotor physics over n_substeps
        state, step_e_j, min_euc_sub, min_el_sub = step_quadrotor_6dof(state, ctrl_out.a_cmd, wind_alive, cfg)
        rotor_energy_j += step_e_j

        q_err = float(np.max(np.abs(np.linalg.norm(state.quat[idx_a], axis=1) - 1.0)))
        if q_err > max_quat_norm_err:
            max_quat_norm_err = q_err
        if min_euc_sub < min_euclid_global:
            min_euclid_global = min_euc_sub
        if min_el_sub < min_ellip_global:
            min_ellip_global = min_el_sub

        if keep_telemetry:
            R_now = quat_to_rotmat(state.quat[idx_a])
            tilt_deg = float(np.max(np.degrees(np.arccos(np.clip(R_now[:, 2, 2], -1.0, 1.0)))))
            max_dw = float(np.max(np.linalg.norm(state.downwash_acc[idx_a], axis=1)))
            conn_frac = float(np.mean(hops_a >= 0))
            avg_mh = float(np.max(hops_a)) if np.any(hops_a >= 0) else 0.0
            telemetry.append(
                StepTelemetry(
                    step=step,
                    t_s=t_s,
                    sinr_db=sinr_db,
                    min_euclid_m=min_euc_sub,
                    min_ellip_m=min_el_sub,
                    max_quat_norm_err=q_err,
                    max_tilt_deg=tilt_deg,
                    max_downwash_ms2=max_dw,
                    sync_conn_frac=conn_frac,
                    avg_max_hop=avg_mh,
                    graph_lambda2=lambda2,
                    qp_infeasible_count=ctrl_out.qp_infeasible_count,
                    prox_active_count=ctrl_out.prox_active_count,
                    rotor_power_w=step_e_j / cfg.dt_s,
                    bytes_exchanged=bf_out.bytes_exchanged,
                    consensus_residual=bf_out.consensus_residual,
                    pos_alive=state.pos[idx_a].copy(),
                    pos_ant_alive=p_ant_a.copy(),
                )
            )

        prev_pos_noisy = cur_pos_noisy
        prev_vel_noisy = cur_vel_noisy
        prev_hops_global = cur_hops_global
        prev_alive = cur_alive

    peak_mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    sinr_arr = np.asarray(sinr_post_list, dtype=np.float64) if sinr_post_list else np.array([0.0])

    return RolloutResult(
        method=method,
        regime_id=regime_id,
        seed=int(seed),
        sinr_post_mean_db=float(np.mean(sinr_arr)),
        sinr_post_p10_db=float(np.percentile(sinr_arr, 10)),
        sinr_vs_oracle_gap_db=float(np.mean(oracle_gap_list)) if oracle_gap_list else 0.0,
        min_euclid_m=float(min_euclid_global),
        min_ellip_m=float(min_ellip_global),
        safe_euclid=bool(min_euclid_global >= cfg.d_xy_m),
        safe_ellip=bool(min_ellip_global >= cfg.d_xy_m),
        qp_infeasible_total=int(qp_infeasible_total),
        prox_activations_total=int(prox_activations_total),
        sync_conn_pct=float(100.0 * np.mean(sync_conn_list)) if sync_conn_list else 100.0,
        avg_max_hop=float(np.mean(max_hop_list)) if max_hop_list else 0.0,
        max_quat_norm_err=float(max_quat_norm_err),
        rotor_energy_kj=float(rotor_energy_j * 1e-3),
        maneuver_effort=float(maneuver_effort),
        nyquist_q_psl_dbc=float(np.mean(psl_q_snaps)) if psl_q_snaps else 0.0,
        nyquist_a_psl_dbc=float(np.mean(psl_a_snaps)) if psl_a_snaps else 0.0,
        beamwidth_deg=float(np.mean(bw_snaps)) if bw_snaps else 0.0,
        aperture_d_m=float(aperture_d_final),
        mean_bytes_per_step=float(np.mean(bytes_list)) if bytes_list else 0.0,
        mean_ctrl_ms=float(np.mean(ctrl_ms_list)) if ctrl_ms_list else 0.0,
        mean_bf_ms=float(np.mean(bf_ms_list)) if bf_ms_list else 0.0,
        peak_mem_mb=float(peak_mem_mb),
        telemetry=telemetry,
    )
