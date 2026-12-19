"""Four strongest fair classical/reference baselines for Project B.

Matches `docs/physics_charter.md` and `docs/interfaces.md` verbatim with:
  - Identical physical observations (6-DOF antenna lever-arm phase centers, boresight axes,
    lossy sync-tree hops/parents, and 4 Hz Quad-DOA target/jammer estimates).
  - Zero unseeded `np.random` globals (all routines are deterministic given observed inputs).
  - Exact unit-gain constraint `w^H a_s = 1` across every beamformer.

Baselines:
  1. `CentralizedOracleMVDR` (RF Upper Bound):
     Centralized CM/DM + Certified ISSf-HOCBF-QP (true neighbor state) paired with exact
     centralized `N x N` full-covariance MVDR + Projected-3D CMT + generalized LCA-correlated
     Ruze taper `T_ij = exp(-0.5 * Var(phi_i - phi_j))`. Records true `O(N^2)` central
     aggregation byte count for fair bandwidth Pareto comparison.
  2. `Paper2NonISSfHOCBF` (Strongest Prior Flight Baseline):
     Paper #2's `D4_RelayFlock` decentralized reactive control + 4-pass alternating projection
     non-ISSf braking-barrier filter (NO `delta_issf(w_max)` wind margin, NO `delta_age`
     packet-age inflation, and NO `r_prox` onboard proximity fallback) paired with centralized
     marginal Ruze-Exact MVDR+CMT.
  3. `StaticMatchedFilter` (Zero-Coordination Lower Bound):
     PD position hold to initial 3D template (no active reconfiguration; optional ISSf-HOCBF-QP
     matching `docs/interfaces.md` Section 4.5) paired with matched-filter beamforming
     `w = a_s / ||a_s||^2` (zero interference nulling, `0` bytes exchanged).
  4. `LocalDiagonalBeamformer` (Naive Distributed RF Baseline):
     Same Local Flock + Certified ISSf-HOCBF-QP + `r_prox` flight stack as the proposed method,
     paired with 1-hop local neighbor sub-array MVDR+CMT (default `mode="local_1hop_subarray"`,
     zero global consensus/ADMM) or strict diagonal-only weighting (`mode="diagonal_only"`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from src.types import BeamformerOutput, ControllerOutput, SimConfig, SwarmState6DOF


def _get_src_steering():
    try:
        from src.quadrotor_6dof import exact_steering_vec_6dof
        return exact_steering_vec_6dof
    except ImportError:
        return None


def _get_src_issf():
    try:
        from src.issf_hocbf_qp import (
            compute_local_flock_nominal,
            solve_issf_hocbf_qp_agent,
        )
        return compute_local_flock_nominal, solve_issf_hocbf_qp_agent
    except ImportError:
        return None, None


BASELINE_KEYS: tuple[str, ...] = (
    "CentralizedOracleMVDR",
    "Paper2NonISSfHOCBF",
    "StaticMatchedFilter",
    "LocalDiagonalBeamformer",
    "NonISSf_NoProx",
    "NonISSf_PlusProx",
    "ISSf_NoProx",
    "ISSf_PlusProx",
    "LocalFlock_NonISSf_NoProx",
    "LocalFlock_NonISSf_PlusProx",
)

# Paper #2 inherited safety constants for faithful Paper2NonISSfHOCBF reproduction
_PAPER2_ELLIPSOID_Z_SCALE: float = 1.40
_PAPER2_D_SAFE_BARRIER_M: float = 1.85


def _k0_from_cfg(cfg: SimConfig) -> float:
    return 2.0 * math.pi * cfg.f0_hz / cfg.c0_ms


def _clip_accel(a_vec: np.ndarray, a_max: float) -> np.ndarray:
    norm = float(np.linalg.norm(a_vec))
    if norm > a_max and norm > 1e-12:
        return a_vec * (a_max / norm)
    return a_vec


def exact_steering_vec_local(
    p_ant: np.ndarray,
    z_axes: np.ndarray | None,
    uv: tuple[float, float],
    range_m: float | None,
    k0: float,
) -> np.ndarray:
    """Exact 6-DOF tilt-coupled steering vector matching Charter Eq. (89).

    Uses `src.quadrotor_6dof.exact_steering_vec_6dof` when available.
    """
    p_ant = np.asarray(p_ant, dtype=np.float64)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return np.zeros(0, dtype=np.complex128)
    if z_axes is None:
        z_eff = np.zeros((n_a, 3), dtype=np.float64)
        z_eff[:, 2] = 1.0
    else:
        z_eff = np.asarray(z_axes, dtype=np.float64)

    _src_steering = _get_src_steering()
    if _src_steering is not None:
        return _src_steering(p_ant, z_eff, uv, range_m, k0)

    u, v = float(uv[0]), float(uv[1])
    w = math.sqrt(max(1.0 - u * u - v * v, 1e-6))
    k_far = np.array([u, v, w], dtype=np.float64)

    if range_m is not None:
        r_t = float(range_m) * k_far
        diff = r_t[None, :] - p_ant
        dist = np.linalg.norm(diff, axis=1)
        dist_safe = np.maximum(dist, 1e-9)
        k_hat = diff / dist_safe[:, None]
        phase = k0 * (float(range_m) - dist)
    else:
        k_hat = np.broadcast_to(k_far[None, :], (n_a, 3))
        phase = k0 * (p_ant @ k_far)

    cos_th = np.einsum("ij,ij->i", k_hat, z_eff)
    gain = np.power(np.maximum(0.05, cos_th), 0.75)
    return gain * np.exp(1j * phase)


def compute_projected_3d_cmt_matrix(
    p_ant: np.ndarray,
    jam_uv: tuple[float, float],
    k0: float,
    sigma_u: float = 0.008,
) -> np.ndarray:
    """Exact 3D projected-baseline Mailloux-Zatman-Guerci CMT matrix (Charter Eq. 191)."""
    p_ant = np.asarray(p_ant, dtype=np.float64)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if sigma_u <= 0.0:
        return np.ones((n_a, n_a), dtype=np.float64)
    u, v = float(jam_uv[0]), float(jam_uv[1])
    w = math.sqrt(max(1.0 - u * u - v * v, 0.05))
    bx = p_ant[:, 0] - (u / w) * p_ant[:, 2]
    by = p_ant[:, 1] - (v / w) * p_ant[:, 2]
    du2 = (bx[:, None] - bx[None, :]) ** 2 + (by[:, None] - by[None, :]) ** 2
    alpha = 0.5 * (k0 * sigma_u) ** 2
    return np.exp(-alpha * du2)


def _marginal_ruze_coherence(hops: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Exact local marginal Ruze coherence factor c_i (Charter Eq. 131)."""
    hops = np.asarray(hops, dtype=np.int32)
    k0 = _k0_from_cfg(cfg)
    var_pos = (k0 * cfg.sigma_pos_m) ** 2
    var_base = cfg.sigma_base_rad ** 2
    var_hop = cfg.sigma_hop_rad ** 2
    conn = hops >= 0
    var_tot = np.where(conn, var_base + np.maximum(hops, 0) * var_hop + var_pos, 0.0)
    return np.where(conn, np.exp(-0.5 * var_tot), 0.0)


def build_lca_taper_matrix(
    hops: np.ndarray,
    parent: np.ndarray | None,
    sigma_base_rad: float,
    sigma_hop_rad: float,
    sigma_pos_rad: float,
) -> np.ndarray:
    """Exact generalized LCA-correlated Ruze taper matrix `T_ij = exp(-0.5 * Var(phi_i - phi_j))`.

    Matches Charter Eq. (128)-(129) with position residual RMS included on `i != j`:
        Var(phi_i)      = sigma_base^2 + sigma_pos^2 + h_i * sigma_hop^2
        Cov(phi_i,phi_j)= d_LCA(i, j) * sigma_hop^2     (root has depth 0, i != j)
        Var(phi_i-phi_j)= (h_i + h_j - 2*d_LCA)*sigma_hop^2 + 2*(sigma_base^2 + sigma_pos^2)
    For `i == j`: `T_ii = 1.0` (exact second moment for both connected and disconnected nodes).
    For disconnected nodes (`hops[i] < 0`): `T_ij = 0.0` for all `j != i`.
    """
    hops = np.asarray(hops, dtype=np.int32)
    n_a = hops.shape[0]
    if n_a == 0:
        return np.zeros((0, 0), dtype=np.float64)

    var_node_const = sigma_base_rad ** 2 + sigma_pos_rad ** 2
    var_hop = sigma_hop_rad ** 2

    if parent is None:
        # Graceful fallback to marginal Ruze cross-coherence if parent array not supplied
        conn = hops >= 0
        c = np.where(conn, np.exp(-0.5 * (var_node_const + np.maximum(hops, 0) * var_hop)), 0.0)
        t_mat = np.outer(c, c)
        np.fill_diagonal(t_mat, 1.0)
        return t_mat

    parent = np.asarray(parent, dtype=np.int32)
    ancestors: list[list[int]] = [[] for _ in range(n_a)]
    for i in range(n_a):
        if hops[i] < 0:
            continue
        chain: list[int] = []
        cur = i
        visited_guard = 0
        while cur >= 0 and visited_guard < n_a + 1:
            chain.append(cur)
            nxt = int(parent[cur])
            if nxt == cur:
                break
            cur = nxt
            visited_guard += 1
        chain.reverse()
        ancestors[i] = chain

    t_mat = np.zeros((n_a, n_a), dtype=np.float64)
    np.fill_diagonal(t_mat, 1.0)

    for i in range(n_a):
        if hops[i] < 0:
            continue
        hi = int(hops[i])
        ai = ancestors[i]
        for j in range(i + 1, n_a):
            if hops[j] < 0:
                continue
            hj = int(hops[j])
            aj = ancestors[j]
            common_len = 0
            for xi, xj in zip(ai, aj):
                if xi == xj:
                    common_len += 1
                else:
                    break
            # Root depth = 0, so shared tree edges = common_len - 1
            d_lca = max(0, common_len - 1) if common_len > 0 else 0
            var_diff = max(0.0, (hi + hj - 2 * d_lca) * var_hop + 2.0 * var_node_const)
            val = math.exp(-0.5 * var_diff)
            t_mat[i, j] = val
            t_mat[j, i] = val
    return t_mat


def _solve_mvdr_unit_gain(cov: np.ndarray, a_s: np.ndarray) -> np.ndarray:
    """Solve `min w^H R w s.t. w^H a_s = 1` cleanly with safe singular fallback."""
    n_a = a_s.shape[0]
    if n_a == 0:
        return np.zeros(0, dtype=np.complex128)
    try:
        w = np.linalg.solve(cov, a_s)
    except np.linalg.LinAlgError:
        diag = np.maximum(np.real(np.diag(cov)), 1e-6)
        w = a_s / diag
    denom = np.vdot(w, a_s)
    if abs(denom) < 1e-12 or not np.all(np.isfinite(w)):
        return a_s / max(float(np.vdot(a_s, a_s).real), 1e-12)
    return w / np.conj(denom)


def _centralized_agg_bytes(n_a: int) -> int:
    """Lower-bound O(N^2) byte count for centralized Hermitian covariance fusion.

    Counts complex128 (16 B) Hermitian upper triangle `N(N+1)/2` + target steering vector `N`
    + returned weight vector `N` + per-node metadata header (32 B/node).
    """
    return int(16 * (n_a * (n_a + 1) // 2 + 2 * n_a) + 32 * n_a)


def _local_1hop_agg_bytes(adj_lossy: np.ndarray) -> int:
    """O(1)-per-edge byte count for 1-hop state exchange (p_ant 24B + z_axis 24B + c 8B + hop 4B)."""
    n_edges = int(np.sum(np.asarray(adj_lossy, dtype=bool)))
    return 60 * n_edges


# ---------------------------------------------------------------------------
# Beamformer Functional Solvers
# ---------------------------------------------------------------------------

def solve_mvdr_centralized_oracle(
    p_ant: np.ndarray,
    z_axes: np.ndarray | None,
    hops: np.ndarray,
    parent: np.ndarray | None,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
) -> BeamformerOutput:
    """Baseline 1 Beamformer: Exact centralized N x N MVDR + Projected-3D CMT + LCA taper."""
    t0 = time.perf_counter()
    p_ant = np.asarray(p_ant, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int32)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return BeamformerOutput(
            weights=np.zeros(0, dtype=np.complex128),
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=0.0,
            bf_time_ms=0.0,
        )

    k0 = _k0_from_cfg(cfg)
    a_s = exact_steering_vec_local(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    t_lca = build_lca_taper_matrix(
        hops=hops,
        parent=parent,
        sigma_base_rad=cfg.sigma_base_rad,
        sigma_hop_rad=cfg.sigma_hop_rad,
        sigma_pos_rad=k0 * cfg.sigma_pos_m,
    )

    cov = (1.0 + cfg.diag_load_sigma2) * np.eye(n_a, dtype=np.complex128)
    for juv in jammers_est:
        a_j = exact_steering_vec_local(p_ant, z_axes, juv, None, k0)
        t_cmt = compute_projected_3d_cmt_matrix(p_ant, juv, k0=k0, sigma_u=cfg.cmt_sigma_u)
        cov += cfg.jammer_inr_lin * (t_lca * np.outer(a_j, a_j.conj()) * t_cmt)

    weights = _solve_mvdr_unit_gain(cov, a_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BeamformerOutput(
        weights=weights,
        bytes_exchanged=_centralized_agg_bytes(n_a),
        rounds_run=1,
        consensus_residual=0.0,
        sinr_gap_vs_oracle_db=0.0,
        bf_time_ms=elapsed_ms,
    )


def solve_mvdr_ruze_exact(
    p_ant: np.ndarray,
    z_axes: np.ndarray | None,
    hops: np.ndarray,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
) -> BeamformerOutput:
    """Centralized marginal Ruze-Exact MVDR+CMT (paired with Paper2NonISSfHOCBF)."""
    t0 = time.perf_counter()
    p_ant = np.asarray(p_ant, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int32)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return BeamformerOutput(
            weights=np.zeros(0, dtype=np.complex128),
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=None,
            bf_time_ms=0.0,
        )

    k0 = _k0_from_cfg(cfg)
    a_s = exact_steering_vec_local(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    c = _marginal_ruze_coherence(hops, cfg)
    c_outer = np.outer(c, c)
    inc_fac = 1.0 - c * c

    cov = (1.0 + cfg.diag_load_sigma2) * np.eye(n_a, dtype=np.complex128)
    diag_inc = np.zeros(n_a, dtype=np.float64)
    for juv in jammers_est:
        a_j = exact_steering_vec_local(p_ant, z_axes, juv, None, k0)
        t_cmt = compute_projected_3d_cmt_matrix(p_ant, juv, k0=k0, sigma_u=cfg.cmt_sigma_u)
        cov += cfg.jammer_inr_lin * (c_outer * np.outer(a_j, a_j.conj()) * t_cmt)
        diag_inc += cfg.jammer_inr_lin * inc_fac * (np.abs(a_j) ** 2)
    cov[np.diag_indices(n_a)] += diag_inc

    weights = _solve_mvdr_unit_gain(cov, a_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BeamformerOutput(
        weights=weights,
        bytes_exchanged=_centralized_agg_bytes(n_a),
        rounds_run=1,
        consensus_residual=0.0,
        sinr_gap_vs_oracle_db=None,
        bf_time_ms=elapsed_ms,
    )


def solve_matched_filter(
    p_ant: np.ndarray,
    z_axes: np.ndarray | None,
    target_uv: tuple[float, float],
    cfg: SimConfig,
) -> BeamformerOutput:
    """Baseline 3 Beamformer: Matched filter `w = a_s / ||a_s||^2` (zero nulling, 0 bytes)."""
    t0 = time.perf_counter()
    p_ant = np.asarray(p_ant, dtype=np.float64)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return BeamformerOutput(
            weights=np.zeros(0, dtype=np.complex128),
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=None,
            bf_time_ms=0.0,
        )

    k0 = _k0_from_cfg(cfg)
    a_s = exact_steering_vec_local(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    denom = max(float(np.vdot(a_s, a_s).real), 1e-12)
    weights = a_s / denom
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BeamformerOutput(
        weights=weights,
        bytes_exchanged=0,
        rounds_run=0,
        consensus_residual=0.0,
        sinr_gap_vs_oracle_db=None,
        bf_time_ms=elapsed_ms,
    )


def solve_local_diagonal_bf(
    p_ant: np.ndarray,
    z_axes: np.ndarray | None,
    hops: np.ndarray,
    adj_lossy: np.ndarray | None,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
    mode: Literal["local_1hop_subarray", "diagonal_only"] = "local_1hop_subarray",
) -> BeamformerOutput:
    """Baseline 4 Beamformer: Strictly local RF weighting with zero global consensus.

    - `mode="local_1hop_subarray"` (default, strongest fair baseline): each UAV `i` builds
      only its own 1-hop neighbor sub-array MVDR+CMT covariance over `{i} U N_i` from active
      edges `adj_lossy[i, :]` and extracts its own scalar weight `w_tilde[i]`.
    - `mode="diagonal_only"`: pure per-element diagonal weighting `w_tilde[i] = a_s[i] / d_i`
      with zero neighbor communication (`0` bytes).

    Global array weights are scaled to satisfy `w^H a_s = 1` (SINR is scale-invariant).
    """
    t0 = time.perf_counter()
    p_ant = np.asarray(p_ant, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int32)
    n_a = p_ant.shape[0]
    if n_a == 0:
        return BeamformerOutput(
            weights=np.zeros(0, dtype=np.complex128),
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=None,
            bf_time_ms=0.0,
        )

    k0 = _k0_from_cfg(cfg)
    a_s = exact_steering_vec_local(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    c = _marginal_ruze_coherence(hops, cfg)
    inc_fac = 1.0 - c * c
    a_j_list = [exact_steering_vec_local(p_ant, z_axes, juv, None, k0) for juv in jammers_est]

    d_diag = np.full(n_a, 1.0 + cfg.diag_load_sigma2, dtype=np.float64)
    for a_j in a_j_list:
        d_diag += cfg.jammer_inr_lin * inc_fac * (np.abs(a_j) ** 2)

    if mode == "diagonal_only" or adj_lossy is None:
        w_tilde = a_s / np.maximum(d_diag, 1e-9)
        bytes_ex = 0
        rounds = 0
    else:
        adj_bool = np.asarray(adj_lossy, dtype=bool).copy()
        np.fill_diagonal(adj_bool, False)
        w_tilde = np.zeros(n_a, dtype=np.complex128)
        for i in range(n_a):
            nbrs = np.where(adj_bool[i])[0]
            if nbrs.size == 0:
                w_tilde[i] = a_s[i] / max(d_diag[i], 1e-9)
                continue
            sub = np.empty(1 + nbrs.size, dtype=np.int32)
            sub[0] = i
            sub[1:] = nbrs
            m = sub.size
            p_sub = p_ant[sub]
            c_sub = c[sub]
            c_out = np.outer(c_sub, c_sub)
            a_s_sub = a_s[sub]
            cov_sub = np.diag(d_diag[sub].astype(np.complex128))
            for juv, a_j in zip(jammers_est, a_j_list):
                aj_sub = a_j[sub]
                t_cmt_sub = compute_projected_3d_cmt_matrix(
                    p_sub, juv, k0=k0, sigma_u=cfg.cmt_sigma_u
                )
                cov_sub += cfg.jammer_inr_lin * (
                    c_out * np.outer(aj_sub, aj_sub.conj()) * t_cmt_sub
                )
            try:
                w_sub = np.linalg.solve(cov_sub, a_s_sub)
                w_tilde[i] = w_sub[0]
            except np.linalg.LinAlgError:
                w_tilde[i] = a_s[i] / max(d_diag[i], 1e-9)
        bytes_ex = _local_1hop_agg_bytes(adj_bool)
        rounds = 1

    denom = np.vdot(w_tilde, a_s)
    if abs(denom) < 1e-12 or not np.all(np.isfinite(w_tilde)):
        weights = a_s / max(float(np.vdot(a_s, a_s).real), 1e-12)
    else:
        weights = w_tilde / np.conj(denom)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BeamformerOutput(
        weights=weights,
        bytes_exchanged=bytes_ex,
        rounds_run=rounds,
        consensus_residual=float("nan"),
        sinr_gap_vs_oracle_db=None,
        bf_time_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Flight Controller Laws & Filters
# ---------------------------------------------------------------------------

def centralized_cmdm_nominal(
    pos_alive: np.ndarray,
    vel_alive: np.ndarray,
    pos_init_alive: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """Centralized CM/DM nominal controller (exact global state, box-centered & wind-damped).

    Tracks the surviving rigid formation shape centered in the airspace so coherent
    `L_c = 12 m` wind cannot shove the array into the box walls and break `r_comm = 4.50 m`
    sync connectivity (keeping `CentralizedOracleMVDR` a genuine RF upper bound).
    """
    n_a = pos_alive.shape[0]
    if n_a == 0:
        return np.zeros((0, 3), dtype=np.float64)
    cm_cur = np.mean(pos_alive, axis=0)
    cm_ref = np.mean(pos_init_alive, axis=0)
    v_cm = np.mean(vel_alive, axis=0)

    # Center surviving template in the box (max wall clearance) with damped CM + DM loops
    target = pos_init_alive - cm_ref[None, :]
    target[:, 2] = pos_init_alive[:, 2]

    # Strong CM station-keeping against coherent wind + crisp DM shape maintenance
    a_cm = -1.8 * cm_cur - 2.4 * v_cm
    a_cm[2] = -1.6 * cm_cur[2] - 2.2 * v_cm[2]
    a_dm = 2.6 * ((target - target.mean(axis=0, keepdims=True)) - (pos_alive - cm_cur[None, :])) - 2.2 * (vel_alive - v_cm[None, :])
    a_nom = a_cm[None, :] + a_dm

    # Soft per-agent wall cushion (never kicks opposite-side drones violently)
    for ax, lim in (
        (0, cfg.box_xy_half_m - 1.5),
        (1, cfg.box_xy_half_m - 1.5),
        (2, cfg.box_z_half_m - 0.55),
    ):
        over = pos_alive[:, ax] - lim
        under = -lim - pos_alive[:, ax]
        m_hi = over > 0.0
        m_lo = under > 0.0
        if np.any(m_hi):
            a_nom[m_hi, ax] -= 4.5 * over[m_hi] + 1.8 * np.maximum(0.0, vel_alive[m_hi, ax])
        if np.any(m_lo):
            a_nom[m_lo, ax] += 4.5 * under[m_lo] + 1.8 * np.maximum(0.0, -vel_alive[m_lo, ax])
    return a_nom


def paper2_d4_nominal(
    p_i: np.ndarray,
    v_i: np.ndarray,
    z_init_i: float,
    u_id: int,
    hop_i: int,
    nbrs_cohesion: list[tuple[np.ndarray, np.ndarray, int, int]],
    cfg: SimConfig,
) -> np.ndarray:
    """Faithful port of Paper #2 `D4_RelayFlock` decentralized reactive control law.

    Each element of `nbrs_cohesion` is `(p_j, v_j, age_steps, hop_j)`.
    Also accepts 3-tuples `(p_j, v_j, age_steps)` (defaults `hop_j = 0`).
    """
    a_nom = np.zeros(3, dtype=np.float64)
    if nbrs_cohesion:
        v_nbrs = [item[1] for item in nbrs_cohesion]
        v_nbr_mean = np.mean(v_nbrs, axis=0)
        a_nom += 1.15 * (v_nbr_mean - v_i) - 0.45 * v_i

        # Aperiodic pairwise repulsion to avoid crystallization
        r_des = 2.45 + 0.16 * math.sin(1.7 * float(u_id))
        f_rep = np.zeros(3, dtype=np.float64)
        best_parent: tuple[np.ndarray, float] | None = None
        best_hop = 999
        for item in nbrs_cohesion:
            p_n = item[0]
            h_n = int(item[3]) if len(item) >= 4 else 0
            d_vec = p_i - p_n
            d_norm = float(np.linalg.norm(d_vec))
            if 1e-4 < d_norm < r_des:
                f_rep += 2.2 * (r_des - d_norm) * (d_vec / d_norm)
            if h_n >= 0 and (
                h_n < best_hop or (h_n == best_hop and (best_parent is None or d_norm < best_parent[1]))
            ):
                best_hop = h_n
                best_parent = (p_n, d_norm)
        a_nom += f_rep

        # Sync-bridge relay tether (D4 signature mechanism)
        if best_parent is not None:
            p_par, d_par = best_parent
            dir_par = (p_par - p_i) / max(d_par, 1e-4)
            if hop_i < 0:
                a_nom += 2.8 * max(0.0, d_par - 2.4) * dir_par
            elif hop_i >= 2 and d_par > 2.6:
                a_nom += 1.6 * (d_par - 2.6) * dir_par
            elif hop_i == 1 and d_par > (0.78 * cfg.comm_range_m):
                a_nom += 0.65 * (d_par - 0.78 * cfg.comm_range_m) * dir_par

        # Interior missing-sector gap fill
        if len(nbrs_cohesion) >= 2:
            angles = sorted(
                math.atan2(float(item[0][1] - p_i[1]), float(item[0][0] - p_i[0]))
                for item in nbrs_cohesion
            )
            max_gap = 0.0
            gap_mid = 0.0
            for idx in range(len(angles)):
                nxt = angles[(idx + 1) % len(angles)]
                gap = nxt - angles[idx]
                if idx == len(angles) - 1:
                    gap += 2.0 * math.pi
                if gap > max_gap:
                    max_gap = gap
                    gap_mid = angles[idx] + 0.5 * gap
            if max_gap > 1.85:
                a_nom[0] += 0.16 * math.cos(gap_mid)
                a_nom[1] += 0.16 * math.sin(gap_mid)
    else:
        a_nom -= 1.5 * v_i

    a_nom[2] += 2.2 * (z_init_i - p_i[2]) - 1.8 * v_i[2]
    for ax, lim in (
        (0, cfg.box_xy_half_m - 1.3),
        (1, cfg.box_xy_half_m - 1.3),
        (2, cfg.box_z_half_m - 0.55),
    ):
        if p_i[ax] > lim:
            a_nom[ax] -= 7.5 * (p_i[ax] - lim) + 2.2 * max(0.0, float(v_i[ax]))
        elif p_i[ax] < -lim:
            a_nom[ax] += 7.5 * (-lim - p_i[ax]) + 2.2 * max(0.0, float(-v_i[ax]))
    return a_nom


def paper2_non_issf_filter(
    p_i: np.ndarray,
    v_i: np.ndarray,
    a_nom_i: np.ndarray,
    nbr_safety: list[tuple[np.ndarray, np.ndarray, int]],
    cfg: SimConfig,
    use_paper2_linear_age: bool = False,
) -> tuple[np.ndarray, bool, float]:
    """Paper #2's 4-pass alternating-projection non-ISSf braking-barrier filter.

    Explicitly omits:
      - `delta_issf(w_max)` worst-case wind/downwash disturbance margin
      - `delta_age(tau_ij)` quadratic packet-age uncertainty tube (unless optional legacy linear
        term is enabled)
      - `r_prox` zero-latency onboard optical/radar proximity fallback

    Returns `(a_cmd, non_saturated_flag, max_constraint_deficit)`.
    """
    a_out = np.array(a_nom_i, dtype=np.float64, copy=True)
    scale_vec = np.array([1.0, 1.0, 1.0 / _PAPER2_ELLIPSOID_Z_SCALE], dtype=np.float64)
    a_max = cfg.a_max_ms2
    constraints: list[tuple[np.ndarray, float]] = []

    for item in nbr_safety:
        p_j, v_j, age_steps = item[0], item[1], int(item[2])
        dt_age = age_steps * cfg.dt_s
        p_j_est = p_j + v_j * dt_age
        age_margin = (0.045 * age_steps + 0.05) if use_paper2_linear_age else 0.0

        diff = (p_i - p_j_est) * scale_vec
        dist = float(np.linalg.norm(diff))
        if dist < 1e-6 or dist > (_PAPER2_D_SAFE_BARRIER_M + 2.0):
            continue
        n_hat = diff / dist
        v_rel = float(np.dot((v_i - v_j) * scale_vec, n_hat))
        closing = max(0.0, -v_rel)
        d_req = _PAPER2_D_SAFE_BARRIER_M + age_margin
        h_brake = dist - d_req - (closing * closing) / (4.0 * 0.65 * a_max)
        if h_brake < 0.45 or (v_rel + 2.4 * (dist - d_req) < 0.0):
            a_req = max(0.0, 1.5 + 5.8 * max(0.0, 0.45 - h_brake) + 4.2 * closing)
            if dist < d_req:
                a_req = max(a_req, 3.5 + 8.0 * (d_req - dist) + 4.5 * closing)
            push_dir = n_hat * scale_vec
            push_dir /= max(float(np.linalg.norm(push_dir)), 1e-6)
            constraints.append((push_dir, min(a_req, 0.92 * a_max)))

    if constraints:
        constraints.sort(key=lambda c: c[1])
        for _ in range(4):
            for push_dir, a_req in constraints:
                proj = float(np.dot(a_out, push_dir))
                if proj < a_req:
                    a_out = a_out + (a_req - proj) * push_dir

    norm_a = float(np.linalg.norm(a_out))
    saturated = False
    if norm_a > a_max:
        a_out *= a_max / norm_a
        saturated = True

    max_deficit = 0.0
    for push_dir, a_req in constraints:
        deficit = a_req - float(np.dot(a_out, push_dir))
        if deficit > max_deficit:
            max_deficit = deficit

    feasible = (not saturated) and (max_deficit <= 1e-3)
    return a_out, feasible, float(max_deficit)


def _fallback_local_flock_nominal(
    p_i: np.ndarray,
    v_i: np.ndarray,
    z_init_i: float,
    nbrs_cohesion: list[tuple[np.ndarray, np.ndarray, int]],
    cfg: SimConfig,
) -> np.ndarray:
    """Delegate to `src.issf_hocbf_qp.compute_local_flock_nominal` when available."""
    flock_fn, _ = _get_src_issf()
    if flock_fn is not None:
        return flock_fn(p_i, v_i, z_init_i, nbrs_cohesion, cfg)
    a_nom = np.zeros(3, dtype=np.float64)
    if nbrs_cohesion:
        v_mean = np.mean([vn for _, vn, _ in nbrs_cohesion], axis=0)
        p_mean = np.mean([pn for pn, _, _ in nbrs_cohesion], axis=0)
        a_nom += 2.2 * (v_mean - v_i) - 0.65 * v_i
        r_des = 2.95
        f_rep = np.zeros(3, dtype=np.float64)
        f_att = np.zeros(3, dtype=np.float64)
        n_att = 0
        for pn, _, _ in nbrs_cohesion:
            d_vec = p_i - pn
            d_norm = float(np.linalg.norm(d_vec))
            if d_norm > 1e-4:
                if d_norm < r_des:
                    f_rep += 2.6 * (r_des - d_norm) * (d_vec / d_norm)
                elif d_norm > (cfg.comm_range_m - 0.55) and len(nbrs_cohesion) <= 3:
                    f_att -= 1.2 * (d_norm - (cfg.comm_range_m - 0.55)) * (d_vec / d_norm)
                    n_att += 1
        a_nom += f_rep + (f_att / max(n_att, 1))
        if len(nbrs_cohesion) <= 4:
            a_nom += 0.25 * (p_mean - p_i)
    else:
        a_nom -= 1.5 * v_i
    a_nom[2] += 2.2 * (z_init_i - p_i[2]) - 1.8 * v_i[2]
    for ax, lim in (
        (0, cfg.box_xy_half_m - 1.3),
        (1, cfg.box_xy_half_m - 1.3),
        (2, cfg.box_z_half_m - 0.55),
    ):
        if p_i[ax] > lim:
            a_nom[ax] -= 7.5 * (p_i[ax] - lim) + 2.2 * max(0.0, float(v_i[ax]))
        elif p_i[ax] < -lim:
            a_nom[ax] += 7.5 * (-lim - p_i[ax]) + 2.2 * max(0.0, float(-v_i[ax]))
    return a_nom


def _apply_issf_safety_or_clip(
    p_i: np.ndarray,
    v_i: np.ndarray,
    a_nom_i: np.ndarray,
    nbr_packets: list[tuple[np.ndarray, np.ndarray, int, bool]],
    cfg: SimConfig,
) -> tuple[np.ndarray, bool, float, int]:
    """Delegate to `src.issf_hocbf_qp.solve_issf_hocbf_qp_agent` when available."""
    _, qp_fn = _get_src_issf()
    if qp_fn is not None:
        return qp_fn(p_i, v_i, a_nom_i, nbr_packets, cfg)
    # Standalone fallback (only used if issf_hocbf_qp is unavailable)
    a_safe = _clip_accel(a_nom_i, cfg.a_max_ms2)
    prox_cnt = sum(1 for item in nbr_packets if item[3])
    return a_safe, True, 0.0, prox_cnt


def _merge_cache_and_prox(
    step: int,
    cache_i: dict[int, tuple[np.ndarray, np.ndarray, int, int]],
    prox_i: list[tuple[Any, ...]],
    cfg: SimConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray, int, bool]], list[tuple[np.ndarray, np.ndarray, int]]]:
    """Merge delayed RF cache with zero-latency r_prox detections (no duplicate pairs).

    Supports both 3-tuples `(uj_global, p_prox, v_prox)` emitted by `src/runner.py` and
    2-tuples `(p_prox, v_prox)` typed in `src/types.py`.
    """
    safety_pkts: list[tuple[np.ndarray, np.ndarray, int, bool]] = []
    cohesion_pkts: list[tuple[np.ndarray, np.ndarray, int]] = []

    prox_by_id: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    prox_anon: list[tuple[np.ndarray, np.ndarray]] = []
    for item in prox_i:
        if len(item) >= 3:
            prox_by_id[int(item[0])] = (
                np.asarray(item[1], dtype=np.float64),
                np.asarray(item[2], dtype=np.float64),
            )
        else:
            prox_anon.append((
                np.asarray(item[0], dtype=np.float64),
                np.asarray(item[1], dtype=np.float64),
            ))
    matched_ids: set[int] = set()
    matched_anon = [False] * len(prox_anon)

    for uj, (p_j_raw, v_j_raw, last_s, _hop_j) in cache_i.items():
        age = max(1, int(step) - int(last_s))
        p_j = np.asarray(p_j_raw, dtype=np.float64)
        v_j = np.asarray(v_j_raw, dtype=np.float64)
        uj_int = int(uj)

        if uj_int in prox_by_id:
            matched_ids.add(uj_int)
            pp, vp = prox_by_id[uj_int]
            # Preserve RF silence age so issf_hocbf_qp switches eta_ij -> 1.0 beyond coop_timeout_steps
            # while prox_active=True resets tau_ij=0 and delta_age=0.06 m.
            safety_pkts.append((pp, vp, age, True))
        elif age <= cfg.safety_cache_ttl_steps:
            p_pred = p_j + v_j * (age * cfg.dt_s)
            best_idx = -1
            best_d = 1.0
            for pi_idx, (pp, _vp) in enumerate(prox_anon):
                if matched_anon[pi_idx]:
                    continue
                d = float(np.linalg.norm(pp - p_pred))
                if d < best_d:
                    best_d = d
                    best_idx = pi_idx
            if best_idx >= 0:
                matched_anon[best_idx] = True
                pp, vp = prox_anon[best_idx]
                safety_pkts.append((pp, vp, age, True))
            else:
                safety_pkts.append((p_j, v_j, age, False))

        if age <= cfg.cohesion_cache_ttl_steps:
            cohesion_pkts.append((p_j, v_j, int(_hop_j)))

    # Any unmatched onboard proximity detections (match _ProposedISSfController step<=timeout guard)
    uncached_age = 0 if int(step) <= cfg.coop_timeout_steps else (cfg.coop_timeout_steps + 1)
    for uj_int, (pp, vp) in prox_by_id.items():
        if uj_int not in matched_ids:
            safety_pkts.append((pp, vp, uncached_age, True))
    for pi_idx, (pp, vp) in enumerate(prox_anon):
        if not matched_anon[pi_idx]:
            safety_pkts.append((pp, vp, uncached_age, True))
    return safety_pkts, cohesion_pkts


def _normalize_safety_packets(
    nbr_list: list[tuple[Any, ...]] | None,
) -> list[tuple[np.ndarray, np.ndarray, int, bool]]:
    if not nbr_list:
        return []
    out: list[tuple[np.ndarray, np.ndarray, int, bool]] = []
    for item in nbr_list:
        p_j = np.asarray(item[0], dtype=np.float64)
        v_j = np.asarray(item[1], dtype=np.float64)
        age = int(item[2]) if len(item) >= 3 else 0
        prox = bool(item[3]) if len(item) >= 4 else False
        out.append((p_j, v_j, age, prox))
    return out


# ---------------------------------------------------------------------------
# Protocol-Compliant Controller & Beamformer Classes
# ---------------------------------------------------------------------------

class CentralizedOracleMVDRController:
    """Centralized CM/DM + Certified ISSf-HOCBF-QP using true zero-age neighbor states."""

    name = "CentralizedOracleMVDR"

    def compute_action(
        self,
        pos_alive: np.ndarray,
        vel_alive: np.ndarray,
        pos_init_alive: np.ndarray,
        cfg: SimConfig,
        nbr_safety_all: list[list[tuple[np.ndarray, np.ndarray, int, bool]]] | None = None,
        **_kwargs: Any,
    ) -> ControllerOutput:
        t0 = time.perf_counter()
        pos_alive = np.asarray(pos_alive, dtype=np.float64)
        vel_alive = np.asarray(vel_alive, dtype=np.float64)
        pos_init_alive = np.asarray(pos_init_alive, dtype=np.float64)
        n_a = pos_alive.shape[0]
        a_nom_all = centralized_cmdm_nominal(pos_alive, vel_alive, pos_init_alive, cfg)

        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_slack = 0.0
        prox_total = 0

        for i in range(n_a):
            if nbr_safety_all is not None:
                pkts = _normalize_safety_packets(nbr_safety_all[i])
            else:
                # True zero-age centralized state (not onboard r_prox fallback)
                pkts = [
                    (pos_alive[j], vel_alive[j], 0, False)
                    for j in range(n_a)
                    if j != i
                ]
            a_i, feas_i, slk_i, prox_i = _apply_issf_safety_or_clip(
                pos_alive[i], vel_alive[i], a_nom_all[i], pkts, cfg
            )
            a_cmd[i] = a_i
            qp_feasible[i] = feas_i
            if slk_i > max_slack:
                max_slack = slk_i
            prox_total += prox_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_slack),
            prox_active_count=int(prox_total),
            ctrl_time_ms=elapsed_ms,
        )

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
        del step, hops, local_cache, prox_neighbors
        pos_a = state.pos[idx_alive]
        vel_a = state.vel[idx_alive]
        pos_init_a = pos_init[idx_alive]
        # True zero-age neighbor states (oracle flight upper bound)
        return self.compute_action(
            pos_alive=pos_a,
            vel_alive=vel_a,
            pos_init_alive=pos_init_a,
            cfg=cfg,
            nbr_safety_all=None,
        )

    __call__ = compute_action


class CentralizedOracleMVDRBeamformer:
    """Exact centralized N x N full-covariance MVDR + Projected-3D CMT + LCA taper."""

    name = "CentralizedOracleMVDR"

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
        del adj_lossy, rng_comms
        return solve_mvdr_centralized_oracle(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            parent=parent,
            target_uv=target_uv,
            jammers_est=jammers_est,
            cfg=cfg,
        )

    def compute_weights(
        self,
        p_ant: np.ndarray,
        z_axes: np.ndarray | None,
        hops: np.ndarray,
        parent: np.ndarray | None = None,
        adj_lossy: np.ndarray | None = None,
        target_uv: tuple[float, float] = (0.0, 0.0),
        jammers_est: list[tuple[float, float]] | None = None,
        cfg: SimConfig | None = None,
        **_kwargs: Any,
    ) -> BeamformerOutput:
        cfg_eff = cfg if cfg is not None else SimConfig()
        return solve_mvdr_centralized_oracle(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            parent=parent,
            target_uv=target_uv,
            jammers_est=jammers_est or [],
            cfg=cfg_eff,
        )

    __call__ = compute_weights


class Paper2NonISSfHOCBFController:
    """Paper #2 D4 reactive flock + 4-pass alternating non-ISSf HOCBF (no w_max/age/r_prox)."""

    name = "Paper2NonISSfHOCBF"

    def __init__(self, use_paper2_linear_age: bool = False) -> None:
        self.use_paper2_linear_age = bool(use_paper2_linear_age)

    def compute_action(
        self,
        pos_alive: np.ndarray,
        vel_alive: np.ndarray,
        pos_init_alive: np.ndarray,
        cfg: SimConfig,
        idx_alive: np.ndarray | None = None,
        hops_alive: np.ndarray | None = None,
        nbr_safety_all: list[list[tuple[Any, ...]]] | None = None,
        nbr_cohesion_all: list[list[tuple[Any, ...]]] | None = None,
        **_kwargs: Any,
    ) -> ControllerOutput:
        t0 = time.perf_counter()
        pos_alive = np.asarray(pos_alive, dtype=np.float64)
        vel_alive = np.asarray(vel_alive, dtype=np.float64)
        pos_init_alive = np.asarray(pos_init_alive, dtype=np.float64)
        n_a = pos_alive.shape[0]
        if idx_alive is None:
            idx_alive = np.arange(n_a, dtype=np.int32)
        if hops_alive is None:
            hops_alive = np.zeros(n_a, dtype=np.int32)

        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_deficit = 0.0

        for i in range(n_a):
            u_id = int(idx_alive[i])
            h_i = int(hops_alive[i])
            if nbr_safety_all is not None:
                # Paper #2 ignores r_prox zero-latency fallback flags completely!
                nbr_safe = [(np.asarray(it[0]), np.asarray(it[1]), int(it[2])) for it in nbr_safety_all[i]]
            else:
                nbr_safe = []
            if nbr_cohesion_all is not None:
                nbr_coh = [
                    (
                        np.asarray(it[0], dtype=np.float64),
                        np.asarray(it[1], dtype=np.float64),
                        int(it[2]) if len(it) >= 3 else 1,
                        int(it[3]) if len(it) >= 4 else 0,
                    )
                    for it in nbr_cohesion_all[i]
                ]
            else:
                nbr_coh = [
                    (p_j, v_j, age, 0)
                    for (p_j, v_j, age) in nbr_safe
                    if age <= cfg.cohesion_cache_ttl_steps
                ]

            a_nom = paper2_d4_nominal(
                p_i=pos_alive[i],
                v_i=vel_alive[i],
                z_init_i=float(pos_init_alive[i, 2]),
                u_id=u_id,
                hop_i=h_i,
                nbrs_cohesion=nbr_coh,
                cfg=cfg,
            )
            a_safe, feas_i, def_i = paper2_non_issf_filter(
                p_i=pos_alive[i],
                v_i=vel_alive[i],
                a_nom_i=a_nom,
                nbr_safety=nbr_safe,
                cfg=cfg,
                use_paper2_linear_age=self.use_paper2_linear_age,
            )
            a_cmd[i] = a_safe
            qp_feasible[i] = feas_i
            if def_i > max_deficit:
                max_deficit = def_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_deficit),
            prox_active_count=0,  # Paper #2 has NO r_prox fallback
            ctrl_time_ms=elapsed_ms,
        )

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
        del prox_neighbors  # Paper #2 strictly has NO onboard r_prox fallback
        pos_a = state.pos[idx_alive]
        vel_a = state.vel[idx_alive]
        pos_init_a = pos_init[idx_alive]
        nbr_safety_all: list[list[tuple[Any, ...]]] = []
        nbr_coh_all: list[list[tuple[Any, ...]]] = []
        for ui in idx_alive:
            cache_i = local_cache[int(ui)]
            s_list: list[tuple[Any, ...]] = []
            c_list: list[tuple[Any, ...]] = []
            for p_j, v_j, last_s, hop_j in cache_i.values():
                age = max(1, int(step) - int(last_s))
                if age <= cfg.safety_cache_ttl_steps:
                    s_list.append((p_j, v_j, age))
                if age <= cfg.cohesion_cache_ttl_steps:
                    c_list.append((p_j, v_j, age, int(hop_j)))
            nbr_safety_all.append(s_list)
            nbr_coh_all.append(c_list)
        return self.compute_action(
            pos_alive=pos_a,
            vel_alive=vel_a,
            pos_init_alive=pos_init_a,
            cfg=cfg,
            idx_alive=idx_alive,
            hops_alive=hops,
            nbr_safety_all=nbr_safety_all,
            nbr_cohesion_all=nbr_coh_all,
        )

    __call__ = compute_action


class RuzeExactCMTBeamformer:
    """Centralized marginal Ruze-Exact MVDR+CMT beamformer (paired with Paper2NonISSfHOCBF)."""

    name = "Paper2NonISSfHOCBF"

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
        del parent, adj_lossy, rng_comms
        return solve_mvdr_ruze_exact(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            target_uv=target_uv,
            jammers_est=jammers_est,
            cfg=cfg,
        )

    def compute_weights(
        self,
        p_ant: np.ndarray,
        z_axes: np.ndarray | None,
        hops: np.ndarray,
        parent: np.ndarray | None = None,
        adj_lossy: np.ndarray | None = None,
        target_uv: tuple[float, float] = (0.0, 0.0),
        jammers_est: list[tuple[float, float]] | None = None,
        cfg: SimConfig | None = None,
        **_kwargs: Any,
    ) -> BeamformerOutput:
        cfg_eff = cfg if cfg is not None else SimConfig()
        return solve_mvdr_ruze_exact(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            target_uv=target_uv,
            jammers_est=jammers_est or [],
            cfg=cfg_eff,
        )

    __call__ = compute_weights


class StaticMatchedFilterController:
    """PD position hold to initial 3D template (no active reconfiguration)."""

    name = "StaticMatchedFilter"

    def __init__(self, use_safety_filter: bool = True) -> None:
        self.use_safety_filter = bool(use_safety_filter)

    def compute_action(
        self,
        pos_alive: np.ndarray,
        vel_alive: np.ndarray,
        pos_init_alive: np.ndarray,
        cfg: SimConfig,
        nbr_safety_all: list[list[tuple[np.ndarray, np.ndarray, int, bool]]] | None = None,
        **_kwargs: Any,
    ) -> ControllerOutput:
        t0 = time.perf_counter()
        pos_alive = np.asarray(pos_alive, dtype=np.float64)
        vel_alive = np.asarray(vel_alive, dtype=np.float64)
        pos_init_alive = np.asarray(pos_init_alive, dtype=np.float64)
        n_a = pos_alive.shape[0]

        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_slack = 0.0
        prox_total = 0

        for i in range(n_a):
            a_nom = 2.2 * (pos_init_alive[i] - pos_alive[i]) - 2.4 * vel_alive[i]
            if self.use_safety_filter and nbr_safety_all is not None:
                pkts = _normalize_safety_packets(nbr_safety_all[i])
                a_i, feas_i, slk_i, prox_i = _apply_issf_safety_or_clip(
                    pos_alive[i], vel_alive[i], a_nom, pkts, cfg
                )
            else:
                a_i = _clip_accel(a_nom, cfg.a_max_ms2)
                feas_i, slk_i, prox_i = True, 0.0, 0
            a_cmd[i] = a_i
            qp_feasible[i] = feas_i
            if slk_i > max_slack:
                max_slack = slk_i
            prox_total += prox_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_slack),
            prox_active_count=int(prox_total),
            ctrl_time_ms=elapsed_ms,
        )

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
        del hops
        pos_a = state.pos[idx_alive]
        vel_a = state.vel[idx_alive]
        pos_init_a = pos_init[idx_alive]
        nbr_safety_all = [
            _merge_cache_and_prox(step, local_cache[int(ui)], prox_neighbors[li], cfg)[0]
            for li, ui in enumerate(idx_alive)
        ]
        return self.compute_action(
            pos_alive=pos_a,
            vel_alive=vel_a,
            pos_init_alive=pos_init_a,
            cfg=cfg,
            nbr_safety_all=nbr_safety_all,
        )

    __call__ = compute_action


class StaticMatchedFilterBeamformer:
    """Matched-filter beamformer `w = a_s / ||a_s||^2` (zero interference nulling, 0 bytes)."""

    name = "StaticMatchedFilter"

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
        del hops, parent, adj_lossy, jammers_est, rng_comms
        return solve_matched_filter(
            p_ant=p_ant,
            z_axes=z_axes,
            target_uv=target_uv,
            cfg=cfg,
        )

    def compute_weights(
        self,
        p_ant: np.ndarray,
        z_axes: np.ndarray | None,
        hops: np.ndarray | None = None,
        parent: np.ndarray | None = None,
        adj_lossy: np.ndarray | None = None,
        target_uv: tuple[float, float] = (0.0, 0.0),
        jammers_est: list[tuple[float, float]] | None = None,
        cfg: SimConfig | None = None,
        **_kwargs: Any,
    ) -> BeamformerOutput:
        cfg_eff = cfg if cfg is not None else SimConfig()
        return solve_matched_filter(
            p_ant=p_ant,
            z_axes=z_axes,
            target_uv=target_uv,
            cfg=cfg_eff,
        )

    __call__ = compute_weights


class LocalDiagonalController:
    """Local Flock + Certified ISSf-HOCBF-QP + `r_prox` (identical flight stack to proposed)."""

    name = "LocalDiagonalBeamformer"

    def compute_action(
        self,
        pos_alive: np.ndarray,
        vel_alive: np.ndarray,
        pos_init_alive: np.ndarray,
        cfg: SimConfig,
        nbr_safety_all: list[list[tuple[np.ndarray, np.ndarray, int, bool]]] | None = None,
        nbr_cohesion_all: list[list[tuple[Any, ...]]] | None = None,
        **_kwargs: Any,
    ) -> ControllerOutput:
        t0 = time.perf_counter()
        pos_alive = np.asarray(pos_alive, dtype=np.float64)
        vel_alive = np.asarray(vel_alive, dtype=np.float64)
        pos_init_alive = np.asarray(pos_init_alive, dtype=np.float64)
        n_a = pos_alive.shape[0]

        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_slack = 0.0
        prox_total = 0

        for i in range(n_a):
            pkts = _normalize_safety_packets(nbr_safety_all[i] if nbr_safety_all is not None else None)
            if nbr_cohesion_all is not None:
                coh = [
                    (
                        np.asarray(it[0], dtype=np.float64),
                        np.asarray(it[1], dtype=np.float64),
                        int(it[3]) if len(it) >= 4 else int(it[2]),
                    )
                    for it in nbr_cohesion_all[i]
                ]
            else:
                coh = [(p_j, v_j, 0) for (p_j, v_j, age, _prox) in pkts if age <= cfg.cohesion_cache_ttl_steps]
            a_nom = _fallback_local_flock_nominal(
                pos_alive[i], vel_alive[i], float(pos_init_alive[i, 2]), coh, cfg
            )
            a_i, feas_i, slk_i, prox_i = _apply_issf_safety_or_clip(
                pos_alive[i], vel_alive[i], a_nom, pkts, cfg
            )
            a_cmd[i] = a_i
            qp_feasible[i] = feas_i
            if slk_i > max_slack:
                max_slack = slk_i
            prox_total += prox_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_slack),
            prox_active_count=int(prox_total),
            ctrl_time_ms=elapsed_ms,
        )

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
        del hops
        pos_a = state.pos[idx_alive]
        vel_a = state.vel[idx_alive]
        pos_init_a = pos_init[idx_alive]
        nbr_safety_all: list[list[tuple[np.ndarray, np.ndarray, int, bool]]] = []
        nbr_coh_all: list[list[tuple[Any, ...]]] = []
        for li, ui in enumerate(idx_alive):
            s_pkts, c_pkts = _merge_cache_and_prox(step, local_cache[int(ui)], prox_neighbors[li], cfg)
            nbr_safety_all.append(s_pkts)
            nbr_coh_all.append(c_pkts)
        return self.compute_action(
            pos_alive=pos_a,
            vel_alive=vel_a,
            pos_init_alive=pos_init_a,
            cfg=cfg,
            nbr_safety_all=nbr_safety_all,
            nbr_cohesion_all=nbr_coh_all,
        )

    __call__ = compute_action


class LocalDiagonalBeamformer:
    """Naive distributed RF baseline: 1-hop sub-array MVDR+CMT or diagonal-only (no ADMM)."""

    name = "LocalDiagonalBeamformer"

    def __init__(
        self,
        mode: Literal["local_1hop_subarray", "diagonal_only"] = "local_1hop_subarray",
    ) -> None:
        self.mode: Literal["local_1hop_subarray", "diagonal_only"] = mode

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
        del parent, rng_comms
        return solve_local_diagonal_bf(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            adj_lossy=adj_lossy,
            target_uv=target_uv,
            jammers_est=jammers_est,
            cfg=cfg,
            mode=self.mode,
        )

    def compute_weights(
        self,
        p_ant: np.ndarray,
        z_axes: np.ndarray | None,
        hops: np.ndarray,
        parent: np.ndarray | None = None,
        adj_lossy: np.ndarray | None = None,
        target_uv: tuple[float, float] = (0.0, 0.0),
        jammers_est: list[tuple[float, float]] | None = None,
        cfg: SimConfig | None = None,
        **_kwargs: Any,
    ) -> BeamformerOutput:
        cfg_eff = cfg if cfg is not None else SimConfig()
        return solve_local_diagonal_bf(
            p_ant=p_ant,
            z_axes=z_axes,
            hops=hops,
            adj_lossy=adj_lossy,
            target_uv=target_uv,
            jammers_est=jammers_est or [],
            cfg=cfg_eff,
            mode=self.mode,
        )

    __call__ = compute_weights


class NonISSfPlusProxController:
    """Ablation arm: Paper #2 4-pass non-ISSf barrier + zero-latency r_prox=4.0 m fallback.

    Isolates the onboard proximity sensor without delta_issf(w_max) or quadratic delta_age.
    Supports nominal="paper2_d4" (default, matches Paper2NonISSfHOCBF) or "local_flock"
    (matched-nominal diagnostic control).
    """

    def __init__(self, nominal: Literal["paper2_d4", "local_flock"] = "paper2_d4", use_prox: bool = True) -> None:
        self.nominal: Literal["paper2_d4", "local_flock"] = nominal
        self.use_prox = bool(use_prox)
        if nominal == "paper2_d4":
            self.name = "NonISSf_PlusProx" if use_prox else "NonISSf_NoProx"
        else:
            self.name = "LocalFlock_NonISSf_PlusProx" if use_prox else "LocalFlock_NonISSf_NoProx"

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
        t0 = time.perf_counter()
        pos_a = state.pos[idx_alive]
        vel_a = state.vel[idx_alive]
        pos_init_a = pos_init[idx_alive]
        n_a = pos_a.shape[0]
        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_deficit = 0.0
        prox_total = 0

        for li, ui in enumerate(idx_alive):
            ui_i = int(ui)
            cache_i = local_cache[ui_i]
            if self.use_prox:
                safety_pkts, coh_pkts = _merge_cache_and_prox(step, cache_i, prox_neighbors[li], cfg)
                nbr_safe = [(p_j, v_j, 0 if is_prox else age) for (p_j, v_j, age, is_prox) in safety_pkts]
                prox_total += sum(1 for (_, _, _, is_prox) in safety_pkts if is_prox)
                nbr_coh_p2 = [
                    (p_j, v_j, max(1, int(step) - int(last_s)), int(hop_j))
                    for (p_j, v_j, last_s, hop_j) in cache_i.values()
                    if (int(step) - int(last_s)) <= cfg.cohesion_cache_ttl_steps
                ]
            else:
                nbr_safe = []
                nbr_coh_p2 = []
                coh_pkts = []
                for p_j, v_j, last_s, hop_j in cache_i.values():
                    age = max(1, int(step) - int(last_s))
                    if age <= cfg.safety_cache_ttl_steps:
                        nbr_safe.append((p_j, v_j, age))
                    if age <= cfg.cohesion_cache_ttl_steps:
                        nbr_coh_p2.append((p_j, v_j, age, int(hop_j)))
                        coh_pkts.append((p_j, v_j, int(hop_j)))

            if self.nominal == "paper2_d4":
                a_nom = paper2_d4_nominal(
                    p_i=pos_a[li],
                    v_i=vel_a[li],
                    z_init_i=float(pos_init_a[li, 2]),
                    u_id=ui_i,
                    hop_i=int(hops[li]),
                    nbrs_cohesion=nbr_coh_p2,
                    cfg=cfg,
                )
            else:
                a_nom = _fallback_local_flock_nominal(
                    pos_a[li], vel_a[li], float(pos_init_a[li, 2]), coh_pkts, cfg
                )

            a_safe, feas_i, def_i = paper2_non_issf_filter(
                p_i=pos_a[li],
                v_i=vel_a[li],
                a_nom_i=a_nom,
                nbr_safety=nbr_safe,
                cfg=cfg,
                use_paper2_linear_age=False,
            )
            a_cmd[li] = a_safe
            qp_feasible[li] = feas_i
            if def_i > max_deficit:
                max_deficit = def_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_deficit),
            prox_active_count=int(prox_total),
            ctrl_time_ms=elapsed_ms,
        )


class ISSfNoProxController:
    """Ablation arm: Local Flock + ISSf-inspired HOCBF-QP WITHOUT r_prox proximity fallback.

    Isolates the pure ISSf-HOCBF-QP + packet-age uncertainty tube + timeout split.
    """

    name = "ISSf_NoProx"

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
        del hops, prox_neighbors  # strictly disable onboard r_prox fallback
        t0 = time.perf_counter()
        n_a = idx_alive.size
        a_cmd = np.zeros((n_a, 3), dtype=np.float64)
        qp_feasible = np.ones(n_a, dtype=bool)
        max_slack = 0.0

        for li, ui in enumerate(idx_alive):
            ui_i = int(ui)
            cache_i = local_cache[ui_i]
            coh = [
                (pn, vn, int(hn))
                for (pn, vn, last_s, hn) in cache_i.values()
                if (int(step) - int(last_s)) <= cfg.cohesion_cache_ttl_steps
            ]
            a_nom = _fallback_local_flock_nominal(
                state.pos[ui_i], state.vel[ui_i], float(pos_init[ui_i, 2]), coh, cfg
            )
            nbr_packets = [
                (pj_rf, vj_rf, max(1, int(step) - int(last_s)), False)
                for (pj_rf, vj_rf, last_s, _) in cache_i.values()
            ]
            a_i, feas_i, slk_i, _prox_i = _apply_issf_safety_or_clip(
                state.pos[ui_i], state.vel[ui_i], a_nom, nbr_packets, cfg
            )
            a_cmd[li] = a_i
            qp_feasible[li] = feas_i
            if slk_i > max_slack:
                max_slack = slk_i

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControllerOutput(
            a_cmd=a_cmd,
            qp_feasible=qp_feasible,
            qp_infeasible_count=int(np.sum(~qp_feasible)),
            max_slack=float(max_slack),
            prox_active_count=0,
            ctrl_time_ms=elapsed_ms,
        )


def get_baseline(
    method_key: str,
    cfg: SimConfig | None = None,
) -> tuple[Any, Any]:
    """Unified factory returning `(controller, beamformer)` for any of the baselines or ablation arms."""
    _ = cfg  # reserved for config-specific overrides
    if method_key == "CentralizedOracleMVDR":
        return CentralizedOracleMVDRController(), CentralizedOracleMVDRBeamformer()
    if method_key == "Paper2NonISSfHOCBF":
        return Paper2NonISSfHOCBFController(use_paper2_linear_age=False), RuzeExactCMTBeamformer()
    if method_key == "StaticMatchedFilter":
        return StaticMatchedFilterController(use_safety_filter=True), StaticMatchedFilterBeamformer()
    if method_key == "LocalDiagonalBeamformer":
        return LocalDiagonalController(), LocalDiagonalBeamformer(mode="local_1hop_subarray")
    if method_key == "NonISSf_NoProx":
        return Paper2NonISSfHOCBFController(use_paper2_linear_age=False), RuzeExactCMTBeamformer()
    if method_key == "NonISSf_PlusProx":
        return NonISSfPlusProxController(nominal="paper2_d4", use_prox=True), RuzeExactCMTBeamformer()
    if method_key == "ISSf_NoProx":
        return ISSfNoProxController(), RuzeExactCMTBeamformer()
    if method_key == "ISSf_PlusProx":
        return LocalDiagonalController(), RuzeExactCMTBeamformer()
    if method_key == "LocalFlock_NonISSf_NoProx":
        return NonISSfPlusProxController(nominal="local_flock", use_prox=False), RuzeExactCMTBeamformer()
    if method_key == "LocalFlock_NonISSf_PlusProx":
        return NonISSfPlusProxController(nominal="local_flock", use_prox=True), RuzeExactCMTBeamformer()
    raise ValueError(
        f"Unknown baseline method_key={method_key!r}. Expected one of {BASELINE_KEYS}."
    )


# Alias expected by src/runner.py
make_baseline = get_baseline
