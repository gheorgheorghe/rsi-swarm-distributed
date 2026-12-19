"""Gilbert-Elliott 2-state Markov bursty links, exact Cholesky exponential spatial
wind field, centroid-rooted lossy sync tree, and LCA-correlated clock phase errors.
"""

from __future__ import annotations

import math
import numpy as np

from .types import SimConfig


def update_gilbert_elliott(
    ge_bad: np.ndarray,
    p_drop: float,
    p_gb: float,
    directed: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Advance Gilbert-Elliott 2-state Markov link mask (True = bad/dropped).

    Exact stationary drop rate pi_B = p_drop when p_drop > 0.
    Supports both symmetric undirected links and independent directed links.
    """
    ge_bad = np.asarray(ge_bad, dtype=bool)
    n = ge_bad.shape[0]
    if p_drop <= 0.0:
        return np.zeros((n, n), dtype=bool)

    p_drop_c = min(float(p_drop), 0.9999)
    p_bg = min(1.0, float(p_gb) * (1.0 - p_drop_c) / p_drop_c)
    u = rng.random((n, n))
    nxt = np.where(ge_bad, u > p_bg, u < p_gb)
    if not directed:
        nxt = np.triu(nxt, 1)
        nxt = nxt | nxt.T
    else:
        np.fill_diagonal(nxt, False)
    return nxt


def step_spatial_wind_cholesky(
    wind_state: np.ndarray,
    pos_alive: np.ndarray,
    cfg: SimConfig,
    step: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact exponential Cholesky spatial wind OU step with 0.35x vertical ratio.

    K_ij = exp(-||p_i - p_j|| / L_c) + 1e-8 * delta_ij.
    If cfg.gust_spike_mult > 0 and 45 <= step <= 55 (Regime 4), injects an adversarial
    opposing shear gust spike exceeding w_max to verify the predicted ISSf breakdown.
    """
    na = pos_alive.shape[0]
    if na == 0:
        return np.zeros((0, 3), dtype=np.float64)

    dists = np.linalg.norm(pos_alive[:, None, :] - pos_alive[None, :, :], axis=-1)
    K = np.exp(-dists / cfg.wind_corr_len_m) + 1e-8 * np.eye(na, dtype=np.float64)
    L_K = np.linalg.cholesky(K)
    z = rng.normal(0.0, 1.0, size=(na, 3))
    ax_scale = np.array([1.0, 1.0, 0.35], dtype=np.float64)
    phi_w = cfg.wind_phi
    innov = math.sqrt(max(1.0 - phi_w * phi_w, 0.0)) * cfg.wind_amp_ms2 * (L_K @ z) * ax_scale
    w_new = phi_w * wind_state + innov

    if cfg.gust_spike_mult > 0.0 and 45 <= step <= 55:
        # Smooth bell envelope peaking at step 50; opposing shear maximizes differential ||w_i - w_j||
        phase = math.pi * (step - 45) / 10.0
        env = 0.65 + 0.35 * math.sin(phase)
        gust_amp = cfg.gust_spike_mult * cfg.w_max_ms2 * env
        x_med = float(np.median(pos_alive[:, 0]))
        sign = np.where(pos_alive[:, 0] >= x_med, -1.0, 1.0)
        # Shear pushes +x and -x halves toward each other (hard stress for ISSf-HOCBF)
        w_new[:, 0] += sign * gust_amp
        w_new[:, 1] += 0.25 * sign * gust_amp
        w_new[:, 2] += 0.15 * np.where(pos_alive[:, 2] >= 0.0, -1.0, 1.0) * gust_amp

    return w_new


def build_lossy_graph_and_sync_tree(
    pos_alive: np.ndarray,
    ge_bad_alive: np.ndarray,
    cfg: SimConfig,
    step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Build drop-masked comm graph, centroid-rooted BFS sync tree, and lambda_2(L).

    Returns (adj_lossy (Na, Na) bool, hops (Na,), parent (Na,), root_idx, lambda2_L).
    """
    na = pos_alive.shape[0]
    if na == 0:
        return (
            np.zeros((0, 0), dtype=bool),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            -1,
            0.0,
        )

    dists = np.linalg.norm(pos_alive[:, None, :] - pos_alive[None, :, :], axis=-1)
    adj_lossy = (dists <= cfg.comm_range_m) & (~ge_bad_alive)
    np.fill_diagonal(adj_lossy, False)

    # Regime 4 adversarial hard graph partition (lambda_2(L) == 0 during steps [p, p+30))
    if cfg.force_partition_step is not None and cfg.force_partition_step <= step < cfg.force_partition_step + 30:
        x_med = float(np.median(pos_alive[:, 0]))
        side = pos_alive[:, 0] >= x_med
        # Avoid degenerate all-same side if ties occur
        if np.all(side) or not np.any(side):
            side = np.arange(na) >= (na // 2)
        same_side = side[:, None] == side[None, :]
        adj_lossy = adj_lossy & same_side
        np.fill_diagonal(adj_lossy, False)

    # BFS sync tree rooted at alive UAV closest to swarm centroid
    centroid = np.mean(pos_alive, axis=0)
    root_idx = int(np.argmin(np.linalg.norm(pos_alive - centroid[None, :], axis=1)))
    hops = np.full(na, -1, dtype=np.int32)
    parent = np.full(na, -1, dtype=np.int32)
    hops[root_idx] = 0
    queue = [root_idx]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        nbrs = np.where(adj_lossy[u])[0]
        for v in nbrs:
            if hops[v] < 0:
                hops[v] = hops[u] + 1
                parent[v] = u
                queue.append(int(v))

    # Algebraic connectivity lambda_2(L) of symmetrized Laplacian
    if na <= 1:
        lambda2 = 0.0
    else:
        a_sym = (adj_lossy | adj_lossy.T).astype(np.float64)
        deg = np.sum(a_sym, axis=1)
        L = np.diag(deg) - a_sym
        eigs = np.linalg.eigvalsh(L)
        lambda2 = float(max(0.0, eigs[1])) if eigs.size >= 2 else 0.0

    return adj_lossy, hops, parent, root_idx, lambda2


def sample_lca_clock_phases(
    hops: np.ndarray,
    parent: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample exact LCA-correlated sync-tree clock phases.

    Model (base noise applied ONCE per node):
        Var(phi_i) = sigma_base^2 + h_i * sigma_hop^2
        Cov(phi_i, phi_j) = shared_edges(i, j) * sigma_hop^2  (i != j)
    Disconnected nodes (hops[i] < 0) receive uniform [-pi, pi).
    """
    na = hops.shape[0]
    phi = np.zeros(na, dtype=np.float64)
    cum_edge = np.zeros(na, dtype=np.float64)
    edge_noise = rng.normal(0.0, cfg.sigma_hop_rad, size=na)
    base_noise = rng.normal(0.0, cfg.sigma_base_rad, size=na)

    for i in np.argsort(hops):
        hi = int(hops[i])
        if hi < 0:
            phi[i] = float(rng.uniform(-math.pi, math.pi))
        elif hi == 0:
            cum_edge[i] = 0.0
            phi[i] = base_noise[i]
        else:
            p = int(parent[i])
            cum_edge[i] = cum_edge[p] + edge_noise[i]
            phi[i] = cum_edge[i] + base_noise[i]
    return phi


def make_isotropic_3d_template(
    n: int,
    radius_xy: float = 4.5,
    z_half: float = 1.85,
    d_xy: float = 1.50,
    d_z: float = 2.60,
    seed: int = 0,
) -> np.ndarray:
    """Seed-randomized golden-angle 3D template with safe ellipsoidal initial separation."""
    rng = np.random.default_rng(seed)
    phi_off = float(rng.uniform(0.0, 2.0 * math.pi))
    pts = np.zeros((n, 3), dtype=np.float64)
    pts[0] = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), 0.0])
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(1, n):
        r = radius_xy * math.sqrt(i / float(max(n, 1)))
        th = phi_off + i * golden
        z = z_half * (2.0 * ((i % 5) / 4.0) - 1.0)
        pts[i] = [r * math.cos(th), r * math.sin(th), z]

    scale_vec = np.array([1.0, 1.0, d_xy / d_z], dtype=np.float64)
    # Guarantee comfortably safe initial ellipsoidal clearance (>= d_xy + 0.45 m)
    target_el = d_xy + 0.45
    for _ in range(140):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                dv = pts[i] - pts[j]
                d_el = float(np.linalg.norm(dv * scale_vec))
                if d_el < target_el:
                    dv_s = dv * scale_vec
                    n_s = dv_s / max(d_el, 1e-6)
                    # Push in physical coords aligned with ellipsoidal gradient
                    grad_dir = n_s * scale_vec
                    grad_dir /= max(float(np.linalg.norm(grad_dir)), 1e-6)
                    push = 0.55 * (target_el + 0.04 - d_el) * grad_dir
                    pts[i] += push
                    pts[j] -= push
                    moved = True
        lim_xy = radius_xy + 1.5
        pts[:, 0] = np.clip(pts[:, 0], -lim_xy, lim_xy)
        pts[:, 1] = np.clip(pts[:, 1], -lim_xy, lim_xy)
        pts[:, 2] = np.clip(pts[:, 2], -z_half, z_half)
        if not moved:
            break
    return pts
