"""Zero-(N x N) distributed MVDR + Projected-3D CMT beamformers using row-local
Woodbury factorization and one-hop consensus:
  - push_sum_gossip : Column-stochastic Push-Sum sufficient-statistic gossip (directed loss exact)
  - cheb_gossip     : Chebyshev-accelerated Metropolis-Hastings sufficient-statistic gossip
  - dual_admm       : One-hop vector Dual Consensus ADMM (O(R_tot) payload per edge)
  - hybrid          : push_sum_gossip under directed loss, cheb_gossip under undirected links
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
import numpy as np

from .quadrotor_6dof import exact_steering_vec_6dof
from .types import BeamformerOutput, SimConfig


@lru_cache(maxsize=8)
def _taylor_multi_indices(degree: int) -> list[tuple[int, int, float]]:
    """Precompute (p, q, 1/sqrt(p! q!)) for p + q <= degree."""
    terms: list[tuple[int, int, float]] = []
    for total in range(degree + 1):
        for p in range(total + 1):
            q = total - p
            coeff = 1.0 / math.sqrt(math.factorial(p) * math.factorial(q))
            terms.append((p, q, coeff))
    return terms


@lru_cache(maxsize=8)
def _nystrom_disk_landmarks(alpha: float, n_grid: int = 6, max_pts: int = 24, radius_m: float = 7.5):
    """Build deterministic fixed-grid disk Nystrom landmarks and inverse-sqrt kernel factor."""
    coords = np.linspace(-radius_m, radius_m, n_grid, dtype=np.float64)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    pts = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    r2 = np.sum(pts * pts, axis=1)
    order = np.argsort(r2)
    pts = pts[order[:max_pts]]  # (P, 2)

    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    K_mm = np.exp(-alpha * d2) + 1e-9 * np.eye(pts.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(K_mm)
    eigvals = np.maximum(eigvals, 1e-12)
    K_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return pts, K_inv_sqrt


@lru_cache(maxsize=8)
def _nystrom_square4_landmarks(alpha: float, radius_m: float = 2.5):
    """Build deterministic 4-point symmetric square Nystrom landmarks (radius_m from sync root)."""
    s = radius_m / math.sqrt(2.0)
    pts = np.array([[s, s], [s, -s], [-s, s], [-s, -s]], dtype=np.float64)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    K_mm = np.exp(-alpha * d2) + 1e-9 * np.eye(4, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(K_mm)
    eigvals = np.maximum(eigvals, 1e-12)
    K_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    return pts, K_inv_sqrt


def _sparse_k_symmetric_overlay(adj_sym: np.ndarray, p_ant: np.ndarray, k: int = 4) -> np.ndarray:
    """Build a strictly 1-hop undirected subgraph with max degree <= k (nearest active neighbors)."""
    na = adj_sym.shape[0]
    if k <= 0 or na <= 1:
        return adj_sym.copy()
    edges: list[tuple[float, int, int]] = []
    for i in range(na):
        pi = p_ant[i]
        for j in range(i + 1, na):
            if adj_sym[i, j]:
                d = float(np.linalg.norm(pi - p_ant[j]))
                edges.append((d, i, j))
    edges.sort()
    deg = np.zeros(na, dtype=np.int32)
    out = np.zeros((na, na), dtype=bool)
    for _, i, j in edges:
        if deg[i] < k and deg[j] < k:
            out[i, j] = True
            out[j, i] = True
            deg[i] += 1
            deg[j] += 1
    return out


def _sparse_k_directed_overlay(adj_dir: np.ndarray, p_ant: np.ndarray, k: int = 4) -> np.ndarray:
    """Build a strictly 1-hop directed overlay keeping at most k nearest active out-neighbors per node."""
    na = adj_dir.shape[0]
    if k <= 0 or na <= 1:
        return adj_dir.copy()
    out = np.zeros((na, na), dtype=bool)
    for i in range(na):
        nbrs = np.where(adj_dir[i])[0]
        if nbrs.size == 0:
            continue
        if nbrs.size <= k:
            out[i, nbrs] = True
        else:
            dists = np.linalg.norm(p_ant[nbrs] - p_ant[i][None, :], axis=1)
            pick = nbrs[np.argsort(dists)[:k]]
            out[i, pick] = True
    return out


def build_local_cmt_factors(
    p_ant: np.ndarray,
    hops: np.ndarray,
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
    p_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly row-local low-rank Projected-3D CMT + Ruze factors (zero N x N assembly).

    Each row i uses ONLY (p_ant[i], hops[i], jammers_est, cfg) plus a single bit-identical
    shift origin p_ref (default: sync-tree root hops==0 broadcast along the tree) so the
    Taylor/Nystrom kernel stays centered on the swarm under arbitrary wind drift.
    Pairwise kernel differences (b_i - b_j) are strictly invariant to p_ref.
    Steering phases a_{j,m} are ALWAYS evaluated at unshifted world p_ant.

    Returns (U (Na, R_tot) complex128, d_diag (Na,) float64, c_coh (Na,) float64)
    satisfying R_approx = diag(d_diag) + U @ U^H.
    """
    p_ant = np.asarray(p_ant, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int32)
    na = p_ant.shape[0]
    if na == 0:
        return np.zeros((0, 0), dtype=np.complex128), np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    # Determine bit-identical shift origin p_ref for the CMT Gaussian kernel.
    if p_ref is not None:
        origin = np.asarray(p_ref, dtype=np.float64).reshape(1, 3)
    else:
        roots = np.where(hops == 0)[0]
        if roots.size > 0:
            origin = p_ant[int(roots[0]) : int(roots[0]) + 1]
        else:
            conn_idx = np.where(hops >= 0)[0]
            if conn_idx.size > 0:
                origin = p_ant[int(conn_idx[0]) : int(conn_idx[0]) + 1]
            else:
                origin = np.zeros((1, 3), dtype=np.float64)
    p_shift = p_ant - origin

    lambda_m = cfg.c0_ms / cfg.f0_hz
    k0 = 2.0 * math.pi / lambda_m
    alpha = 0.5 * (k0 * cfg.cmt_sigma_u) ** 2

    # Marginal Ruze coherence factor per node (0 for disconnected hops < 0)
    var_i = cfg.sigma_base_rad ** 2 + np.maximum(hops, 0) * (cfg.sigma_hop_rad ** 2) + (k0 * cfg.sigma_pos_m) ** 2
    c_coh = np.where(hops >= 0, np.exp(-0.5 * var_i), 0.0)

    d_diag = np.full(na, 1.0 + cfg.diag_load_sigma2, dtype=np.float64)
    if not jammers_est:
        return np.zeros((na, 0), dtype=np.complex128), d_diag, c_coh

    z_upright = np.broadcast_to(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (na, 3))
    inr_sqrt = math.sqrt(cfg.jammer_inr_lin)

    u_blocks: list[np.ndarray] = []
    basis = cfg.admm_basis

    if basis == "taylor6":
        terms = _taylor_multi_indices(6)
        taylor_deg = 6
        two_alpha_sqrt = math.sqrt(2.0 * alpha)
        fitc_corr = False
    elif basis == "taylor2_fitc":
        terms = _taylor_multi_indices(2)
        taylor_deg = 2
        two_alpha_sqrt = math.sqrt(2.0 * alpha)
        fitc_corr = True
    elif basis == "nystrom6":
        lm_pts, K_inv_sqrt = _nystrom_disk_landmarks(round(alpha, 12), n_grid=6, max_pts=24, radius_m=4.6)
        fitc_corr = False
    elif basis == "nystrom4_fitc":
        lm_pts, K_inv_sqrt = _nystrom_square4_landmarks(round(alpha, 12), radius_m=2.5)
        fitc_corr = True
    elif basis == "ruze_mvdr":
        terms = None
        fitc_corr = False
    else:
        raise ValueError(f"Unsupported admm_basis: {basis}")

    for u_m, v_m in jammers_est:
        u_m_f, v_m_f = float(u_m), float(v_m)
        w_m = math.sqrt(max(1.0 - u_m_f * u_m_f - v_m_f * v_m_f, 1e-12))
        aj = exact_steering_vec_6dof(p_ant, z_upright, (u_m_f, v_m_f), None, k0)
        d_diag += cfg.jammer_inr_lin * (1.0 - c_coh * c_coh) * (np.abs(aj) ** 2)

        bx = p_shift[:, 0] - (u_m_f / w_m) * p_shift[:, 2]
        by = p_shift[:, 1] - (v_m_f / w_m) * p_shift[:, 2]
        c_aj = inr_sqrt * c_coh * aj  # (na,)

        if basis == "ruze_mvdr":
            u_blocks.append(c_aj[:, None])
        elif basis in ("taylor6", "taylor2_fitc"):
            env = np.exp(-alpha * (bx * bx + by * by))
            px = [np.ones(na, dtype=np.float64)]
            py = [np.ones(na, dtype=np.float64)]
            for _d in range(1, taylor_deg + 1):
                px.append(px[-1] * bx)
                py.append(py[-1] * by)
            Phi = np.empty((na, len(terms)), dtype=np.float64)
            for idx, (p, q, coeff) in enumerate(terms):
                Phi[:, idx] = env * (coeff * (two_alpha_sqrt ** (p + q))) * px[p] * py[q]
            if fitc_corr:
                # Strictly row-local FITC diagonal preservation: restores exact R_ii with zero comms
                diag_res = np.maximum(0.0, 1.0 - np.sum(Phi * Phi, axis=1))
                d_diag += cfg.jammer_inr_lin * (c_coh * c_coh) * diag_res * (np.abs(aj) ** 2)
            u_blocks.append(c_aj[:, None] * Phi)
        else:  # nystrom6 / nystrom4_fitc
            b_pts = np.stack((bx, by), axis=-1)  # (na, 2)
            diff = b_pts[:, None, :] - lm_pts[None, :, :]  # (na, P, 2)
            d2 = np.sum(diff * diff, axis=-1)
            K_nm = np.exp(-alpha * d2)
            Phi = K_nm @ K_inv_sqrt  # (na, P)
            if fitc_corr:
                diag_res = np.maximum(0.0, 1.0 - np.sum(Phi * Phi, axis=1))
                d_diag += cfg.jammer_inr_lin * (c_coh * c_coh) * diag_res * (np.abs(aj) ** 2)
            u_blocks.append(c_aj[:, None] * Phi)

    U = np.concatenate(u_blocks, axis=1).astype(np.complex128, copy=False)
    return U, d_diag, c_coh


def _connected_component_ids(adj_sym: np.ndarray) -> np.ndarray:
    """Label connected components of an undirected adjacency matrix (no N x N float alloc)."""
    na = adj_sym.shape[0]
    comp = np.full(na, -1, dtype=np.int32)
    cid = 0
    for i in range(na):
        if comp[i] >= 0:
            continue
        comp[i] = cid
        stack = [i]
        while stack:
            u = stack.pop()
            for v in np.where(adj_sym[u])[0]:
                if comp[v] < 0:
                    comp[v] = cid
                    stack.append(int(v))
        cid += 1
    return comp


def _solve_sufficient_stat_cheb(
    U: np.ndarray,
    d_diag: np.ndarray,
    a_s: np.ndarray,
    hops: np.ndarray,
    adj_sym: np.ndarray,
    n_rounds: int,
) -> tuple[np.ndarray, float, int]:
    """Chebyshev-accelerated 1-hop Metropolis-Hastings gossip on (S_i, g_i).

    Strictly zero (N, N) matrix instantiation — uses neighbor adjacency lists only.
    Returns (weights (Na,), consensus_residual, total_directed_msgs).
    """
    na, R = U.shape
    conn = hops >= 0
    # Build 1-hop neighbor lists and Metropolis-Hastings weights per edge
    deg = np.sum(adj_sym, axis=1).astype(np.int32)
    nbr_lists = [np.where(adj_sym[i])[0] for i in range(na)]

    # Local rank-1 sufficient statistics packed into contiguous float64 view for fast BLAS
    iu_r, iu_c = np.triu_indices(R)
    n_tri = iu_r.size
    state_S = np.zeros((na, n_tri), dtype=np.complex128)
    state_g = np.zeros((na, R), dtype=np.complex128)
    state_e = np.zeros((na,), dtype=np.float64)

    # Identify one seed leader per connected component for decentralized N_comp counting
    comp = _connected_component_ids(adj_sym)
    seen_comp: set[int] = set()
    for i in range(na):
        if conn[i]:
            u_tilde_i = U[i].conj()  # charter convention: U_{i,:} = u_tilde_i^H
            inv_d = 1.0 / d_diag[i]
            state_S[i] = inv_d * u_tilde_i[iu_r] * u_tilde_i[iu_c].conj()
            state_g[i] = (a_s[i] * inv_d) * u_tilde_i
            c_id = int(comp[i])
            if c_id not in seen_comp:
                seen_comp.add(c_id)
                state_e[i] = 1.0

    # Lazy Metropolis-Hastings 1-hop weights (strictly neighbor lists, zero (N, N) alloc)
    w_edge: list[np.ndarray] = []
    w_self = np.empty(na, dtype=np.float64)
    for i in range(na):
        nb = nbr_lists[i]
        if nb.size == 0:
            w_edge.append(np.zeros((0,), dtype=np.float64))
            w_self[i] = 1.0
        else:
            wij = 0.85 / (1.0 + np.maximum(deg[i], deg[nb]).astype(np.float64))
            w_edge.append(wij)
            w_self[i] = 1.0 - float(np.sum(wij))

    # Pack (S_real, S_imag, g_real, g_imag, e) into ONE contiguous real float64 buffer!
    # Reduces 3 separate Python passes & allocations per node per round to 1 single BLAS dot.
    n_S_r = 2 * n_tri
    n_g_r = 2 * R
    buf_cur = np.empty((na, n_S_r + n_g_r + 1), dtype=np.float64)
    buf_cur[:, :n_S_r] = state_S.view(np.float64)
    buf_cur[:, n_S_r : n_S_r + n_g_r] = state_g.view(np.float64)
    buf_cur[:, -1] = state_e
    buf_prev = buf_cur.copy()
    buf_mh = np.empty_like(buf_cur)
    buf_nxt = np.empty_like(buf_cur)

    rho_est = 0.82
    w_cheb = 1.0
    total_msgs = 0

    for k in range(n_rounds):
        for i in range(na):
            nb = nbr_lists[i]
            if nb.size == 0:
                buf_mh[i] = buf_cur[i]
            else:
                np.multiply(buf_cur[i], w_self[i], out=buf_mh[i])
                buf_mh[i] += w_edge[i] @ buf_cur[nb]
                total_msgs += int(nb.size)

        if k == 0:
            buf_prev, buf_cur, buf_mh = buf_cur, buf_mh, buf_prev
            w_cheb = 2.0 / (2.0 - rho_est * rho_est)
        else:
            np.multiply(buf_mh, w_cheb, out=buf_nxt)
            buf_nxt += (1.0 - w_cheb) * buf_prev
            buf_prev, buf_cur, buf_nxt = buf_cur, buf_nxt, buf_prev
            w_cheb = 1.0 / (1.0 - 0.25 * rho_est * rho_est * w_cheb)

    S_cur = np.ascontiguousarray(buf_cur[:, :n_S_r]).view(np.complex128)
    g_cur = np.ascontiguousarray(buf_cur[:, n_S_r : n_S_r + n_g_r]).view(np.complex128)
    e_cur = buf_cur[:, -1]

    # Local Woodbury solve per node & exact decentralized normalization kappa_i
    weights = np.zeros(na, dtype=np.complex128)
    y_all = np.zeros((na, R), dtype=np.complex128)
    H_buf = np.empty((R, R), dtype=np.complex128)
    I_R = np.eye(R, dtype=np.complex128)
    n_hat_arr = np.zeros(na, dtype=np.float64)

    for i in range(na):
        if not conn[i]:
            continue
        if e_cur[i] > 1e-8:
            n_hat = 1.0 / float(e_cur[i])
        else:
            n_hat = float(np.sum(conn))
        n_hat_arr[i] = n_hat
        H_buf.fill(0.0)
        s_scaled = n_hat * S_cur[i]
        H_buf[iu_r, iu_c] = s_scaled
        H_buf[iu_c, iu_r] = s_scaled.conj()
        H_buf += I_R
        g_scaled = n_hat * g_cur[i]
        y_i = np.linalg.solve(H_buf, g_scaled)
        y_all[i] = y_i
        u_tilde_i = U[i].conj()
        weights[i] = (a_s[i] - np.vdot(u_tilde_i, y_i)) / d_diag[i]

    # Consensus residual across connected nodes within each component
    res_max = 0.0
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        if np.sum(mask) >= 2:
            y_bar = np.mean(y_all[mask], axis=0)
            r_c = float(np.max(np.linalg.norm(y_all[mask] - y_bar[None, :], axis=1)))
            if r_c > res_max:
                res_max = r_c

    # Decentralized scalar kappa_i gossip for exact unit gain w^H a_s = 1
    kappa = np.where(conn, n_hat_arr * a_s.conj() * weights, 0.0).astype(np.complex128)
    k_prev = kappa.copy()
    w_k = 1.0
    for k in range(n_rounds):
        k_mh = np.empty_like(kappa)
        for i in range(na):
            nb = nbr_lists[i]
            if nb.size == 0:
                k_mh[i] = kappa[i]
            else:
                k_mh[i] = w_self[i] * kappa[i] + np.dot(w_edge[i], kappa[nb])
        if k == 0:
            k_nxt = k_mh
            w_k = 2.0 / (2.0 - rho_est * rho_est)
        else:
            k_nxt = w_k * k_mh + (1.0 - w_k) * k_prev
            w_k = 1.0 / (1.0 - 0.25 * rho_est * rho_est * w_k)
        k_prev = kappa
        kappa = k_nxt

    for i in range(na):
        if conn[i] and abs(kappa[i]) > 1e-12:
            weights[i] = weights[i] / np.conj(kappa[i])

    return weights, res_max, total_msgs


def _solve_sufficient_stat_push_sum(
    U: np.ndarray,
    d_diag: np.ndarray,
    a_s: np.ndarray,
    hops: np.ndarray,
    adj_dir: np.ndarray,
    n_rounds: int,
) -> tuple[np.ndarray, float, int]:
    """Column-stochastic Push-Sum gossip on sufficient statistics (S_i, g_i, omega_i).

    Exact under arbitrary directed asymmetric packet drops as long as union graph
    is strongly connected (Charter Section 5.4). Zero (N, N) matrix instantiation.
    """
    na, R = U.shape
    conn = hops >= 0
    out_lists = [np.where(adj_dir[i])[0] for i in range(na)]
    out_deg = np.array([nb.size for nb in out_lists], dtype=np.int32)

    iu_r, iu_c = np.triu_indices(R)
    n_tri = iu_r.size

    S_sum = np.zeros((na, n_tri), dtype=np.complex128)
    g_sum = np.zeros((na, R), dtype=np.complex128)
    omega = np.ones((na,), dtype=np.float64)
    e_sum = np.zeros((na,), dtype=np.float64)

    # Seed one root per weakly connected component for decentralized N_comp counting
    adj_sym = adj_dir | adj_dir.T
    comp = _connected_component_ids(adj_sym)
    seen_comp: set[int] = set()
    for i in range(na):
        if conn[i]:
            u_tilde_i = U[i].conj()
            inv_d = 1.0 / d_diag[i]
            S_sum[i] = inv_d * u_tilde_i[iu_r] * u_tilde_i[iu_c].conj()
            g_sum[i] = (a_s[i] * inv_d) * u_tilde_i
            c_id = int(comp[i])
            if c_id not in seen_comp:
                seen_comp.add(c_id)
                e_sum[i] = 1.0

    # Precompute incoming neighbor lists & sender split weights (zero (N, N) matrix!)
    in_lists = [np.where(adj_dir[:, i])[0] for i in range(na)]
    inv_out_deg = 1.0 / (out_deg.astype(np.float64) + 1.0)
    in_weights = [inv_out_deg[nb] for nb in in_lists]

    n_S_r = 2 * n_tri
    n_g_r = 2 * R
    buf_cur = np.empty((na, n_S_r + n_g_r + 2), dtype=np.float64)
    buf_cur[:, :n_S_r] = S_sum.view(np.float64)
    buf_cur[:, n_S_r : n_S_r + n_g_r] = g_sum.view(np.float64)
    buf_cur[:, -2] = omega
    buf_cur[:, -1] = e_sum
    buf_nxt = np.empty_like(buf_cur)

    total_msgs = 0
    for _ in range(n_rounds):
        for i in range(na):
            nb = in_lists[i]
            np.multiply(buf_cur[i], inv_out_deg[i], out=buf_nxt[i])
            if nb.size > 0:
                buf_nxt[i] += in_weights[i] @ buf_cur[nb]
                total_msgs += int(nb.size)
        buf_cur, buf_nxt = buf_nxt, buf_cur

    S_sum = np.ascontiguousarray(buf_cur[:, :n_S_r]).view(np.complex128)
    g_sum = np.ascontiguousarray(buf_cur[:, n_S_r : n_S_r + n_g_r]).view(np.complex128)
    omega = buf_cur[:, -2]
    e_sum = buf_cur[:, -1]

    weights = np.zeros(na, dtype=np.complex128)
    y_all = np.zeros((na, R), dtype=np.complex128)
    H_buf = np.empty((R, R), dtype=np.complex128)
    I_R = np.eye(R, dtype=np.complex128)
    n_hat_arr = np.zeros(na, dtype=np.float64)

    n_conn_tot = float(max(int(np.sum(conn)), 1))
    for i in range(na):
        if not conn[i] or omega[i] <= 1e-15:
            continue
        inv_w = 1.0 / float(omega[i])
        if e_sum[i] > 1e-8:
            n_hat = float(np.clip(omega[i] / e_sum[i], 1.0, n_conn_tot))
        else:
            n_hat = n_conn_tot
        n_hat_arr[i] = n_hat
        s_bar = S_sum[i] * inv_w
        g_bar = g_sum[i] * inv_w
        H_buf.fill(0.0)
        s_scaled = n_hat * s_bar
        H_buf[iu_r, iu_c] = s_scaled
        H_buf[iu_c, iu_r] = s_scaled.conj()
        H_buf += I_R
        y_i = np.linalg.solve(H_buf, n_hat * g_bar)
        y_all[i] = y_i
        u_tilde_i = U[i].conj()
        weights[i] = (a_s[i] - np.vdot(u_tilde_i, y_i)) / d_diag[i]

    res_max = 0.0
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        if np.sum(mask) >= 2:
            y_bar = np.mean(y_all[mask], axis=0)
            r_c = float(np.max(np.linalg.norm(y_all[mask] - y_bar[None, :], axis=1)))
            if r_c > res_max:
                res_max = r_c

    # Push-Sum scalar normalization for exact unit gain w^H a_s = 1
    k_sum = np.where(conn, n_hat_arr * a_s.conj() * weights, 0.0).astype(np.complex128)
    kw = np.ones((na,), dtype=np.float64)
    for _ in range(n_rounds):
        kn = np.zeros_like(k_sum)
        wn = np.zeros_like(kw)
        for j in range(na):
            denom = float(out_deg[j] + 1)
            ks = k_sum[j] / denom
            ws = kw[j] / denom
            kn[j] += ks
            wn[j] += ws
            nb = out_lists[j]
            if nb.size > 0:
                kn[nb] += ks
                wn[nb] += ws
        k_sum, kw = kn, wn

    for i in range(na):
        if conn[i] and kw[i] > 1e-15:
            k_bar = k_sum[i] / kw[i]
            if abs(k_bar) > 1e-12:
                weights[i] = weights[i] / np.conj(k_bar)

    return weights, res_max, total_msgs


def _solve_dual_admm_vector(
    U: np.ndarray,
    d_diag: np.ndarray,
    a_s: np.ndarray,
    hops: np.ndarray,
    adj_sym: np.ndarray,
    rho_admm: float,
    n_rounds: int,
) -> tuple[np.ndarray, float, int]:
    """One-hop Vector Dual Consensus ADMM with closed-form Sherman-Morrison primal update.

    Message payload per directed edge per round is strictly O(R_tot): 16 * R_tot bytes.
    Zero (N, N) matrix instantiation.
    """
    na, R = U.shape
    conn = hops >= 0
    nbr_lists = [np.where(adj_sym[i])[0] for i in range(na)]
    comp = _connected_component_ids(adj_sym)
    # Count component size (for decentralized 1/N_comp scaling inside each component)
    comp_size = np.zeros(na, dtype=np.float64)
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        comp_size[mask] = float(np.sum(mask))

    u_tilde = U.conj()  # (na, R), charter convention U_{i,:} = u_tilde_i^H
    u_norm2 = np.sum(np.abs(u_tilde) ** 2, axis=1)
    y = np.zeros((na, R), dtype=np.complex128)
    lam = np.zeros((na, R), dtype=np.complex128)
    total_msgs = 0

    for _ in range(n_rounds):
        y_nxt = np.zeros_like(y)
        for i in range(na):
            if not conn[i]:
                continue
            nb = nbr_lists[i]
            deg_i = float(nb.size)
            n_loc = max(comp_size[i], 1.0)
            gamma_i = (1.0 / n_loc) + 2.0 * rho_admm * deg_i
            nbr_sum = np.sum(y[nb], axis=0) if nb.size > 0 else 0.0
            rhs = (a_s[i] / d_diag[i]) * u_tilde[i] + rho_admm * (deg_i * y[i] + nbr_sum) - lam[i]
            dot_u_rhs = np.vdot(u_tilde[i], rhs)
            denom = d_diag[i] * gamma_i + u_norm2[i]
            y_nxt[i] = (rhs - (dot_u_rhs / denom) * u_tilde[i]) / gamma_i
            total_msgs += int(nb.size)

        # Dual update along active undirected edges
        for i in range(na):
            if not conn[i]:
                continue
            nb = nbr_lists[i]
            if nb.size > 0:
                lam[i] = lam[i] + rho_admm * (float(nb.size) * y_nxt[i] - np.sum(y_nxt[nb], axis=0))
        y = y_nxt

    weights = np.zeros(na, dtype=np.complex128)
    for i in range(na):
        if conn[i]:
            weights[i] = (a_s[i] - np.vdot(u_tilde[i], y[i])) / d_diag[i]

    res_max = 0.0
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        if np.sum(mask) >= 2:
            y_bar = np.mean(y[mask], axis=0)
            r_c = float(np.max(np.linalg.norm(y[mask] - y_bar[None, :], axis=1)))
            if r_c > res_max:
                res_max = r_c

    # Decentralized scalar normalization (component average of N_comp * a_s^* w_i)
    deg = np.sum(adj_sym, axis=1).astype(np.float64)
    kappa = np.where(conn, comp_size * a_s.conj() * weights, 0.0).astype(np.complex128)
    for _ in range(max(n_rounds, 25)):
        kn = np.empty_like(kappa)
        for i in range(na):
            nb = nbr_lists[i]
            if nb.size == 0:
                kn[i] = kappa[i]
            else:
                wij = 0.85 / (1.0 + np.maximum(deg[i], deg[nb]))
                kn[i] = (1.0 - float(np.sum(wij))) * kappa[i] + np.dot(wij, kappa[nb])
        kappa = kn

    for i in range(na):
        if conn[i] and abs(kappa[i]) > 1e-12:
            weights[i] = weights[i] / np.conj(kappa[i])

    return weights, res_max, total_msgs


def _solve_sufficient_stat_push_sum_f32(
    U: np.ndarray,
    d_diag: np.ndarray,
    a_s: np.ndarray,
    hops: np.ndarray,
    adj_dir: np.ndarray,
    n_rounds: int,
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Column-stochastic Push-Sum gossip with float32/complex64 wire quantization.

    Zero (N, N) matrix instantiation. Tracks BOTH directed edge transmissions (unicast)
    and unique transmitting UAVs per round (wireless 1-hop broadcast), including the
    scalar kappa normalization rounds honestly.
    Returns (weights, res_max, stat_msgs, stat_tx, kappa_msgs, kappa_tx).
    """
    na, R = U.shape
    conn = hops >= 0
    out_lists = [np.where(adj_dir[i])[0] for i in range(na)]
    out_deg = np.array([nb.size for nb in out_lists], dtype=np.int32)
    in_lists = [np.where(adj_dir[:, i])[0] for i in range(na)]
    inv_out_deg = 1.0 / (out_deg.astype(np.float64) + 1.0)
    in_weights = [inv_out_deg[nb] for nb in in_lists]

    iu_r, iu_c = np.triu_indices(R)
    n_tri = iu_r.size

    S_sum = np.zeros((na, n_tri), dtype=np.complex128)
    g_sum = np.zeros((na, R), dtype=np.complex128)
    omega = np.ones((na,), dtype=np.float64)
    e_sum = np.zeros((na,), dtype=np.float64)

    adj_sym = adj_dir | adj_dir.T
    comp = _connected_component_ids(adj_sym)
    seen_comp: set[int] = set()
    for i in range(na):
        if conn[i]:
            u_tilde_i = U[i].conj()
            inv_d = 1.0 / d_diag[i]
            S_sum[i] = inv_d * u_tilde_i[iu_r] * u_tilde_i[iu_c].conj()
            g_sum[i] = (a_s[i] * inv_d) * u_tilde_i
            c_id = int(comp[i])
            if c_id not in seen_comp:
                seen_comp.add(c_id)
                e_sum[i] = 1.0

    # Local accumulator stays float64; over-the-air messages quantized strictly to float32/complex64
    n_S_r = 2 * n_tri
    n_g_r = 2 * R
    buf_cur = np.empty((na, n_S_r + n_g_r + 2), dtype=np.float64)
    buf_cur[:, :n_S_r] = S_sum.view(np.float64)
    buf_cur[:, n_S_r : n_S_r + n_g_r] = g_sum.view(np.float64)
    buf_cur[:, -2] = omega
    buf_cur[:, -1] = e_sum
    buf_nxt = np.empty_like(buf_cur)

    active_tx_per_rd = int(np.sum(out_deg > 0))
    total_msgs = 0
    total_tx = 0
    for _ in range(n_rounds):
        buf_wire = buf_cur.astype(np.float32).astype(np.float64)
        for i in range(na):
            nb = in_lists[i]
            np.multiply(buf_cur[i], inv_out_deg[i], out=buf_nxt[i])
            if nb.size > 0:
                buf_nxt[i] += in_weights[i] @ buf_wire[nb]
                total_msgs += int(nb.size)
        total_tx += active_tx_per_rd
        buf_cur, buf_nxt = buf_nxt, buf_cur

    S_sum = np.ascontiguousarray(buf_cur[:, :n_S_r]).view(np.complex128)
    g_sum = np.ascontiguousarray(buf_cur[:, n_S_r : n_S_r + n_g_r]).view(np.complex128)
    omega = buf_cur[:, -2]
    e_sum = buf_cur[:, -1]

    weights = np.zeros(na, dtype=np.complex128)
    y_all = np.zeros((na, R), dtype=np.complex128)
    H_buf = np.empty((R, R), dtype=np.complex128)
    I_R = np.eye(R, dtype=np.complex128)
    n_hat_arr = np.zeros(na, dtype=np.float64)
    n_conn_tot = float(max(int(np.sum(conn)), 1))

    for i in range(na):
        if not conn[i] or omega[i] <= 1e-15:
            continue
        inv_w = 1.0 / float(omega[i])
        if e_sum[i] > 1e-8:
            n_hat = float(np.clip(omega[i] / e_sum[i], 1.0, n_conn_tot))
        else:
            n_hat = n_conn_tot
        n_hat_arr[i] = n_hat
        H_buf.fill(0.0)
        s_scaled = n_hat * (S_sum[i] * inv_w)
        H_buf[iu_r, iu_c] = s_scaled
        H_buf[iu_c, iu_r] = s_scaled.conj()
        H_buf += I_R
        y_i = np.linalg.solve(H_buf, n_hat * (g_sum[i] * inv_w))
        y_all[i] = y_i
        weights[i] = (a_s[i] - np.vdot(U[i].conj(), y_i)) / d_diag[i]

    res_max = 0.0
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        if np.sum(mask) >= 2:
            y_bar = np.mean(y_all[mask], axis=0)
            r_c = float(np.max(np.linalg.norm(y_all[mask] - y_bar[None, :], axis=1)))
            if r_c > res_max:
                res_max = r_c

    k_sum = np.where(conn, n_hat_arr * a_s.conj() * weights, 0.0).astype(np.complex128)
    kw = np.ones((na,), dtype=np.float64)
    kappa_msgs = 0
    kappa_tx = 0
    for _ in range(n_rounds):
        ks_wire = k_sum.astype(np.complex64).astype(np.complex128)
        kw_wire = kw.astype(np.float32).astype(np.float64)
        kn = np.zeros_like(k_sum)
        wn = np.zeros_like(kw)
        for j in range(na):
            denom = float(out_deg[j] + 1)
            kn[j] += k_sum[j] / denom
            wn[j] += kw[j] / denom
            nb = out_lists[j]
            if nb.size > 0:
                kn[nb] += ks_wire[j] / denom
                wn[nb] += kw_wire[j] / denom
                kappa_msgs += int(nb.size)
                kappa_tx += 1
        k_sum, kw = kn, wn

    for i in range(na):
        if conn[i] and kw[i] > 1e-15:
            k_bar = k_sum[i] / kw[i]
            if abs(k_bar) > 1e-12:
                weights[i] = weights[i] / np.conj(k_bar)

    return weights, res_max, total_msgs, total_tx, kappa_msgs, kappa_tx


def _solve_dual_admm_warm_edge(
    U: np.ndarray,
    d_diag: np.ndarray,
    a_s: np.ndarray,
    hops: np.ndarray,
    adj_sym: np.ndarray,
    rho_admm: float,
    n_rounds: int,
    idx_alive: np.ndarray | None = None,
    warm_state: dict | None = None,
    over_relax: float = 1.2,
) -> tuple[np.ndarray, float, int, int, int, int]:
    """Warm-started, exact rank-1 Sherman-Morrison local-Hessian, over-relaxed Dual Consensus ADMM.

    Uses skew-symmetric edge-wise dual variables lam_edge[(u_i, u_j)] so dropped links or
    UAV attrition preserve sum_{i in C} lam_i = 0 identically without dual drift.
    All over-the-air messages are quantized strictly to complex64 (8 B/element).
    Includes Chebyshev-accelerated scalar kappa gossip (8 B/msg) counted explicitly.
    Returns (weights, res_max, admm_msgs, admm_tx, kappa_msgs, kappa_tx).
    """
    na, R = U.shape
    conn = hops >= 0
    if idx_alive is None:
        idx_alive = np.arange(na, dtype=np.int32)
    nbr_lists = [np.where(adj_sym[i])[0] for i in range(na)]
    deg_arr = np.array([nb.size for nb in nbr_lists], dtype=np.int32)
    comp = _connected_component_ids(adj_sym)
    comp_size = np.zeros(na, dtype=np.float64)
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        comp_size[mask] = float(np.sum(mask))

    u_tilde = U.conj()  # (na, R), charter convention U_{i,:} = u_tilde_i^H
    u_norm2 = np.sum(np.abs(u_tilde) ** 2, axis=1)

    # Restore warm primal y and skew-symmetric edge duals lam_edge keyed by global UAV IDs
    y = np.zeros((na, R), dtype=np.complex128)
    lam = np.zeros((na, R), dtype=np.complex128)
    lam_edge: dict[tuple[int, int], np.ndarray] = {}
    if warm_state is not None:
        y_prev_map = warm_state.get("y_map", {})
        for i in range(na):
            if not conn[i]:
                continue
            uid = int(idx_alive[i])
            if uid in y_prev_map:
                vec = y_prev_map[uid]
                if vec.shape == (R,) and np.all(np.isfinite(vec)):
                    y[i] = vec
        prev_edges = warm_state.get("lam_edge", {})
        alive_keys: set[tuple[int, int]] = set()
        for i in range(na):
            if not conn[i]:
                continue
            ui = int(idx_alive[i])
            for j in nbr_lists[i]:
                if not conn[j]:
                    continue
                uj = int(idx_alive[j])
                key = (ui, uj) if ui < uj else (uj, ui)
                alive_keys.add(key)
                if key in prev_edges:
                    evec = prev_edges[key]
                    if evec.shape == (R,) and np.all(np.isfinite(evec)):
                        lam[i] += (1.0 if ui < uj else -1.0) * evec
        lam_edge = {k: prev_edges[k].copy() for k in alive_keys if k in prev_edges and prev_edges[k].shape == (R,)}

    active_tx_per_rd = int(np.sum(deg_arr > 0))
    total_msgs = 0
    total_tx = 0

    for _ in range(n_rounds):
        y_wire = y.astype(np.complex64).astype(np.complex128)
        y_nxt = np.zeros_like(y)
        for i in range(na):
            if not conn[i]:
                continue
            nb = nbr_lists[i]
            deg_i = float(nb.size)
            n_loc = max(comp_size[i], 1.0)
            gamma_i = (1.0 / n_loc) + 2.0 * rho_admm * deg_i
            nbr_sum = np.sum(y_wire[nb], axis=0) if nb.size > 0 else 0.0
            rhs = (a_s[i] / d_diag[i]) * u_tilde[i] + rho_admm * (deg_i * y_wire[i] + nbr_sum) - lam[i]
            dot_u_rhs = np.vdot(u_tilde[i], rhs)
            denom = d_diag[i] * gamma_i + u_norm2[i]
            y_nxt[i] = (rhs - (dot_u_rhs / denom) * u_tilde[i]) / gamma_i
            total_msgs += int(nb.size)
        total_tx += active_tx_per_rd

        # Over-relaxed primal message for dual update
        y_bar = over_relax * y_nxt + (1.0 - over_relax) * y
        y_bar_wire = y_bar.astype(np.complex64).astype(np.complex128)
        for i in range(na):
            if not conn[i]:
                continue
            nb = nbr_lists[i]
            if nb.size > 0:
                lam[i] += rho_admm * (float(nb.size) * y_bar_wire[i] - np.sum(y_bar_wire[nb], axis=0))
                ui = int(idx_alive[i])
                for j in nb:
                    if not conn[j]:
                        continue
                    uj = int(idx_alive[j])
                    if ui < uj:
                        key = (ui, uj)
                        if key in lam_edge:
                            lam_edge[key] += rho_admm * (y_bar_wire[i] - y_bar_wire[j])
                        else:
                            lam_edge[key] = rho_admm * (y_bar_wire[i] - y_bar_wire[j])
        y = y_nxt

    if warm_state is not None:
        y_map_new = {int(idx_alive[i]): y[i].copy() for i in range(na) if conn[i] and np.all(np.isfinite(y[i]))}
        warm_state["y_map"] = y_map_new
        warm_state["lam_edge"] = {k: v for k, v in lam_edge.items() if np.all(np.isfinite(v))}

    weights = np.zeros(na, dtype=np.complex128)
    for i in range(na):
        if conn[i]:
            weights[i] = (a_s[i] - np.vdot(u_tilde[i], y[i])) / d_diag[i]

    res_max = 0.0
    for c_id in np.unique(comp[conn]) if np.any(conn) else []:
        mask = conn & (comp == c_id)
        if np.sum(mask) >= 2:
            y_bar_c = np.mean(y[mask], axis=0)
            r_c = float(np.max(np.linalg.norm(y[mask] - y_bar_c[None, :], axis=1)))
            if r_c > res_max:
                res_max = r_c

    # Chebyshev-accelerated scalar kappa normalization (complex64 = 8 B/msg, counted honestly)
    deg_f = deg_arr.astype(np.float64)
    w_edge = [0.85 / (1.0 + np.maximum(deg_f[i], deg_f[nb])) if nb.size > 0 else np.zeros(0) for i, nb in enumerate(nbr_lists)]
    w_self = np.array([1.0 - float(np.sum(we)) if we.size > 0 else 1.0 for we in w_edge], dtype=np.float64)
    kappa = np.where(conn, comp_size * a_s.conj() * weights, 0.0).astype(np.complex128)
    k_prev = kappa.copy()
    rho_est = 0.80
    w_k = 1.0
    kappa_msgs = 0
    kappa_tx = 0
    for k in range(n_rounds):
        k_wire = kappa.astype(np.complex64).astype(np.complex128)
        k_mh = np.empty_like(kappa)
        for i in range(na):
            nb = nbr_lists[i]
            if nb.size == 0:
                k_mh[i] = kappa[i]
            else:
                k_mh[i] = w_self[i] * kappa[i] + np.dot(w_edge[i], k_wire[nb])
                kappa_msgs += int(nb.size)
        kappa_tx += active_tx_per_rd
        if k == 0:
            k_nxt = k_mh
            w_k = 2.0 / (2.0 - rho_est * rho_est)
        else:
            k_nxt = w_k * k_mh + (1.0 - w_k) * k_prev
            w_k = 1.0 / (1.0 - 0.25 * rho_est * rho_est * w_k)
        k_prev = kappa
        kappa = k_nxt

    for i in range(na):
        if conn[i] and abs(kappa[i]) > 1e-12 and np.isfinite(kappa[i]):
            weights[i] = weights[i] / np.conj(kappa[i])
    if not np.all(np.isfinite(weights)):
        weights = np.where(conn, a_s / np.maximum(d_diag, 1e-9), 0.0 + 0.0j)
        den = np.vdot(weights, a_s)
        if abs(den) > 1e-12:
            weights = weights / np.conj(den)

    return weights, res_max, total_msgs, total_tx, kappa_msgs, kappa_tx


def solve_consensus_admm_mvdr(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    hops: np.ndarray,
    adj_lossy: np.ndarray,
    target_uv: tuple[float, float],
    jammers_est: list[tuple[float, float]],
    cfg: SimConfig,
    rng_comms: np.random.Generator | None = None,
    *,
    k_overlay: int | None = None,
    idx_alive: np.ndarray | None = None,
    warm_state: dict | None = None,
    over_relax: float = 1.2,
    byte_stats: dict[str, int] | None = None,
) -> BeamformerOutput:
    """Solve distributed MVDR + Projected-3D CMT beamforming with zero global N x N assembly."""
    _ = rng_comms  # deterministic given observed active adjacency mask
    t0 = time.perf_counter()

    p_ant = np.asarray(p_ant, dtype=np.float64)
    z_axes = np.asarray(z_axes, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int32)
    adj_lossy = np.asarray(adj_lossy, dtype=bool)
    na = p_ant.shape[0]
    if na == 0:
        if byte_stats is not None:
            byte_stats.update({"unicast_bytes": 0, "broadcast_bytes": 0, "bytes_per_msg": 0, "rank_tot": 0, "active_edges_per_rd": 0})
        return BeamformerOutput(
            weights=np.zeros((0,), dtype=np.complex128),
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=None,
            bf_time_ms=0.0,
        )

    lambda_m = cfg.c0_ms / cfg.f0_hz
    k0 = 2.0 * math.pi / lambda_m
    a_s = exact_steering_vec_6dof(p_ant, z_axes, target_uv, cfg.target_range_m, k0)
    # Broadcast sync-root position as single bit-identical shift origin p_ref
    roots = np.where(hops == 0)[0]
    if roots.size > 0:
        p_ref = p_ant[int(roots[0])]
    else:
        conn_idx = np.where(hops >= 0)[0]
        p_ref = p_ant[int(conn_idx[0])] if conn_idx.size > 0 else np.zeros(3, dtype=np.float64)
    U, d_diag, _ = build_local_cmt_factors(p_ant, hops, jammers_est, cfg, p_ref=p_ref)
    R = U.shape[1]

    if R == 0:
        conn = hops >= 0
        w = np.where(conn, a_s / d_diag, 0.0 + 0.0j)
        denom = float(np.vdot(w, a_s).real)
        if denom > 1e-12:
            w /= denom
        dt_ms = (time.perf_counter() - t0) * 1e3
        if byte_stats is not None:
            byte_stats.update({"unicast_bytes": 0, "broadcast_bytes": 0, "bytes_per_msg": 0, "rank_tot": 0, "active_edges_per_rd": 0})
        return BeamformerOutput(
            weights=w,
            bytes_exchanged=0,
            rounds_run=0,
            consensus_residual=0.0,
            sinr_gap_vs_oracle_db=None,
            bf_time_ms=dt_ms,
        )

    mode = cfg.admm_mode
    if mode == "hybrid":
        mode = "push_sum_gossip" if cfg.directed_loss else "cheb_gossip"

    n_rounds = int(cfg.admm_rounds)
    broadcast_bytes = 0
    active_edges_rd = 0
    if mode == "cheb_gossip":
        adj_sym = adj_lossy | adj_lossy.T
        np.fill_diagonal(adj_sym, False)
        if k_overlay is not None:
            adj_sym = _sparse_k_symmetric_overlay(adj_sym, p_ant, k=int(k_overlay))
        weights, res_max, total_msgs = _solve_sufficient_stat_cheb(U, d_diag, a_s, hops, adj_sym, n_rounds)
        bytes_per_msg = (R * (R + 1) // 2 + R) * 16 + 8
        bytes_exchanged = total_msgs * bytes_per_msg
        active_edges_rd = int(np.sum(adj_sym))
        broadcast_bytes = int(np.sum(adj_sym.sum(axis=1) > 0)) * n_rounds * bytes_per_msg
    elif mode == "push_sum_gossip":
        adj_dir = adj_lossy.copy()
        np.fill_diagonal(adj_dir, False)
        if k_overlay is not None:
            adj_dir = _sparse_k_directed_overlay(adj_dir, p_ant, k=int(k_overlay))
        weights, res_max, total_msgs = _solve_sufficient_stat_push_sum(U, d_diag, a_s, hops, adj_dir, n_rounds)
        bytes_per_msg = (R * (R + 1) // 2 + R) * 16 + 16
        bytes_exchanged = total_msgs * bytes_per_msg
        active_edges_rd = int(np.sum(adj_dir))
        broadcast_bytes = int(np.sum(adj_dir.sum(axis=1) > 0)) * n_rounds * bytes_per_msg
    elif mode == "push_sum_gossip_f32":
        adj_dir = adj_lossy.copy()
        np.fill_diagonal(adj_dir, False)
        if k_overlay is not None:
            adj_dir = _sparse_k_directed_overlay(adj_dir, p_ant, k=int(k_overlay))
        weights, res_max, stat_msgs, stat_tx, kap_msgs, kap_tx = _solve_sufficient_stat_push_sum_f32(
            U, d_diag, a_s, hops, adj_dir, n_rounds
        )
        # Upper triangle of S (complex64) + g (complex64) + omega & e scalars (2*float32)
        bytes_per_msg = (R * (R + 1) // 2 + R) * 8 + 8
        kappa_bpm = 12  # complex64 (8 B) + float32 omega (4 B)
        bytes_exchanged = stat_msgs * bytes_per_msg + kap_msgs * kappa_bpm
        broadcast_bytes = stat_tx * bytes_per_msg + kap_tx * kappa_bpm
        active_edges_rd = int(np.sum(adj_dir))
    elif mode == "dual_admm":
        adj_sym = adj_lossy | adj_lossy.T
        np.fill_diagonal(adj_sym, False)
        if k_overlay is not None:
            adj_sym = _sparse_k_symmetric_overlay(adj_sym, p_ant, k=int(k_overlay))
        weights, res_max, total_msgs = _solve_dual_admm_vector(U, d_diag, a_s, hops, adj_sym, cfg.admm_rho, n_rounds)
        bytes_per_msg = R * 16
        bytes_exchanged = total_msgs * bytes_per_msg
        active_edges_rd = int(np.sum(adj_sym))
        broadcast_bytes = int(np.sum(adj_sym.sum(axis=1) > 0)) * n_rounds * bytes_per_msg
    elif mode == "warm_precond_dual_admm_f32":
        # Physically honest: under directed loss, symmetric ADMM runs ONLY on bidirectional ACK'd links
        adj_sym = (adj_lossy & adj_lossy.T) if cfg.directed_loss else (adj_lossy | adj_lossy.T)
        np.fill_diagonal(adj_sym, False)
        if k_overlay is not None:
            adj_sym = _sparse_k_symmetric_overlay(adj_sym, p_ant, k=int(k_overlay))
        weights, res_max, admm_msgs, admm_tx, kap_msgs, kap_tx = _solve_dual_admm_warm_edge(
            U,
            d_diag,
            a_s,
            hops,
            adj_sym,
            cfg.admm_rho,
            n_rounds,
            idx_alive=idx_alive,
            warm_state=warm_state,
            over_relax=over_relax,
        )
        # Strictly O(R_tot) complex64 vector (8 B/elem) + complex64 scalar kappa (8 B)
        bytes_per_msg = R * 8
        kappa_bpm = 8
        bytes_exchanged = admm_msgs * bytes_per_msg + kap_msgs * kappa_bpm
        broadcast_bytes = admm_tx * bytes_per_msg + kap_tx * kappa_bpm
        active_edges_rd = int(np.sum(adj_sym))
    else:
        raise ValueError(f"Unsupported admm_mode: {cfg.admm_mode}")

    if byte_stats is not None:
        byte_stats.update({
            "unicast_bytes": int(bytes_exchanged),
            "broadcast_bytes": int(broadcast_bytes),
            "bytes_per_msg": int(bytes_per_msg),
            "rank_tot": int(R),
            "active_edges_per_rd": int(active_edges_rd),
        })

    dt_ms = (time.perf_counter() - t0) * 1e3
    return BeamformerOutput(
        weights=weights,
        bytes_exchanged=int(bytes_exchanged),
        rounds_run=n_rounds,
        consensus_residual=float(res_max),
        sinr_gap_vs_oracle_db=None,
        bf_time_ms=float(dt_ms),
    )
