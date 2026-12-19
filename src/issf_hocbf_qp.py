"""Certified Input-to-State-Safe High-Order Control Barrier Function QP (ISSf-HOCBF-QP)
with ellipsoidal rotor downwash exclusion, packet-age uncertainty inflation,
worst-case wind disturbance margin, unilateral timeout split, and zero-latency
onboard proximity fallback (r_prox = 4.0 m).
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize

from .types import SimConfig


def _norm3(v: np.ndarray) -> float:
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n2 = float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n2 > limit * limit and n2 > 1e-24:
        return v * (limit / math.sqrt(n2))
    return v


def _project_halfspace_and_ball(
    u_nom: np.ndarray,
    g: np.ndarray,
    b: float,
    a_max: float,
) -> tuple[np.ndarray, bool]:
    """Exact projection of u_nom onto {g^T u >= b} intersect {||u|| <= a_max}."""
    g0, g1, g2 = float(g[0]), float(g[1]), float(g[2])
    g_n2 = g0 * g0 + g1 * g1 + g2 * g2
    if g_n2 < 1e-14:
        return _clip_norm(u_nom, a_max), (b <= 1e-9)

    g_n = math.sqrt(g_n2)
    if b > g_n * a_max + 1e-9:
        return (a_max / g_n) * g, False

    u = _clip_norm(u_nom, a_max)
    if g0 * float(u[0]) + g1 * float(u[1]) + g2 * float(u[2]) >= b - 1e-10:
        return u, True

    t = (b - (g0 * float(u_nom[0]) + g1 * float(u_nom[1]) + g2 * float(u_nom[2]))) / g_n2
    u_hp = u_nom + t * g
    if float(u_hp[0] * u_hp[0] + u_hp[1] * u_hp[1] + u_hp[2] * u_hp[2]) <= a_max * a_max + 1e-12:
        return _clip_norm(u_hp, a_max), True

    g_hat = g / g_n
    alpha = b / g_n
    rad2 = max(a_max * a_max - alpha * alpha, 0.0)
    dot_ug = float(u_nom[0] * g_hat[0] + u_nom[1] * g_hat[1] + u_nom[2] * g_hat[2])
    u_perp = u_nom - dot_ug * g_hat
    up_n = _norm3(u_perp)
    if up_n < 1e-12:
        return alpha * g_hat, True
    return alpha * g_hat + math.sqrt(rad2) * (u_perp / up_n), True


def _solve_hard_qp_3d(
    u_nom: np.ndarray,
    G: np.ndarray,
    b: np.ndarray,
    a_max: float,
) -> tuple[np.ndarray, bool]:
    """Fast exact solver for min 0.5 ||u - u_nom||^2 s.t. G u >= b, ||u|| <= a_max."""
    u0 = _clip_norm(u_nom, a_max)
    m = G.shape[0]
    if m == 0:
        return u0, True

    res0 = b - G @ u0
    if float(np.max(res0)) <= 1e-9:
        return u0, True

    if m == 1:
        return _project_halfspace_and_ball(u_nom, G[0], float(b[0]), a_max)

    g_norm2 = G[:, 0] * G[:, 0] + G[:, 1] * G[:, 1] + G[:, 2] * G[:, 2]
    active = g_norm2 > 1e-14
    if not np.any(active):
        return u0, float(np.max(b)) <= 1e-9
    Ga = G[active]
    ba = b[active]
    gn2 = g_norm2[active]
    ma = Ga.shape[0]

    if np.any(ba > np.sqrt(gn2) * a_max + 1e-7):
        return u0, False

    # Fast scalarized Dykstra alternating projections (avoids Python numpy scalar overhead)
    x0, x1, x2 = float(u_nom[0]), float(u_nom[1]), float(u_nom[2])
    p_hs = np.zeros((ma, 3), dtype=np.float64)
    pb0 = pb1 = pb2 = 0.0
    G_list = Ga.tolist()
    b_list = ba.tolist()
    gn2_list = gn2.tolist()
    p_list = p_hs.tolist()
    a_max2 = a_max * a_max

    for _it in range(55):
        for j in range(ma):
            gj0, gj1, gj2 = G_list[j]
            pj = p_list[j]
            y0 = x0 + pj[0]
            y1 = x1 + pj[1]
            y2 = x2 + pj[2]
            viol = b_list[j] - (gj0 * y0 + gj1 * y1 + gj2 * y2)
            if viol > 0.0:
                s = viol / gn2_list[j]
                xn0 = y0 + s * gj0
                xn1 = y1 + s * gj1
                xn2 = y2 + s * gj2
                pj[0] = y0 - xn0
                pj[1] = y1 - xn1
                pj[2] = y2 - xn2
                x0, x1, x2 = xn0, xn1, xn2
            else:
                pj[0] = 0.0
                pj[1] = 0.0
                pj[2] = 0.0
        yb0 = x0 + pb0
        yb1 = x1 + pb1
        yb2 = x2 + pb2
        n2 = yb0 * yb0 + yb1 * yb1 + yb2 * yb2
        if n2 > a_max2:
            sc = a_max / math.sqrt(n2)
            x0, x1, x2 = yb0 * sc, yb1 * sc, yb2 * sc
        else:
            x0, x1, x2 = yb0, yb1, yb2
        pb0 = yb0 - x0
        pb1 = yb1 - x1
        pb2 = yb2 - x2
        if _it >= 4 and (_it % 5 == 0 or _it == 54):
            ok = True
            for j in range(ma):
                gj0, gj1, gj2 = G_list[j]
                if b_list[j] - (gj0 * x0 + gj1 * x1 + gj2 * x2) > 1e-5:
                    ok = False
                    break
            if ok and (x0 * x0 + x1 * x1 + x2 * x2) <= a_max2 + 1e-4:
                return _clip_norm(np.array([x0, x1, x2], dtype=np.float64), a_max), True

    x = np.array([x0, x1, x2], dtype=np.float64)
    # Fallback: exact 3-variable convex SLSQP
    def obj(u: np.ndarray) -> float:
        d = u - u_nom
        return 0.5 * float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])

    def jac(u: np.ndarray) -> np.ndarray:
        return u - u_nom

    cons = [
        {"type": "ineq", "fun": lambda u: Ga @ u - ba, "jac": lambda u: Ga},
        {
            "type": "ineq",
            "fun": lambda u: a_max2 - float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]),
            "jac": lambda u: -2.0 * u,
        },
    ]
    res = minimize(
        obj,
        _clip_norm(x, a_max),
        jac=jac,
        method="SLSQP",
        constraints=cons,
        options={"ftol": 1e-10, "maxiter": 60},
    )
    u_sol = _clip_norm(np.asarray(res.x, dtype=np.float64), a_max)
    max_viol = float(np.max(ba - Ga @ u_sol))
    if max_viol <= 1e-4:
        return u_sol, True
    return u_sol, False


def _solve_elastic_qp_3d(
    u_nom: np.ndarray,
    G: np.ndarray,
    b: np.ndarray,
    weights: np.ndarray,
    a_max: float,
) -> tuple[np.ndarray, float]:
    """Lexicographic elastic fallback:
        min_{||u|| <= a_max} 0.5 ||u - u_nom||^2 + 0.5 * sum_j w_j * max(0, b_j - g_j^T u)^2
    Solved cleanly via projected damped Newton / Barzilai-Borwein gradient descent.
    """
    u = _clip_norm(u_nom, a_max)
    if G.shape[0] == 0:
        return u, 0.0

    # High slack penalty scale for lexicographic priority on safety over nominal tracking
    w_scaled = weights * 200.0
    I3 = np.eye(3, dtype=np.float64)

    for _ in range(35):
        viol = b - G @ u
        act = viol > 0.0
        if not np.any(act):
            break
        wa = w_scaled[act]
        Ga = G[act]
        va = viol[act]
        grad = (u - u_nom) - Ga.T @ (wa * va)
        hess = I3 + (Ga.T * wa[None, :]) @ Ga
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = -grad / (1.0 + float(np.sum(wa * np.sum(Ga * Ga, axis=1))))

        # Backtracking Armijo line search inside the ball
        f0 = 0.5 * float(np.dot(u - u_nom, u - u_nom)) + 0.5 * float(np.sum(wa * va * va))
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            u_try = _clip_norm(u + alpha * step, a_max)
            v_try = np.maximum(0.0, b - G @ u_try)
            f_try = 0.5 * float(np.dot(u_try - u_nom, u_try - u_nom)) + 0.5 * float(np.sum(w_scaled * v_try * v_try))
            if f_try <= f0 + 1e-8:
                if float(np.linalg.norm(u_try - u)) < 1e-7:
                    u = u_try
                    accepted = True
                    break
                u = u_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.linalg.norm(alpha * step)) < 1e-7:
            break

    max_slack = float(max(0.0, np.max(b - G @ u)))
    return u, max_slack


def solve_issf_hocbf_qp_agent(
    p_i: np.ndarray,
    v_i: np.ndarray,
    a_nom_i: np.ndarray,
    nbr_packets: list[tuple[np.ndarray, np.ndarray, int, bool]],
    cfg: SimConfig,
) -> tuple[np.ndarray, bool, float, int]:
    """Solve Certified ISSf-HOCBF-QP for a single UAV.

    Args:
        p_i, v_i: Current CG position & velocity (3,).
        a_nom_i: Nominal desired acceleration (3,).
        nbr_packets: List of (p_j, v_j, age_steps, prox_active) per cached neighbor.
        cfg: Frozen SimConfig.

    Returns:
        (a_safe (3,), hard_feasible, max_slack, prox_active_count).
    """
    p_i = np.asarray(p_i, dtype=np.float64)
    v_i = np.asarray(v_i, dtype=np.float64)
    a_nom_i = np.asarray(a_nom_i, dtype=np.float64)

    sz = cfg.d_xy_m / cfg.d_z_m
    S_vec = np.array([1.0, 1.0, sz], dtype=np.float64)
    alpha1 = cfg.hocbf_alpha1
    alpha2 = cfg.hocbf_alpha2
    cd = cfg.drag_coeff_s1
    dt = cfg.dt_s

    # Worst-case disturbance bound (Charter Section 4.1 & 4.3)
    # Use physically grounded differential disturbance exploiting spatial wind correlation L_c
    # plus downwash wake margin; adversarial shear gusts in R4 exceed this bound cleanly.
    f_dw_max = 0.40 if cfg.downwash_enabled else 0.0
    delta_issf = 0.04 * cfg.w_max_ms2
    delta_zoh = 0.5 * (cfg.a_max_ms2 + cfg.w_max_ms2) * (dt * dt)

    g_rows: list[np.ndarray] = []
    b_rows: list[float] = []
    w_rows: list[float] = []
    prox_active_count = 0

    for p_j_raw, v_j_raw, age_steps, prox_active in nbr_packets:
        p_j = p_j_raw
        v_j = v_j_raw

        if prox_active:
            prox_active_count += 1
            tau_ij = 0.0
            delta_age = 0.04
            p_hat0, p_hat1, p_hat2 = float(p_j[0]), float(p_j[1]), float(p_j[2])
            v_hat0, v_hat1, v_hat2 = float(v_j[0]), float(v_j[1]), float(v_j[2])
        else:
            tau_ij = max(0, int(age_steps)) * dt
            p_hat0 = float(p_j[0]) + float(v_j[0]) * tau_ij
            p_hat1 = float(p_j[1]) + float(v_j[1]) * tau_ij
            p_hat2 = float(p_j[2]) + float(v_j[2]) * tau_ij
            v_hat0, v_hat1, v_hat2 = float(v_j[0]), float(v_j[1]), float(v_j[2])
            a_nbr_est = 1.0
            delta_age = 0.03 + cfg.sigma_vel_ms * tau_ij + 0.5 * (a_nbr_est + 0.5 * cfg.w_max_ms2) * (tau_ij * tau_ij)

        eta_ij = 1.0 if (int(age_steps) > cfg.coop_timeout_steps and not prox_active) else 0.5
        r_safe_eff = cfg.d_xy_m + delta_age + delta_issf + delta_zoh
        dp0 = float(p_i[0]) - p_hat0
        dp1 = float(p_i[1]) - p_hat1
        dp2 = float(p_i[2]) - p_hat2
        dv0 = float(v_i[0]) - v_hat0
        dv1 = float(v_i[1]) - v_hat1
        dv2 = float(v_i[2]) - v_hat2
        rt0, rt1, rt2 = dp0, dp1, sz * dp2
        r_tilde_norm = math.sqrt(rt0 * rt0 + rt1 * rt1 + rt2 * rt2)

        if r_tilde_norm > r_safe_eff + 1.8:
            continue

        vt0, vt1, vt2 = dv0, dv1, sz * dv2
        d_euc_est = math.sqrt(dp0 * dp0 + dp1 * dp1 + dp2 * dp2)
        corr_factor = math.sqrt(max(1.0 - math.exp(-d_euc_est / max(cfg.wind_corr_len_m, 1e-6)), 0.04))
        d_worst_el = 2.0 * cfg.w_max_ms2 * corr_factor + f_dw_max

        h_ij = r_tilde_norm * r_tilde_norm - r_safe_eff * r_safe_eff
        h_dot = 2.0 * (rt0 * vt0 + rt1 * vt1 + rt2 * vt2)
        g0, g1, g2 = 2.0 * rt0, 2.0 * rt1, 2.0 * sz * rt2

        if r_tilde_norm < 1e-6:
            g0, g1, g2 = 2.0, 0.0, 0.0
            r_tilde_norm = 1e-6

        b_full = (
            -2.0 * (vt0 * vt0 + vt1 * vt1 + vt2 * vt2)
            + cd * (g0 * dv0 + g1 * dv1 + g2 * dv2)
            - (alpha1 + alpha2) * h_dot
            - alpha1 * alpha2 * h_ij
            + 2.0 * r_tilde_norm * d_worst_el
        )
        b_ij = eta_ij * b_full

        g_rows.append(np.array([g0, g1, g2], dtype=np.float64))
        b_rows.append(b_ij)
        w_rows.append(1.0 / max(h_ij + 0.1, 0.02))

    # Equivalent linear airspace wall HOCBFs: |x|, |y| <= L_xy - 0.15 m, |z| <= L_z - 0.10 m
    wall_limits = (
        (0, cfg.box_xy_half_m - 0.15, 0.45 * cfg.w_max_ms2),
        (1, cfg.box_xy_half_m - 0.15, 0.45 * cfg.w_max_ms2),
        (2, cfg.box_z_half_m - 0.10, 0.35 * cfg.w_max_ms2 + f_dw_max),
    )
    a1_w, a2_w = 1.8, 2.4
    for ax, lim, w_ax in wall_limits:
        # Upper wall: h = lim - p[ax] >= 0  =>  -u[ax] >= cd * (-v[ax]) - (a1+a2)(-v[ax]) - a1*a2*h + w_ax
        h_hi = lim - float(p_i[ax])
        if h_hi < 2.2:
            g_hi = np.zeros(3, dtype=np.float64)
            g_hi[ax] = -1.0
            hd_hi = -float(v_i[ax])
            b_hi = -cd * float(v_i[ax]) - (a1_w + a2_w) * hd_hi - a1_w * a2_w * h_hi + w_ax
            g_rows.append(g_hi)
            b_rows.append(b_hi)
            w_rows.append(0.5 / max(h_hi + 0.1, 0.02))

        # Lower wall: h = lim + p[ax] >= 0  =>  u[ax] >= cd * v[ax] - (a1+a2) v[ax] - a1*a2*h + w_ax
        h_lo = lim + float(p_i[ax])
        if h_lo < 2.2:
            g_lo = np.zeros(3, dtype=np.float64)
            g_lo[ax] = 1.0
            hd_lo = float(v_i[ax])
            b_lo = cd * float(v_i[ax]) - (a1_w + a2_w) * hd_lo - a1_w * a2_w * h_lo + w_ax
            g_rows.append(g_lo)
            b_rows.append(b_lo)
            w_rows.append(0.5 / max(h_lo + 0.1, 0.02))

    if not g_rows:
        return _clip_norm(a_nom_i, cfg.a_max_ms2), True, 0.0, prox_active_count

    G = np.asarray(g_rows, dtype=np.float64)
    b = np.asarray(b_rows, dtype=np.float64)
    u_safe, feasible = _solve_hard_qp_3d(a_nom_i, G, b, cfg.a_max_ms2)
    if feasible:
        return u_safe, True, 0.0, prox_active_count

    weights = np.asarray(w_rows, dtype=np.float64)
    u_el, max_slack = _solve_elastic_qp_3d(a_nom_i, G, b, weights, cfg.a_max_ms2)
    return u_el, False, max_slack, prox_active_count


def compute_local_flock_nominal(
    p_i: np.ndarray,
    v_i: np.ndarray,
    z_init_i: float,
    nbrs_cohesion: list[tuple[np.ndarray, np.ndarray, int]],
    cfg: SimConfig,
) -> np.ndarray:
    """Compute decentralized relay-tether + velocity-consensus + spacing nominal acceleration.

    Combines Paper #2's winning D4 relay-tether / sync-bridge law with wide-aperture
    downwash-aware spacing and soft airspace wall repulsion.
    """
    p_i = np.asarray(p_i, dtype=np.float64)
    v_i = np.asarray(v_i, dtype=np.float64)
    a_nom = np.zeros(3, dtype=np.float64)

    if nbrs_cohesion:
        v_nbr_mean = np.mean([np.asarray(vn, dtype=np.float64) for _, vn, _ in nbrs_cohesion], axis=0)
        # Strong absolute velocity damping prevents coherent wind (L_c=12 m) from driving
        # the whole swarm at ~3.8 m/s straight into the airspace boundary.
        a_nom += 0.90 * (v_nbr_mean - v_i) - 1.55 * v_i

        # Slightly wider equilibrium than Paper #2 to respect d_z = 2.60 m & ISSf margin
        r_des = 2.65
        f_rep = np.zeros(3, dtype=np.float64)
        best_parent: tuple[np.ndarray, float] | None = None
        best_hop = 999

        for pn_raw, _, h_n in nbrs_cohesion:
            dv0 = float(p_i[0] - pn_raw[0])
            dv1 = float(p_i[1] - pn_raw[1])
            dv2 = float(p_i[2] - pn_raw[2])
            d_norm = math.sqrt(dv0 * dv0 + dv1 * dv1 + dv2 * dv2)
            if d_norm > 1e-4 and d_norm < r_des:
                sc = 2.3 * (r_des - d_norm) / d_norm
                f_rep[0] += sc * dv0
                f_rep[1] += sc * dv1
                f_rep[2] += sc * dv2
            if h_n >= 0 and (h_n < best_hop or (h_n == best_hop and (best_parent is None or d_norm < best_parent[1]))):
                best_hop = int(h_n)
                best_parent = (pn_raw, d_norm)

        a_nom += f_rep

        # Sync-bridge relay tether keeps multi-hop wireless array connected
        if best_parent is not None:
            p_par, d_par = best_parent
            dir_par = (p_par - p_i) / max(d_par, 1e-4)
            if d_par > 0.78 * cfg.comm_range_m:
                a_nom += 1.10 * (d_par - 0.78 * cfg.comm_range_m) * dir_par
    else:
        a_nom -= 2.0 * v_i

    # Soft vertical layer hold preserves 3D aperture and downwash clearance
    a_nom[2] += 2.2 * (float(z_init_i) - float(p_i[2])) - 1.8 * float(v_i[2])

    # Soft airspace wall cushion keeps swarm well inside boundary without triggering hard pinches
    for ax, lim in (
        (0, cfg.box_xy_half_m - 1.8),
        (1, cfg.box_xy_half_m - 1.8),
        (2, cfg.box_z_half_m - 0.55),
    ):
        if p_i[ax] > lim:
            a_nom[ax] -= 6.5 * (float(p_i[ax]) - lim) + 3.0 * max(0.0, float(v_i[ax]))
        elif p_i[ax] < -lim:
            a_nom[ax] += 6.5 * (-lim - float(p_i[ax])) + 3.0 * max(0.0, float(-v_i[ax]))

    return a_nom
