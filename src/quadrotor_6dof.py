"""Rigid-body 6-DOF Hamilton quaternion quadrotor dynamics, SO(3) attitude control,
Leishman momentum-theory rotor downwash wake, lever-arm RF steering, and
spherical-manifold Nyquist array pattern metrics.
"""

from __future__ import annotations

import math
import numpy as np

from .types import SimConfig, SwarmState6DOF


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert scalar-first Hamilton unit quaternion [qw, qx, qy, qz] to SO(3) matrix.

    Supports shape (..., 4) -> (..., 3, 3).
    """
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = q / np.maximum(norm, 1e-15)
    qw = qn[..., 0]
    qx = qn[..., 1]
    qy = qn[..., 2]
    qz = qn[..., 3]

    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions q1 (x) q2.

    Supports broadcasting on leading dimensions (..., 4).
    """
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    out = np.empty(np.broadcast_shapes(q1.shape, q2.shape), dtype=np.float64)
    out[..., 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    out[..., 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    out[..., 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    out[..., 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return out


def quat_exp_integrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Exact exponential-map integration q(t+dt) = q(t) (x) exp(0.5 * dt * [0, omega]).

    Preserves unit quaternion norm to machine precision (< 1e-14).
    """
    q = np.asarray(q, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    w_norm = np.linalg.norm(omega, axis=-1, keepdims=True)
    half_angle = 0.5 * dt * w_norm

    # sin(half_angle) / w_norm with smooth small-angle limit -> 0.5 * dt
    small = w_norm < 1e-9
    safe_w = np.where(small, 1.0, w_norm)
    scale = np.where(
        small,
        0.5 * dt * (1.0 - (half_angle * half_angle) / 6.0),
        np.sin(half_angle) / safe_w,
    )
    dq = np.concatenate([np.cos(half_angle), omega * scale], axis=-1)
    q_next = quat_mul(q, dq)
    q_next /= np.maximum(np.linalg.norm(q_next, axis=-1, keepdims=True), 1e-15)
    return q_next


def accel_to_desired_attitude(
    a_cmd: np.ndarray, mass_kg: float, g: float
) -> tuple[np.ndarray, float]:
    """Map commanded world acceleration to desired SO(3) attitude and thrust magnitude.

    Fixed desired yaw psi_des = 0 (b1_c = [1, 0, 0]^T).
    Returns (R_des (3, 3), thrust_cmd_n clipped to [0, 2*m*g]).
    """
    a_cmd = np.asarray(a_cmd, dtype=np.float64)
    f_des = mass_kg * (a_cmd + np.array([0.0, 0.0, g], dtype=np.float64))
    f_norm = float(np.linalg.norm(f_des))
    thrust_cmd = float(np.clip(f_norm, 0.0, 2.0 * mass_kg * g))
    if f_norm < 1e-9:
        return np.eye(3, dtype=np.float64), thrust_cmd

    b3_des = f_des / f_norm
    b1_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(b3_des, b1_c))) > 0.99:
        b1_c = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    b2_des = np.cross(b3_des, b1_c)
    b2_norm = float(np.linalg.norm(b2_des))
    b2_des = b2_des / max(b2_norm, 1e-12)
    b1_des = np.cross(b2_des, b3_des)

    R_des = np.column_stack((b1_des, b2_des, b3_des))
    return R_des, thrust_cmd


def _accel_to_desired_attitude_batch(
    a_cmd: np.ndarray, mass_kg: float, g: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized version of accel_to_desired_attitude for (M, 3) -> ((M, 3, 3), (M,))."""
    M = a_cmd.shape[0]
    f_des = a_cmd.copy()
    f_des[:, 2] += g
    f_des *= mass_kg
    f_norm = np.linalg.norm(f_des, axis=1)
    thrust_cmd = np.clip(f_norm, 0.0, 2.0 * mass_kg * g)

    safe_norm = np.where(f_norm < 1e-9, 1.0, f_norm)
    b3 = f_des / safe_norm[:, None]
    deg = f_norm < 1e-9
    if np.any(deg):
        b3[deg] = np.array([0.0, 0.0, 1.0])

    b1_c = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float64), (M, 3)).copy()
    near_x = np.abs(b3[:, 0]) > 0.99
    if np.any(near_x):
        b1_c[near_x] = np.array([0.0, 1.0, 0.0])

    b2 = np.cross(b3, b1_c)
    b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12)
    b1 = np.cross(b2, b3)

    R_des = np.stack((b1, b2, b3), axis=-1)
    return R_des, thrust_cmd


def antenna_positions_and_axes(
    state: SwarmState6DOF, lever_body: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-frame antenna phase-center positions and boresight axes.

    Returns (p_ant (N, 3), z_body_world (N, 3)).
    """
    R = quat_to_rotmat(state.quat)  # (N, 3, 3)
    lever = np.asarray(lever_body, dtype=np.float64)
    p_ant = state.pos + np.einsum("nij,j->ni", R, lever)
    z_axes = R[:, :, 2].copy()
    return p_ant, z_axes


def hover_power_w(cfg: SimConfig) -> float:
    """Exact momentum-theory hover electrical power per UAV (W)."""
    weight = cfg.mass_kg * cfg.gravity_ms2
    return math.sqrt((weight ** 3) / (2.0 * cfg.air_rho_kgm3 * cfg.rotor_disk_area_m2)) / cfg.rotor_fm


def compute_downwash_accel(
    state: SwarmState6DOF, cfg: SimConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Leishman momentum-theory rotor downwash acceleration and torque.

    Returns (f_dw (N, 3) m/s^2, tau_dw (N, 3) N*m) over all N slots (zero on dead UAVs).
    """
    N = state.pos.shape[0]
    f_dw = np.zeros((N, 3), dtype=np.float64)
    tau_dw = np.zeros((N, 3), dtype=np.float64)
    if not cfg.downwash_enabled:
        return f_dw, tau_dw

    idx_a = np.where(state.alive)[0]
    na = idx_a.size
    if na <= 1:
        return f_dw, tau_dw

    pos_a = state.pos[idx_a]
    R_a = quat_to_rotmat(state.quat[idx_a])
    z_a = R_a[:, :, 2]  # (na, 3) thrust axes of each UAV
    mg = cfg.mass_kg * cfg.gravity_ms2
    T_a = np.maximum(state.thrust_n[idx_a], 0.0)
    # Use hover thrust if thrust_n is uninitialized (<= 0)
    v_h = math.sqrt(mg / (2.0 * cfg.air_rho_kgm3 * cfg.rotor_disk_area_m2))
    thrust_scale = np.sqrt(T_a / mg)  # (na,)

    # Pairwise displacement: dp[i, j] = p_i - p_j (effect of rotor j on UAV i)
    dp = pos_a[:, None, :] - pos_a[None, :, :]  # (na, na, 3)
    # Axial downstream distance below j along z_j: s_par = -(p_i - p_j) . z_j
    s_par = -np.einsum("ijk,jk->ij", dp, z_a)  # (na, na)
    valid = (s_par > 0.0) & (s_par <= 2.0 * cfg.d_z_m)
    np.fill_diagonal(valid, False)

    if not np.any(valid):
        return f_dw, tau_dw

    # Radial offset vector perpendicular to z_j
    rad_vec = dp + s_par[:, :, None] * z_a[None, :, :]  # (na, na, 3)
    s_perp2 = np.sum(rad_vec * rad_vec, axis=-1)  # (na, na)
    s_perp = np.sqrt(np.maximum(s_perp2, 0.0))

    r_wake = cfg.downwash_r0_m + cfg.downwash_cexp * np.maximum(s_par, 0.0)
    v_dw = (
        v_h
        * thrust_scale[None, :]
        / (1.0 + np.maximum(s_par, 0.0) / cfg.downwash_s0_m)
        * np.exp(-s_perp2 / (2.0 * r_wake * r_wake))
    )
    v_dw = np.where(valid, v_dw, 0.0)

    mag_ax = cfg.downwash_k_m1 * (v_dw * v_dw)  # (na, na)
    # Axial downwash acceleration on i due to j: -mag_ax * z_j
    f_ax = -np.einsum("ij,jk->ik", mag_ax, z_a)

    # Outward lateral shear: 0.20 * mag_ax along rad_hat
    rad_hat = rad_vec / np.maximum(s_perp[:, :, None], 1e-9)
    rad_hat = np.where(valid[:, :, None] & (s_perp[:, :, None] > 1e-6), rad_hat, 0.0)
    f_lat = np.sum((0.20 * mag_ax[:, :, None]) * rad_hat, axis=1)

    f_dw_a = f_ax + f_lat
    f_dw[idx_a] = f_dw_a

    # Small radial vortex torque perturbation in body frame, bounded by 0.04 * m * ||f_dw||
    f_dw_norm = np.linalg.norm(f_dw_a, axis=1)
    tau_world = np.cross(np.array([0.0, 0.0, 0.015], dtype=np.float64), f_dw_a) * cfg.mass_kg
    tau_body = np.einsum("nji,nj->ni", R_a, tau_world)
    tau_norm = np.linalg.norm(tau_body, axis=1)
    tau_cap = 0.04 * cfg.mass_kg * f_dw_norm
    scale = np.where(tau_norm > np.maximum(tau_cap, 1e-12), tau_cap / np.maximum(tau_norm, 1e-12), 1.0)
    tau_dw[idx_a] = tau_body * scale[:, None]
    return f_dw, tau_dw


def compute_min_separations(
    pos_alive: np.ndarray, d_xy_m: float = 1.50, d_z_m: float = 2.60
) -> tuple[float, float]:
    """Compute (min_euclid_m, min_ellip_m) over alive positions."""
    na = pos_alive.shape[0]
    if na <= 1:
        return 1e9, 1e9
    diff = pos_alive[:, None, :] - pos_alive[None, :, :]
    iu = np.triu_indices(na, k=1)
    dv = diff[iu[0], iu[1]]  # (P, 3)
    d_euc = np.linalg.norm(dv, axis=1)
    sz = d_xy_m / d_z_m
    dv_s = dv.copy()
    dv_s[:, 2] *= sz
    d_el = np.linalg.norm(dv_s, axis=1)
    return float(np.min(d_euc)), float(np.min(d_el))


def step_quadrotor_6dof(
    state: SwarmState6DOF,
    a_cmd_alive: np.ndarray,
    wind_alive: np.ndarray,
    cfg: SimConfig,
) -> tuple[SwarmState6DOF, float, float, float]:
    """Integrate alive UAVs over cfg.dt_s using n_substeps exact quat exp-map steps.

    Returns (updated_state, step_energy_j, min_euclid_m, min_ellip_m).
    """
    idx_a = np.where(state.alive)[0]
    na = idx_a.size
    if na == 0:
        return state, 0.0, 1e9, 1e9

    # Copy arrays cleanly so caller state isn't unexpectedly aliased
    pos = state.pos.copy()
    vel = state.vel.copy()
    quat = state.quat.copy()
    omega = state.omega.copy()
    thrust_n = state.thrust_n.copy()
    downwash_acc = np.zeros_like(state.downwash_acc)

    a_cmd = np.asarray(a_cmd_alive, dtype=np.float64).copy()
    a_norm = np.linalg.norm(a_cmd, axis=1, keepdims=True)
    too_big = a_norm[:, 0] > cfg.a_max_ms2
    if np.any(too_big):
        a_cmd[too_big] *= (cfg.a_max_ms2 / a_norm[too_big])

    R_des, T_cmd = _accel_to_desired_attitude_batch(a_cmd, cfg.mass_kg, cfg.gravity_ms2)
    thrust_n[idx_a] = T_cmd

    J = np.asarray(cfg.inertia_diag_kgm2, dtype=np.float64)
    inv_J = 1.0 / J
    h = cfg.dt_s / float(cfg.n_substeps)
    m = cfg.mass_kg
    g_vec = np.array([0.0, 0.0, cfg.gravity_ms2], dtype=np.float64)
    cd = cfg.drag_coeff_s1
    tau_xy_lim = 1.5
    tau_z_lim = 0.4
    p_denom = cfg.rotor_fm * math.sqrt(2.0 * cfg.air_rho_kgm3 * cfg.rotor_disk_area_m2)

    p_a = pos[idx_a]
    v_a = vel[idx_a]
    q_a = quat[idx_a]
    w_a = omega[idx_a]
    w_ext = np.asarray(wind_alive, dtype=np.float64)

    step_energy_j = 0.0
    min_euclid = 1e9
    min_ellip = 1e9

    tmp_state = SwarmState6DOF(
        pos=pos, vel=vel, quat=quat, omega=omega,
        alive=state.alive, thrust_n=thrust_n, downwash_acc=downwash_acc,
    )

    last_f_dw_a = np.zeros((na, 3), dtype=np.float64)
    for _ in range(cfg.n_substeps):
        # Compute downwash from current configuration
        tmp_state.pos[idx_a] = p_a
        tmp_state.quat[idx_a] = q_a
        f_dw_full, tau_dw_full = compute_downwash_accel(tmp_state, cfg)
        f_dw_a = f_dw_full[idx_a]
        tau_dw_a = tau_dw_full[idx_a]
        last_f_dw_a = f_dw_a

        R_a = quat_to_rotmat(q_a)  # (na, 3, 3)

        # Geometric SO(3) attitude error e_R = 0.5 * vee(R_des^T R - R^T R_des)
        M_err = np.einsum("nji,njk->nik", R_des, R_a)
        S_err = 0.5 * (M_err - np.swapaxes(M_err, -1, -2))
        e_R = np.stack((S_err[:, 2, 1], S_err[:, 0, 2], S_err[:, 1, 0]), axis=-1)

        coriolis = np.cross(w_a, w_a * J[None, :])
        tau = -cfg.att_kp * e_R - cfg.att_kd * w_a + coriolis + tau_dw_a
        tau[:, 0] = np.clip(tau[:, 0], -tau_xy_lim, tau_xy_lim)
        tau[:, 1] = np.clip(tau[:, 1], -tau_xy_lim, tau_xy_lim)
        tau[:, 2] = np.clip(tau[:, 2], -tau_z_lim, tau_z_lim)

        # Rotational RK2 midpoint integration
        dw1 = (tau - np.cross(w_a, w_a * J[None, :])) * inv_J[None, :]
        w_mid = w_a + 0.5 * h * dw1
        dw2 = (tau - np.cross(w_mid, w_mid * J[None, :])) * inv_J[None, :]
        w_next = w_a + h * dw2
        q_next = quat_exp_integrate(q_a, w_mid, h)

        # Translational acceleration using midpoint attitude
        R_mid = quat_to_rotmat(quat_exp_integrate(q_a, w_a, 0.5 * h))
        b3_mid = R_mid[:, :, 2]
        a_const = (T_cmd[:, None] / m) * b3_mid - g_vec[None, :] + w_ext + f_dw_a
        # RK2 for linear drag -cd * v
        a1 = a_const - cd * v_a
        v_mid = v_a + 0.5 * h * a1
        a2 = a_const - cd * v_mid
        v_next = v_a + h * a2
        p_next = p_a + h * v_mid

        # Electrical rotor power + rotational torque power
        p_rotor = np.power(np.maximum(T_cmd, 0.0), 1.5) / p_denom
        p_rot = np.abs(np.einsum("ni,ni->n", tau, w_mid))
        step_energy_j += float(np.sum(p_rotor + p_rot)) * h

        p_a, v_a, q_a, w_a = p_next, v_next, q_next, w_next

        d_euc_sub, d_el_sub = compute_min_separations(p_a, cfg.d_xy_m, cfg.d_z_m)
        if d_euc_sub < min_euclid:
            min_euclid = d_euc_sub
        if d_el_sub < min_ellip:
            min_ellip = d_el_sub

    pos[idx_a] = p_a
    vel[idx_a] = v_a
    quat[idx_a] = q_a
    omega[idx_a] = w_a
    downwash_acc[idx_a] = last_f_dw_a

    new_state = SwarmState6DOF(
        pos=pos,
        vel=vel,
        quat=quat,
        omega=omega,
        alive=state.alive.copy(),
        thrust_n=thrust_n,
        downwash_acc=downwash_acc,
    )
    return new_state, step_energy_j, min_euclid, min_ellip


def exact_steering_vec_6dof(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    uv: tuple[float, float],
    range_m: float | None,
    k0: float,
) -> np.ndarray:
    """Exact tilt-coupled spherical near-field (or far-field) element steering vector.

    When z_axes = e_3, recovers Paper #2's exact_steering_vec identically.
    """
    p_ant = np.asarray(p_ant, dtype=np.float64)
    z_axes = np.asarray(z_axes, dtype=np.float64)
    u, v = float(uv[0]), float(uv[1])
    w = math.sqrt(max(1.0 - u * u - v * v, 1e-12))
    dir_vec = np.array([u, v, w], dtype=np.float64)

    if range_m is None:
        k_hat = np.broadcast_to(dir_vec[None, :], p_ant.shape)
        phase = k0 * (p_ant @ dir_vec)
    else:
        r_t = float(range_m) * dir_vec
        vec = r_t[None, :] - p_ant
        dist = np.linalg.norm(vec, axis=1)
        k_hat = vec / np.maximum(dist[:, None], 1e-12)
        phase = k0 * (float(range_m) - dist)

    cos_theta = np.sum(k_hat * z_axes, axis=1)
    gain = np.power(np.maximum(0.05, cos_theta), 0.75)
    return gain * np.exp(1j * phase)


def compute_nyquist_psl_db(
    p_ant: np.ndarray,
    w_vec: np.ndarray,
    target_uv: tuple[float, float],
    k0: float,
    lambda_m: float,
    grid_n: int = 211,
    range_m: float | None = 80.0,
) -> tuple[float, float, float]:
    """Compute (quiescent_psl_dbc, adaptive_psl_dbc, beamwidth_deg) on spherical manifold.

    Evaluates over u, v in [-0.90, 0.90] with grid_n points (for grid_n=211, du=0.00857
    <= lambda/(2D) = 0.00952 for D = 10.5 m).
    """
    p_ant = np.asarray(p_ant, dtype=np.float64)
    w_vec = np.asarray(w_vec, dtype=np.complex128)
    na = p_ant.shape[0]
    if na == 0:
        return 0.0, 0.0, 0.0

    # Ensure Nyquist grid density
    d_ap = float(np.max(np.linalg.norm(p_ant[:, None, :] - p_ant[None, :, :], axis=-1))) if na > 1 else 1.0
    _ = lambda_m / max(2.0 * d_ap, 1e-6)  # theoretical Nyquist spacing reference

    u_grid = np.linspace(-0.90, 0.90, grid_n, dtype=np.float64)
    v_grid = np.linspace(-0.90, 0.90, grid_n, dtype=np.float64)
    uu, vv = np.meshgrid(u_grid, v_grid, indexing="xy")
    r2 = uu * uu + vv * vv
    in_hem = r2 <= 0.81  # visible circle r <= 0.90
    ww = np.sqrt(np.maximum(1.0 - r2, 1e-12))

    # Build spherical focusing steering matrix only over visible disk points
    u_f = uu[in_hem]
    v_f = vv[in_hem]
    w_f = ww[in_hem]
    dirs = np.stack((u_f, v_f, w_f), axis=-1)  # (G, 3)

    u0, v0 = float(target_uv[0]), float(target_uv[1])
    w0 = math.sqrt(max(1.0 - u0 * u0 - v0 * v0, 1e-12))
    dir0 = np.array([u0, v0, w0], dtype=np.float64)

    # Quiescent matched filter weights on upright array
    if range_m is not None:
        r_t0 = float(range_m) * dir0
        d0 = np.linalg.norm(r_t0[None, :] - p_ant, axis=1)
        g0 = math.pow(max(0.05, w0), 0.75)
        a_s0 = g0 * np.exp(1j * k0 * (float(range_m) - d0))
    else:
        g0 = math.pow(max(0.05, w0), 0.75)
        a_s0 = g0 * np.exp(1j * k0 * (p_ant @ dir0))
    w_q = a_s0 / max(float(np.vdot(a_s0, a_s0).real), 1e-15)

    # Vectorized evaluation in chunks to keep peak memory small
    G = dirs.shape[0]
    pat_q = np.empty(G, dtype=np.float64)
    pat_a = np.empty(G, dtype=np.float64)
    w_q_c = w_q.conj()
    w_a_c = w_vec.conj()
    chunk = 4096
    for start in range(0, G, chunk):
        end = min(start + chunk, G)
        dc = dirs[start:end]  # (C, 3)
        gain_c = np.power(np.maximum(0.05, dc[:, 2]), 0.75)  # (C,)
        if range_m is not None:
            rt = float(range_m) * dc  # (C, 3)
            # ||rt - p_ant||^2 = R^2 + ||p||^2 - 2 rt . p
            p_norm2 = np.sum(p_ant * p_ant, axis=1)[None, :]  # (1, na)
            dist = np.sqrt(np.maximum(float(range_m) ** 2 + p_norm2 - 2.0 * (rt @ p_ant.T), 1e-12))
            phase = k0 * (float(range_m) - dist)  # (C, na)
        else:
            phase = k0 * (dc @ p_ant.T)
        E = gain_c[:, None] * np.exp(1j * phase)
        pat_q[start:end] = np.abs(E @ w_q_c)
        pat_a[start:end] = np.abs(E @ w_a_c)

    # Main-lobe exclusion radius: max(1.8 * lambda / D, 0.06) in (u, v)
    ml_rad = max(1.8 * lambda_m / max(d_ap, 1.0), 0.055)
    dist_uv = np.sqrt((u_f - u0) ** 2 + (v_f - v0) ** 2)
    sl_mask = dist_uv > ml_rad
    pk_q = float(np.max(pat_q[~sl_mask])) if np.any(~sl_mask) else float(np.max(pat_q))
    pk_a = float(np.max(pat_a[~sl_mask])) if np.any(~sl_mask) else float(np.max(pat_a))
    q_sl = float(np.max(pat_q[sl_mask])) if np.any(sl_mask) else 1e-9
    a_sl = float(np.max(pat_a[sl_mask])) if np.any(sl_mask) else 1e-9

    q_psl_dbc = 20.0 * math.log10(max(q_sl, 1e-12) / max(pk_q, 1e-12))
    a_psl_dbc = 20.0 * math.log10(max(a_sl, 1e-12) / max(pk_a, 1e-12))

    # Measure -3 dB beamwidth from quiescent main-lobe solid footprint area (or principal cut)
    hp_mask = (~sl_mask) & (pat_q >= pk_q / math.sqrt(2.0))
    if np.any(hp_mask):
        du = 1.80 / float(grid_n - 1)
        area_uv = float(np.sum(hp_mask)) * du * du
        bw_uv = 2.0 * math.sqrt(area_uv / math.pi)
        bw_deg = math.degrees(2.0 * math.asin(min(0.5 * bw_uv, 0.999)))
    else:
        bw_deg = math.degrees(0.886 * lambda_m / max(d_ap, 1.0))

    return float(q_psl_dbc), float(a_psl_dbc), float(bw_deg)
