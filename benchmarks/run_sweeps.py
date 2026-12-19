#!/usr/bin/env python3
"""Project B Reproducible Benchmark Suite:
  Phase 1: Paired Multi-Regime Monte Carlo (4 regimes x n=30 seeds x 5 methods = 600 rollouts)
           + Distributed Solver Convergence & Bandwidth Ablation
           (cheb_gossip, push_sum_gossip, dual_admm at K=5,10,20,40,80,120 on R1, R2, R4-part)
  Phase 2: STRICTLY SERIAL Timing (3 warm-up + 5 timed rollouts/method, no tracemalloc)
           and separate tracemalloc peak memory profiler on R2_bursty_wind_downwash
  Phase 3: Concrete Visual Spot-Check Traces & 2D Spherical-Manifold Radiation Patterns
           (seed=12000 across all 4 regimes + R2 seed=12002 Paper #2 collision vs ISSf safe)

Outputs:
  results/metrics.json
  results/spotchecks.json
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS before importing numpy/scipy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import dataclasses
import datetime
import json
import math
import multiprocessing as mp
import platform
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.admm_beamformer import solve_consensus_admm_mvdr
from src.comm_channel import (
    build_lossy_graph_and_sync_tree,
    make_isotropic_3d_template,
    sample_lca_clock_phases,
    step_spatial_wind_cholesky,
    update_gilbert_elliott,
)
from src.quadrotor_6dof import (
    antenna_positions_and_axes,
    exact_steering_vec_6dof,
    quat_to_rotmat,
    step_quadrotor_6dof,
)
from src.runner import (
    DOA_NOISE_UV,
    _compute_oracle_mvdr_weights,
    _doa_predict_quad,
    _eval_sinr_db,
    _resolve_method,
    make_regime_config,
    run_rollout,
)
from src.types import RegimeId, RolloutResult, SimConfig, SwarmState6DOF

# ---------------------------------------------------------------------------
# Frozen Benchmark Specification
# ---------------------------------------------------------------------------
REGIMES: tuple[RegimeId, ...] = (
    "R1_nominal_connected",
    "R2_bursty_wind_downwash",
    "R3_extreme_blackout_attrition",
    "R4_adversarial_gust_partition",
)

METHODS: tuple[str, ...] = (
    "proposed_admm_issf",
    "CentralizedOracleMVDR",
    "Paper2NonISSfHOCBF",
    "LocalDiagonalBeamformer",
    "StaticMatchedFilter",
)

SEEDS: list[int] = [12000 + i for i in range(30)]
ABLATION_SEEDS: list[int] = [12000 + i for i in range(5)]
ABLATION_MODES: tuple[str, ...] = ("cheb_gossip", "push_sum_gossip", "dual_admm")
ABLATION_ROUNDS: list[int] = [5, 10, 20, 40, 80, 120]

SPOTCHECK_CASES: list[tuple[RegimeId, int, str]] = [
    ("R1_nominal_connected", 12000, "nominal_connected_seed12000"),
    ("R2_bursty_wind_downwash", 12000, "bursty_wind_downwash_seed12000"),
    ("R2_bursty_wind_downwash", 12002, "bursty_collision_contrast_seed12002"),
    ("R3_extreme_blackout_attrition", 12000, "extreme_blackout_attrition_seed12000"),
    ("R4_adversarial_gust_partition", 12000, "adversarial_gust_partition_seed12000"),
]

PATTERN_GRID_N = 121
MAX_WORKERS = 8


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------
def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial CI returned in percent [0, 100]."""
    if n <= 0:
        return 0.0, 0.0
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return 100.0 * lo, 100.0 * hi


def exact_mcnemar_p(safe_a: np.ndarray, safe_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test for paired binary safety outcomes."""
    a = np.asarray(safe_a, dtype=bool)
    b = np.asarray(safe_b, dtype=bool)
    n_a_only = int(np.sum(a & ~b))
    n_b_only = int(np.sum(~a & b))
    m = n_a_only + n_b_only
    if m == 0:
        pval = 1.0
    else:
        pval = float(stats.binomtest(min(n_a_only, n_b_only), m, 0.5, alternative="two-sided").pvalue)
    return {
        "p_value": pval,
        "a_safe_b_fail": n_a_only,
        "a_fail_b_safe": n_b_only,
        "discordant_pairs": m,
    }


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test on x - y."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.all(np.abs(diff) <= 1e-15):
        return {"p_value": 1.0, "statistic": 0.0, "median_diff": 0.0, "mean_diff": 0.0}
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    pval = float(res.pvalue)
    stat_val = float(res.statistic)
    if not math.isfinite(pval):
        pval = 1.0
    if not math.isfinite(stat_val):
        stat_val = 0.0
    return {
        "p_value": pval,
        "statistic": stat_val,
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving dictionary keys."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(items):
        candidate = min(1.0, (m - idx) * float(p_raw))
        running_max = max(running_max, candidate)
        adj[name] = float(running_max)
    return adj


def mean_ci95(values: np.ndarray) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    m = float(np.mean(arr))
    if n < 2:
        return [m, m]
    sd = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd / math.sqrt(n)
    return [m - half, m + half]


def get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out else "uncommitted_working_tree"
    except Exception:
        return "uncommitted_working_tree"


def assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_all_finite(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Multiprocessing Worker (Phase 1 ONLY)
# ---------------------------------------------------------------------------
def _worker_rollout(task: tuple[str, RegimeId, int]) -> dict[str, Any]:
    method, regime_id, seed = task
    res: RolloutResult = run_rollout(method=method, regime_id=regime_id, seed=seed, keep_telemetry=False)
    return {
        "method": res.method,
        "regime_id": res.regime_id,
        "seed": res.seed,
        "sinr_post_mean_db": res.sinr_post_mean_db,
        "sinr_post_p10_db": res.sinr_post_p10_db,
        "sinr_vs_oracle_gap_db": res.sinr_vs_oracle_gap_db,
        "min_euclid_m": res.min_euclid_m,
        "min_ellip_m": res.min_ellip_m,
        "safe_euclid": res.safe_euclid,
        "safe_ellip": res.safe_ellip,
        "qp_infeasible_total": res.qp_infeasible_total,
        "prox_activations_total": res.prox_activations_total,
        "sync_conn_pct": res.sync_conn_pct,
        "avg_max_hop": res.avg_max_hop,
        "max_quat_norm_err": res.max_quat_norm_err,
        "rotor_energy_kj": res.rotor_energy_kj,
        "maneuver_effort": res.maneuver_effort,
        "nyquist_q_psl_dbc": res.nyquist_q_psl_dbc,
        "nyquist_a_psl_dbc": res.nyquist_a_psl_dbc,
        "beamwidth_deg": res.beamwidth_deg,
        "aperture_d_m": res.aperture_d_m,
        "mean_bytes_per_step": res.mean_bytes_per_step,
        "mean_ctrl_ms": res.mean_ctrl_ms,
        "mean_bf_ms": res.mean_bf_ms,
    }


# ---------------------------------------------------------------------------
# Deterministic Replay Helper (for Solver Ablation Snapshot & Spot-Checks)
# ---------------------------------------------------------------------------
def _compute_2d_pattern_db(
    p_ant: np.ndarray,
    z_axes: np.ndarray,
    w_vec: np.ndarray,
    target_uv: tuple[float, float],
    k0: float,
    range_m: float,
    grid_n: int = PATTERN_GRID_N,
) -> dict[str, Any]:
    """Compute 2D spherical-manifold R=80m radiation pattern on (u, v) in [-0.9, 0.9]."""
    u_vec = np.linspace(-0.90, 0.90, grid_n, dtype=np.float64)
    v_vec = np.linspace(-0.90, 0.90, grid_n, dtype=np.float64)
    uu, vv = np.meshgrid(u_vec, v_vec, indexing="xy")
    r2 = uu * uu + vv * vv
    in_hem = r2 <= 0.81
    ww = np.sqrt(np.maximum(1.0 - r2, 1e-12))

    u_f = uu[in_hem]
    v_f = vv[in_hem]
    w_f = ww[in_hem]
    dirs = np.stack((u_f, v_f, w_f), axis=-1)  # (G, 3)

    # Exact spherical near-field focusing manifold at target range_m
    r_pts = float(range_m) * dirs  # (G, 3)
    # Chunk to keep memory tiny
    g_tot = dirs.shape[0]
    af_pow = np.empty(g_tot, dtype=np.float64)
    chunk = 1024
    w_conj = w_vec.conj()
    for start in range(0, g_tot, chunk):
        end = min(start + chunk, g_tot)
        vec = r_pts[start:end, None, :] - p_ant[None, :, :]  # (C, Na, 3)
        dist = np.linalg.norm(vec, axis=-1)  # (C, Na)
        k_hat = vec / np.maximum(dist[:, :, None], 1e-12)
        cos_theta = np.sum(k_hat * z_axes[None, :, :], axis=-1)
        gain = np.power(np.maximum(0.05, cos_theta), 0.75)
        phase = k0 * (float(range_m) - dist)
        A = gain * np.exp(1j * phase)  # (C, Na)
        af = A @ w_conj
        af_pow[start:end] = np.abs(af) ** 2

    peak_pow = float(np.max(af_pow))
    if peak_pow <= 1e-30:
        peak_pow = 1e-30
    power_db_flat = 10.0 * np.log10(np.maximum(af_pow / peak_pow, 1e-12))
    # Estimate noise floor robustly from visible hemisphere percentiles
    p10 = float(np.percentile(power_db_flat, 10))
    p25 = float(np.percentile(power_db_flat, 25))
    p50 = float(np.percentile(power_db_flat, 50))
    p999 = float(np.percentile(power_db_flat, 99.9))

    grid_db: list[list[float | None]] = [[None for _ in range(grid_n)] for _ in range(grid_n)]
    rows, cols = np.where(in_hem)
    for idx_pt in range(g_tot):
        grid_db[int(rows[idx_pt])][int(cols[idx_pt])] = round(float(power_db_flat[idx_pt]), 2)

    return {
        "u": [round(float(x), 4) for x in u_vec],
        "v": [round(float(x), 4) for x in v_vec],
        "power_db": grid_db,
        "units": "dB rel. peak",
        "range_m": float(range_m),
        "grid_n": int(grid_n),
        "du": round(float(u_vec[1] - u_vec[0]), 5),
        "peak_power_lin": peak_pow,
        "stats_db": {
            "p10": round(p10, 2),
            "p25": round(p25, 2),
            "median": round(p50, 2),
            "p999": round(p999, 2),
            "max": 0.0,
            "recommended_zmin": round(p10 - 4.0, 2),
            "recommended_zmax": 0.0,
        },
        "target_uv": [round(float(target_uv[0]), 4), round(float(target_uv[1]), 4)],
    }


def _replay_rollout_detailed(
    method: str,
    regime_id: RegimeId,
    seed: int,
    snapshot_step: int | None = None,
    compute_pattern: bool = False,
) -> dict[str, Any]:
    """Mirror src/runner.py verbatim to capture full 120-step time series,
    step-aligned oracle SINR, final 3D poses/attitudes/attrition mask,
    and optional solver-ablation snapshot / 2D radiation pattern."""
    cfg = make_regime_config(regime_id)
    ctrl_obj, bf_obj = _resolve_method(method, cfg, None, None)

    ss = np.random.SeedSequence(seed)
    ss_flight, ss_rf, ss_comms = ss.spawn(3)
    rng_flight = np.random.default_rng(ss_flight)
    rng_rf = np.random.default_rng(ss_rf)
    rng_comms = np.random.default_rng(ss_comms)

    N = cfg.n_drones
    lambda_m = cfg.c0_ms / cfg.f0_hz
    k0 = 2.0 * math.pi / lambda_m

    pos_init = make_isotropic_3d_template(
        N, radius_xy=4.5, z_half=1.85, d_xy=cfg.d_xy_m, d_z=cfg.d_z_m, seed=int(rng_flight.integers(0, 1_000_000))
    )
    anchor_idx = int(rng_flight.integers(0, N))
    d_anchor = np.linalg.norm(pos_init - pos_init[anchor_idx][None, :], axis=1)
    drop_ids = np.argsort(d_anchor)[: cfg.n_drop]

    quat_init = np.zeros((N, 4), dtype=np.float64)
    quat_init[:, 0] = 1.0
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

    target_uv = (float(rng_rf.uniform(-0.18, 0.18)), float(rng_rf.uniform(-0.18, 0.18)))
    jam_base = [
        (0.38 + float(rng_rf.uniform(-0.05, 0.05)), 0.28 + float(rng_rf.uniform(-0.05, 0.05))),
        (-0.40 + float(rng_rf.uniform(-0.05, 0.05)), 0.25 + float(rng_rf.uniform(-0.05, 0.05))),
        (0.05 + float(rng_rf.uniform(-0.05, 0.05)), -0.45 + float(rng_rf.uniform(-0.05, 0.05))),
    ][: cfg.n_jammers]
    jam_omega = [float(rng_rf.uniform(0.55, 0.95)) for _ in range(cfg.n_jammers)]
    jam_phase = [float(rng_rf.uniform(0.0, 2.0 * math.pi)) for _ in range(cfg.n_jammers)]
    doa_hist: list[list[tuple[float, float]]] = [[] for _ in range(cfg.n_jammers)]

    ge_bad = np.zeros((N, N), dtype=bool)
    wind_state = np.zeros((N, 3), dtype=np.float64)
    local_cache: list[dict[int, tuple[np.ndarray, np.ndarray, int, int]]] = [{} for _ in range(N)]
    prev_pos_noisy = pos_init.copy()
    prev_vel_noisy = np.zeros((N, 3), dtype=np.float64)
    prev_hops_global = np.zeros(N, dtype=np.int32)
    prev_alive = np.ones(N, dtype=bool)

    ts_data: dict[str, list[Any]] = {
        "step": [],
        "t_s": [],
        "sinr_db": [],
        "sinr_oracle_db": [],
        "d_min_euclid": [],
        "d_min_ellip": [],
        "qp_infeas": [],
        "prox_count": [],
        "sync_conn_frac": [],
        "graph_lambda2": [],
        "max_tilt_deg": [],
        "max_quat_err": [],
        "max_downwash_ms2": [],
        "max_wind_ms2": [],
        "rotor_power_w": [],
        "bytes_exchanged": [],
        "consensus_residual": [],
    }
    captured_snapshot: dict[str, Any] | None = None
    pattern_2d: dict[str, Any] | None = None
    pattern_jam_uvs: list[list[float]] = []

    for step in range(cfg.n_steps):
        t_s = step * cfg.dt_s
        if step == cfg.attrit_step and cfg.n_drop > 0:
            state.alive[drop_ids] = False

        idx_a = np.where(state.alive)[0]
        na = idx_a.size
        p_a = state.pos[idx_a]
        v_a = state.vel[idx_a]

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

        ge_bad = update_gilbert_elliott(ge_bad, cfg.packet_drop_prob, cfg.ge_p_gb, cfg.directed_loss, rng_comms)
        ge_alive = ge_bad[np.ix_(idx_a, idx_a)]
        adj_lossy, hops_a, parent_a, _root, lambda2 = build_lossy_graph_and_sync_tree(p_a, ge_alive, cfg, step)

        for li, ui in enumerate(idx_a):
            ui_i = int(ui)
            stale = [uj for uj, (_, _, ls, _) in local_cache[ui_i].items() if (step - ls) > cfg.safety_cache_ttl_steps]
            for uj in stale:
                del local_cache[ui_i][uj]
            for lj, uj in enumerate(idx_a):
                uj_i = int(uj)
                if li != lj and adj_lossy[lj, li] and prev_alive[uj_i]:
                    local_cache[ui_i][uj_i] = (
                        prev_pos_noisy[uj_i].copy(),
                        prev_vel_noisy[uj_i].copy(),
                        step - 1,
                        int(prev_hops_global[uj_i]),
                    )

        dists_a = np.linalg.norm(p_a[:, None, :] - p_a[None, :, :], axis=-1)
        prox_p_noise = rng_comms.normal(0.0, cfg.prox_sigma_pos_m, size=(na, na, 3))
        prox_v_noise = rng_comms.normal(0.0, cfg.prox_sigma_vel_ms, size=(na, na, 3))
        prox_neighbors: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(na)]
        for li in range(na):
            for lj in range(na):
                if li != lj and dists_a[li, lj] <= cfg.r_prox_m:
                    prox_neighbors[li].append((
                        int(idx_a[lj]),  # type: ignore[arg-type]
                        p_a[lj] + prox_p_noise[li, lj],
                        v_a[lj] + prox_v_noise[li, lj],
                    ))

        cur_pos_noisy = state.pos + rng_comms.normal(0.0, cfg.sigma_pos_m, size=(N, 3))
        cur_vel_noisy = state.vel + rng_comms.normal(0.0, cfg.sigma_vel_ms, size=(N, 3))
        cur_hops_global = np.full(N, -1, dtype=np.int32)
        cur_hops_global[idx_a] = hops_a
        cur_alive = state.alive.copy()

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

        p_ant_all, z_axes_all = antenna_positions_and_axes(state, cfg.ant_lever_body_m)
        p_ant_a = p_ant_all[idx_a]
        z_axes_a = z_axes_all[idx_a]
        p_ant_est = p_ant_a + rng_rf.normal(0.0, cfg.sigma_pos_m, size=(na, 3))
        phi_clk = sample_lca_clock_phases(hops_a, parent_a, cfg, rng_rf)
        phase_err = np.exp(1j * phi_clk)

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

        a_s_true = exact_steering_vec_6dof(p_ant_a, z_axes_a, target_uv, cfg.target_range_m, k0) * phase_err
        a_j_true_list = [exact_steering_vec_6dof(p_ant_a, z_axes_a, juv, None, k0) * phase_err for juv in jam_true]
        sinr_db = _eval_sinr_db(bf_out.weights, a_s_true, a_j_true_list, cfg)

        w_oracle = _compute_oracle_mvdr_weights(p_ant_est, z_axes_a, hops_a, parent_a, target_uv, jam_est, cfg)
        sinr_oracle_db = _eval_sinr_db(w_oracle, a_s_true, a_j_true_list, cfg)

        if snapshot_step is not None and step == snapshot_step:
            captured_snapshot = {
                "step": step,
                "p_ant_est": p_ant_est.copy(),
                "z_axes": z_axes_a.copy(),
                "hops": hops_a.copy(),
                "adj_lossy": adj_lossy.copy(),
                "target_uv": target_uv,
                "jam_est": list(jam_est),
                "jam_true": list(jam_true),
                "a_s_est": exact_steering_vec_6dof(p_ant_est, z_axes_a, target_uv, cfg.target_range_m, k0),
                "a_s_true": a_s_true.copy(),
                "a_j_true_list": [aj.copy() for aj in a_j_true_list],
                "sinr_oracle_db": float(sinr_oracle_db),
                "lambda2": float(lambda2),
                "sync_conn_frac": float(np.mean(hops_a >= 0)),
                "cfg": cfg,
            }

        if compute_pattern and step == cfg.n_steps - 1:
            pattern_2d = _compute_2d_pattern_db(
                p_ant=p_ant_a,
                z_axes=z_axes_a,
                w_vec=bf_out.weights,
                target_uv=target_uv,
                k0=k0,
                range_m=cfg.target_range_m,
                grid_n=PATTERN_GRID_N,
            )
            pattern_jam_uvs = [[round(float(ju), 4), round(float(jv), 4)] for ju, jv in jam_true]

        wind_alive_prev = wind_state[idx_a]
        wind_alive = step_spatial_wind_cholesky(wind_alive_prev, p_a, cfg, step, rng_flight)
        wind_state[idx_a] = wind_alive
        max_wind = float(np.max(np.linalg.norm(wind_alive, axis=1))) if na > 0 else 0.0

        state, step_e_j, min_euc_sub, min_el_sub = step_quadrotor_6dof(state, ctrl_out.a_cmd, wind_alive, cfg)
        q_err = float(np.max(np.abs(np.linalg.norm(state.quat[idx_a], axis=1) - 1.0)))
        R_now = quat_to_rotmat(state.quat[idx_a])
        tilt_deg = float(np.max(np.degrees(np.arccos(np.clip(R_now[:, 2, 2], -1.0, 1.0)))))
        max_dw = float(np.max(np.linalg.norm(state.downwash_acc[idx_a], axis=1)))

        ts_data["step"].append(int(step))
        ts_data["t_s"].append(round(float(t_s), 4))
        ts_data["sinr_db"].append(round(float(sinr_db), 4))
        ts_data["sinr_oracle_db"].append(round(float(sinr_oracle_db), 4))
        ts_data["d_min_euclid"].append(round(float(min_euc_sub), 4))
        ts_data["d_min_ellip"].append(round(float(min_el_sub), 4))
        ts_data["qp_infeas"].append(int(ctrl_out.qp_infeasible_count))
        ts_data["prox_count"].append(int(ctrl_out.prox_active_count))
        ts_data["sync_conn_frac"].append(round(float(np.mean(hops_a >= 0)), 4))
        ts_data["graph_lambda2"].append(round(float(lambda2), 4))
        ts_data["max_tilt_deg"].append(round(float(tilt_deg), 3))
        ts_data["max_quat_err"].append(float(q_err))
        ts_data["max_downwash_ms2"].append(round(float(max_dw), 4))
        ts_data["max_wind_ms2"].append(round(float(max_wind), 4))
        ts_data["rotor_power_w"].append(round(float(step_e_j / cfg.dt_s), 2))
        ts_data["bytes_exchanged"].append(int(bf_out.bytes_exchanged))
        ts_data["consensus_residual"].append(float(bf_out.consensus_residual))

        prev_pos_noisy = cur_pos_noisy
        prev_vel_noisy = cur_vel_noisy
        prev_hops_global = cur_hops_global
        prev_alive = cur_alive

    # Final 3D drone positions, antenna lever-arm positions, attitude z-axes, alive mask
    p_ant_final, z_axes_final = antenna_positions_and_axes(state, cfg.ant_lever_body_m)
    R_final = quat_to_rotmat(state.quat)
    tilts_final = np.degrees(np.arccos(np.clip(R_final[:, 2, 2], -1.0, 1.0)))

    return {
        "method": method,
        "regime_id": regime_id,
        "seed": seed,
        "target_uv": [round(float(target_uv[0]), 4), round(float(target_uv[1]), 4)],
        "drop_ids": [int(i) for i in drop_ids.tolist()],
        "alive_mask": [bool(x) for x in state.alive.tolist()],
        "pos_init": [[round(float(v), 4) for v in row] for row in pos_init.tolist()],
        "pos_final": [[round(float(v), 4) for v in row] for row in state.pos.tolist()],
        "pos_ant_final": [[round(float(v), 4) for v in row] for row in p_ant_final.tolist()],
        "z_axes_final": [[round(float(v), 4) for v in row] for row in z_axes_final.tolist()],
        "tilt_deg_final": [round(float(v), 3) for v in tilts_final.tolist()],
        "downwash_final_ms2": [[round(float(v), 4) for v in row] for row in state.downwash_acc.tolist()],
        "min_euclid_m": float(min(ts_data["d_min_euclid"])),
        "min_ellip_m": float(min(ts_data["d_min_ellip"])),
        "timeseries": ts_data,
        "snapshot": captured_snapshot,
        "pattern_2d": pattern_2d,
        "pattern_jammer_uvs": pattern_jam_uvs,
    }


# ---------------------------------------------------------------------------
# Phase 1B: Distributed Solver Ablation (Convergence & Bandwidth Pareto)
# ---------------------------------------------------------------------------
def run_solver_ablation() -> dict[str, Any]:
    """Run cheb_gossip, push_sum_gossip, dual_admm at K=5,10,20,40,80,120 on paired
    snapshots from R1 (connected, step 100), R2 (lossy bursty, step 100), and
    R4 (hard partition lambda_2=0, step 75) for seeds 12000..12004."""
    ablation_regimes: list[tuple[RegimeId, int, str]] = [
        ("R1_nominal_connected", 100, "connected"),
        ("R2_bursty_wind_downwash", 100, "lossy"),
        ("R4_adversarial_gust_partition", 75, "partitioned"),
    ]
    raw_records: list[dict[str, Any]] = []
    by_regime: dict[str, Any] = {}

    for regime_id, snap_step, label in ablation_regimes:
        print(f"  [ablation] capturing {regime_id} step={snap_step} seeds={ABLATION_SEEDS[0]}..{ABLATION_SEEDS[-1]}")
        snapshots = []
        for s in ABLATION_SEEDS:
            rep = _replay_rollout_detailed("proposed_admm_issf", regime_id, s, snapshot_step=snap_step, compute_pattern=False)
            snapshots.append((s, rep["snapshot"]))

        # Diagnostic topology metrics for honest partition/drift interpretation
        from scipy.sparse.csgraph import connected_components as _cc
        n_coh_list = [int(np.sum(sn["hops"] >= 0)) for _, sn in snapshots]
        n_alive_list = [int(sn["hops"].shape[0]) for _, sn in snapshots]
        n_comp_list = [int(_cc(sn["adj_lossy"] | sn["adj_lossy"].T, directed=False)[0]) for _, sn in snapshots]
        max_r_xy_list = [float(np.max(np.linalg.norm(sn["p_ant_est"][:, :2], axis=1))) for _, sn in snapshots]

        regime_entry: dict[str, Any] = {
            "regime_id": regime_id,
            "snapshot_step": snap_step,
            "label": label,
            "seeds": ABLATION_SEEDS,
            "lambda2_mean": float(np.mean([sn["lambda2"] for _, sn in snapshots])),
            "sync_conn_frac_mean": float(np.mean([sn["sync_conn_frac"] for _, sn in snapshots])),
            "n_coherent_nodes_mean": float(np.mean(n_coh_list)),
            "n_alive_nodes_mean": float(np.mean(n_alive_list)),
            "n_components_mean": float(np.mean(n_comp_list)),
            "max_r_xy_m_mean": float(np.mean(max_r_xy_list)),
            "modes": {},
        }

        for mode in ABLATION_MODES:
            mode_rows: list[dict[str, Any]] = []
            for K in ABLATION_ROUNDS:
                gaps: list[float] = []
                abs_gaps: list[float] = []
                dist_res: list[float] = []
                cons_res: list[float] = []
                bytes_vals: list[float] = []
                bf_ms_vals: list[float] = []
                for s, sn in snapshots:
                    cfg_k = dataclasses.replace(sn["cfg"], admm_mode=mode, admm_rounds=K)
                    bf_out = solve_consensus_admm_mvdr(
                        p_ant=sn["p_ant_est"],
                        z_axes=sn["z_axes"],
                        hops=sn["hops"],
                        adj_lossy=sn["adj_lossy"],
                        target_uv=sn["target_uv"],
                        jammers_est=sn["jam_est"],
                        cfg=cfg_k,
                        rng_comms=None,
                    )
                    sinr_db = _eval_sinr_db(bf_out.weights, sn["a_s_true"], sn["a_j_true_list"], cfg_k)
                    gap = float(sinr_db - sn["sinr_oracle_db"])
                    dist_r = float(abs(np.vdot(bf_out.weights, sn["a_s_est"]) - 1.0))
                    gaps.append(gap)
                    abs_gaps.append(abs(gap))
                    dist_res.append(dist_r)
                    cons_res.append(float(bf_out.consensus_residual))
                    bytes_vals.append(float(bf_out.bytes_exchanged))
                    bf_ms_vals.append(float(bf_out.bf_time_ms))
                    raw_records.append({
                        "regime_id": regime_id,
                        "label": label,
                        "seed": s,
                        "mode": mode,
                        "rounds": K,
                        "sinr_gap_db": gap,
                        "abs_sinr_gap_db": abs(gap),
                        "distortionless_residual": dist_r,
                        "consensus_residual": float(bf_out.consensus_residual),
                        "bytes_per_step": float(bf_out.bytes_exchanged),
                        "bf_ms": float(bf_out.bf_time_ms),
                    })
                # Compute theoretical per-message payload bytes (Taylor degree 6, M=3 -> R_tot=84)
                R_tot = 28 * 3
                if mode == "dual_admm":
                    bytes_per_msg = R_tot * 16
                    complexity_note = "O(R_tot) vector per edge per round"
                elif mode == "cheb_gossip":
                    bytes_per_msg = (R_tot * (R_tot + 1) // 2 + R_tot) * 16 + 8
                    complexity_note = "O(R_tot^2) Hermitian sufficient stat + scalar per edge per round"
                else:
                    bytes_per_msg = (R_tot * (R_tot + 1) // 2 + R_tot) * 16 + 16
                    complexity_note = "O(R_tot^2) Hermitian sufficient stat + omega/e scalars per edge per round"

                mode_rows.append({
                    "rounds": K,
                    "sinr_gap_db_mean": float(np.mean(gaps)),
                    "sinr_gap_db_std": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
                    "abs_sinr_gap_db_mean": float(np.mean(abs_gaps)),
                    "abs_sinr_gap_db_max": float(np.max(abs_gaps)),
                    "distortionless_residual_mean": float(np.mean(dist_res)),
                    "distortionless_residual_max": float(np.max(dist_res)),
                    "consensus_residual_mean": float(np.mean(cons_res)),
                    "bytes_per_step_mean": float(np.mean(bytes_vals)),
                    "bytes_per_msg": int(bytes_per_msg),
                    "bf_ms_mean": float(np.mean(bf_ms_vals)),
                    "r_tot": R_tot,
                    "complexity": complexity_note,
                })
            regime_entry["modes"][mode] = mode_rows
        by_regime[regime_id] = regime_entry

    # Also emit top-level convergence curve matching docs/interfaces.md Section 6
    def _abs_gaps(reg: str, m: str) -> list[float]:
        return [row["abs_sinr_gap_db_mean"] for row in by_regime[reg]["modes"][m]]

    return {
        "provenance": "simulated_paired_snapshot_ablation",
        "rounds": ABLATION_ROUNDS,
        "seeds": ABLATION_SEEDS,
        "r_tot_taylor6": 84,
        "regimes": by_regime,
        "convergence_curves": {
            "rounds": ABLATION_ROUNDS,
            "gap_db_connected_push_sum": _abs_gaps("R1_nominal_connected", "push_sum_gossip"),
            "gap_db_connected_cheb": _abs_gaps("R1_nominal_connected", "cheb_gossip"),
            "gap_db_connected_dual_admm": _abs_gaps("R1_nominal_connected", "dual_admm"),
            "gap_db_lossy_push_sum": _abs_gaps("R2_bursty_wind_downwash", "push_sum_gossip"),
            "gap_db_lossy_cheb": _abs_gaps("R2_bursty_wind_downwash", "cheb_gossip"),
            "gap_db_lossy_dual_admm": _abs_gaps("R2_bursty_wind_downwash", "dual_admm"),
            "gap_db_partitioned_push_sum": _abs_gaps("R4_adversarial_gust_partition", "push_sum_gossip"),
            "gap_db_partitioned_cheb": _abs_gaps("R4_adversarial_gust_partition", "cheb_gossip"),
            "gap_db_partitioned_dual_admm": _abs_gaps("R4_adversarial_gust_partition", "dual_admm"),
        },
        "raw_records": raw_records,
    }


# ---------------------------------------------------------------------------
# Phase 2: STRICTLY SERIAL Timing & Memory Profiler (NO multiprocessing!)
# ---------------------------------------------------------------------------
def run_serial_profiler() -> dict[str, Any]:
    """Uncorrupted serial runtime profiler (3 warm-up + 5 timed rollouts per method)
    on R2_bursty_wind_downwash with NO tracemalloc, followed by a separate tracemalloc
    peak-memory pass."""
    regime_id: RegimeId = "R2_bursty_wind_downwash"
    warmup_seeds = [12090, 12091, 12092]
    timed_seeds = [12000, 12001, 12002, 12003, 12004]
    mem_seed = 12000

    timing_results: dict[str, Any] = {}
    print("\n[Phase 2A] Strictly serial timing (3 warm-up + 5 timed rollouts/method, NO tracemalloc)...")
    for method in METHODS:
        for ws in warmup_seeds:
            _ = run_rollout(method=method, regime_id=regime_id, seed=ws, keep_telemetry=False)
        ctrl_vals: list[float] = []
        bf_vals: list[float] = []
        tot_vals: list[float] = []
        wall_vals: list[float] = []
        for ts in timed_seeds:
            t0 = time.perf_counter()
            res = run_rollout(method=method, regime_id=regime_id, seed=ts, keep_telemetry=False)
            wall_s = time.perf_counter() - t0
            ctrl_vals.append(float(res.mean_ctrl_ms))
            bf_vals.append(float(res.mean_bf_ms))
            tot_vals.append(float(res.mean_ctrl_ms + res.mean_bf_ms))
            wall_vals.append(float(wall_s))
        c_arr = np.asarray(ctrl_vals, dtype=np.float64)
        b_arr = np.asarray(bf_vals, dtype=np.float64)
        t_arr = np.asarray(tot_vals, dtype=np.float64)
        w_arr = np.asarray(wall_vals, dtype=np.float64)
        timing_results[method] = {
            "ctrl_ms_per_step": {
                "mean": float(np.mean(c_arr)),
                "std": float(np.std(c_arr, ddof=1)),
                "p95": float(np.percentile(c_arr, 95)),
                "values_ms": [float(v) for v in ctrl_vals],
            },
            "bf_ms_per_step": {
                "mean": float(np.mean(b_arr)),
                "std": float(np.std(b_arr, ddof=1)),
                "p95": float(np.percentile(b_arr, 95)),
                "values_ms": [float(v) for v in bf_vals],
            },
            "total_ms_per_step": {
                "mean": float(np.mean(t_arr)),
                "std": float(np.std(t_arr, ddof=1)),
                "p95": float(np.percentile(t_arr, 95)),
                "values_ms": [float(v) for v in tot_vals],
            },
            "wall_s_per_rollout": {
                "mean": float(np.mean(w_arr)),
                "std": float(np.std(w_arr, ddof=1)),
                "p95": float(np.percentile(w_arr, 95)),
            },
            "measured_with_tracemalloc": False,
        }
        print(
            f"  {method:26s} | ctrl={np.mean(c_arr):6.3f} ms | bf={np.mean(b_arr):6.3f} ms | "
            f"total={np.mean(t_arr):6.3f} ms (p95={np.percentile(t_arr, 95):6.3f} ms) | wall={np.mean(w_arr):.2f} s"
        )

    print("\n[Phase 2B] Separate serial memory pass WITH tracemalloc enabled...")
    for method in METHODS:
        tracemalloc.start()
        tracemalloc.reset_peak()
        _ = run_rollout(method=method, regime_id=regime_id, seed=mem_seed, keep_telemetry=False)
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        timing_results[method]["peak_mem_mb"] = float(peak_bytes / (1024.0 * 1024.0))
        timing_results[method]["current_mem_mb_after"] = float(cur_bytes / (1024.0 * 1024.0))
        timing_results[method]["process_rss_highwater_mb"] = float(rss_mb)
        timing_results[method]["measured_with_tracemalloc"] = True
        print(
            f"  {method:26s} | tracemalloc_peak={peak_bytes / (1024.0 * 1024.0):.3f} MB | rss_hw={rss_mb:.1f} MB"
        )

    return {
        "regime_id": regime_id,
        "execution_mode": "strictly_serial_single_thread_blas",
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
        "warmup_seeds": warmup_seeds,
        "timed_seeds": timed_seeds,
        "memory_seed": mem_seed,
        "measured_with_tracemalloc_for_memory": True,
        "measured_with_tracemalloc_for_timing": False,
        "control_budget_ms": 50.0,
        "methods": timing_results,
    }


# ---------------------------------------------------------------------------
# Summary Aggregation for Phase 1
# ---------------------------------------------------------------------------
def aggregate_regime(
    regime_id: RegimeId,
    rows: list[dict[str, Any]],
    serial_profile: dict[str, Any],
) -> dict[str, Any]:
    cfg = make_regime_config(regime_id)
    by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in METHODS}
    for r in rows:
        if r["regime_id"] == regime_id:
            by_method[r["method"]].append(r)
    for m in METHODS:
        by_method[m].sort(key=lambda d: d["seed"])

    # Compute total agent-steps per rollout (exact accounting for attrition)
    agent_steps_per_rollout = cfg.attrit_step * cfg.n_drones + (cfg.n_steps - cfg.attrit_step) * (cfg.n_drones - cfg.n_drop)

    methods_summary: dict[str, Any] = {}
    for m in METHODS:
        mrows = by_method[m]
        n = len(mrows)
        sinr = np.array([r["sinr_post_mean_db"] for r in mrows], dtype=np.float64)
        gap = np.array([r["sinr_vs_oracle_gap_db"] for r in mrows], dtype=np.float64)
        d_e = np.array([r["min_euclid_m"] for r in mrows], dtype=np.float64)
        d_el = np.array([r["min_ellip_m"] for r in mrows], dtype=np.float64)
        safe_e = np.array([r["safe_euclid"] for r in mrows], dtype=bool)
        safe_el = np.array([r["safe_ellip"] for r in mrows], dtype=bool)
        q_inf = np.array([r["qp_infeasible_total"] for r in mrows], dtype=np.float64)
        prox = np.array([r["prox_activations_total"] for r in mrows], dtype=np.float64)
        sync = np.array([r["sync_conn_pct"] for r in mrows], dtype=np.float64)
        qerr = np.array([r["max_quat_norm_err"] for r in mrows], dtype=np.float64)
        en = np.array([r["rotor_energy_kj"] for r in mrows], dtype=np.float64)
        qpsl = np.array([r["nyquist_q_psl_dbc"] for r in mrows], dtype=np.float64)
        apsl = np.array([r["nyquist_a_psl_dbc"] for r in mrows], dtype=np.float64)
        bw = np.array([r["beamwidth_deg"] for r in mrows], dtype=np.float64)
        bps = np.array([r["mean_bytes_per_step"] for r in mrows], dtype=np.float64)

        k_e = int(np.sum(safe_e))
        k_el = int(np.sum(safe_el))
        cp_e_lo, cp_e_hi = clopper_pearson_ci(k_e, n)
        cp_el_lo, cp_el_hi = clopper_pearson_ci(k_el, n)
        sp = serial_profile["methods"][m]

        methods_summary[m] = {
            "n_rollouts": n,
            "sinr_db_mean": float(np.mean(sinr)),
            "sinr_db_std": float(np.std(sinr, ddof=1)),
            "sinr_db_p05": float(np.percentile(sinr, 5)),
            "sinr_db_median": float(np.median(sinr)),
            "sinr_db_p95": float(np.percentile(sinr, 95)),
            "sinr_db_ci95": mean_ci95(sinr),
            "sinr_gap_vs_oracle_db_mean": float(np.mean(gap)),
            "sinr_gap_vs_oracle_db_std": float(np.std(gap, ddof=1)),
            "sinr_gap_vs_oracle_mean_db": float(np.mean(gap)),
            "safe_euclid_count": k_e,
            "safe_euclid_pct": float(100.0 * k_e / n),
            "safe_euclid_cp95_pct": [cp_e_lo, cp_e_hi],
            "safe_euclid_cp95_lower_pct": cp_e_lo,
            "safe_ellip_count": k_el,
            "safe_ellip_pct": float(100.0 * k_el / n),
            "safe_ellip_cp95_pct": [cp_el_lo, cp_el_hi],
            "safe_ellip_cp95_lower_pct": cp_el_lo,
            "breach_seeds_euclid": [int(r["seed"]) for r in mrows if not r["safe_euclid"]],
            "breach_seeds_ellip": [int(r["seed"]) for r in mrows if not r["safe_ellip"]],
            "d_min_euclid_mean": float(np.mean(d_e)),
            "d_min_euclid_p05": float(np.percentile(d_e, 5)),
            "d_min_euclid_worst": float(np.min(d_e)),
            "d_min_euclid_min": float(np.min(d_e)),
            "d_min_ellip_mean": float(np.mean(d_el)),
            "d_min_ellip_p05": float(np.percentile(d_el, 5)),
            "d_min_ellip_worst": float(np.min(d_el)),
            "d_min_ellip_min": float(np.min(d_el)),
            "qp_infeasible_steps_mean": float(np.mean(q_inf)),
            "qp_infeasible_rate_pct": float(100.0 * np.mean(q_inf) / agent_steps_per_rollout),
            "prox_activations_mean": float(np.mean(prox)),
            "sync_conn_pct_mean": float(np.mean(sync)),
            "max_quat_norm_err": float(np.max(qerr)),
            "rotor_energy_kj_mean": float(np.mean(en)),
            "sph_nyquist_q_psl_dbc_mean": float(np.mean(qpsl)),
            "sph_nyquist_a_psl_dbc_mean": float(np.mean(apsl)),
            "theta_3db_deg_mean": float(np.mean(bw)),
            "nyquist_q_psl_dbc_mean": float(np.mean(qpsl)),
            "nyquist_a_psl_dbc_mean": float(np.mean(apsl)),
            "beamwidth_deg_mean": float(np.mean(bw)),
            "bytes_per_step_mean": float(np.mean(bps)),
            "ctrl_ms_mean": float(sp["ctrl_ms_per_step"]["mean"]),
            "bf_ms_mean": float(sp["bf_ms_per_step"]["mean"]),
            "peak_mem_mb_mean": float(sp["peak_mem_mb"]),
            "timing_source": "phase2_serial_profiler_R2",
            "raw_seeds": [
                {
                    "seed": int(r["seed"]),
                    "sinr_db": float(r["sinr_post_mean_db"]),
                    "sinr_gap_db": float(r["sinr_vs_oracle_gap_db"]),
                    "min_euclid_m": float(r["min_euclid_m"]),
                    "min_ellip_m": float(r["min_ellip_m"]),
                    "safe_euclid": bool(r["safe_euclid"]),
                    "safe_ellip": bool(r["safe_ellip"]),
                    "qp_infeasible_total": int(r["qp_infeasible_total"]),
                    "prox_activations_total": int(r["prox_activations_total"]),
                    "bytes_per_step": float(r["mean_bytes_per_step"]),
                }
                for r in mrows
            ],
        }

    # Paired statistical tests (two-sided Wilcoxon signed-rank + exact McNemar + Holm-Bonferroni)
    prop = by_method["proposed_admm_issf"]
    orc = by_method["CentralizedOracleMVDR"]
    p2 = by_method["Paper2NonISSfHOCBF"]
    ld = by_method["LocalDiagonalBeamformer"]
    st = by_method["StaticMatchedFilter"]

    mc_euclid = exact_mcnemar_p([r["safe_euclid"] for r in prop], [r["safe_euclid"] for r in p2])
    mc_ellip = exact_mcnemar_p([r["safe_ellip"] for r in prop], [r["safe_ellip"] for r in p2])
    wx_orc = paired_wilcoxon([r["sinr_post_mean_db"] for r in prop], [r["sinr_post_mean_db"] for r in orc])
    wx_p2_sinr = paired_wilcoxon([r["sinr_post_mean_db"] for r in prop], [r["sinr_post_mean_db"] for r in p2])
    wx_ld = paired_wilcoxon([r["sinr_post_mean_db"] for r in prop], [r["sinr_post_mean_db"] for r in ld])
    wx_st = paired_wilcoxon([r["sinr_post_mean_db"] for r in prop], [r["sinr_post_mean_db"] for r in st])
    wx_p2_de = paired_wilcoxon([r["min_euclid_m"] for r in prop], [r["min_euclid_m"] for r in p2])
    wx_p2_del = paired_wilcoxon([r["min_ellip_m"] for r in prop], [r["min_ellip_m"] for r in p2])

    raw_p_family = {
        "proposed_vs_paper2_safety_euclid_mcnemar": mc_euclid["p_value"],
        "proposed_vs_paper2_safety_ellip_mcnemar": mc_ellip["p_value"],
        "proposed_vs_oracle_sinr_wilcoxon": wx_orc["p_value"],
        "proposed_vs_paper2_sinr_wilcoxon": wx_p2_sinr["p_value"],
        "proposed_vs_localdiag_sinr_wilcoxon": wx_ld["p_value"],
        "proposed_vs_static_sinr_wilcoxon": wx_st["p_value"],
        "proposed_vs_paper2_d_min_euclid_wilcoxon": wx_p2_de["p_value"],
        "proposed_vs_paper2_d_min_ellip_wilcoxon": wx_p2_del["p_value"],
    }
    holm_adj = holm_bonferroni(raw_p_family)

    return {
        "config": dataclasses.asdict(cfg),
        "agent_steps_per_rollout": int(agent_steps_per_rollout),
        "methods": methods_summary,
        "paired_tests": {
            "proposed_vs_paper2_safety_mcnemar_p": mc_euclid["p_value"],
            "proposed_vs_paper2_safety_ellip_mcnemar_p": mc_ellip["p_value"],
            "proposed_vs_oracle_sinr_wilcoxon_p": wx_orc["p_value"],
            "proposed_vs_paper2_sinr_wilcoxon_p": wx_p2_sinr["p_value"],
            "proposed_vs_localdiag_sinr_wilcoxon_p": wx_ld["p_value"],
            "proposed_vs_static_sinr_wilcoxon_p": wx_st["p_value"],
            "proposed_vs_paper2_d_min_euclid_wilcoxon_p": wx_p2_de["p_value"],
            "proposed_vs_paper2_d_min_ellip_wilcoxon_p": wx_p2_del["p_value"],
            "details": {
                "mcnemar_euclid": mc_euclid,
                "mcnemar_ellip": mc_ellip,
                "wilcoxon_sinr_vs_oracle": wx_orc,
                "wilcoxon_sinr_vs_paper2": wx_p2_sinr,
                "wilcoxon_sinr_vs_localdiag": wx_ld,
                "wilcoxon_sinr_vs_static": wx_st,
                "wilcoxon_d_min_euclid_vs_paper2": wx_p2_de,
                "wilcoxon_d_min_ellip_vs_paper2": wx_p2_del,
            },
            "holm_bonferroni_adjusted": holm_adj,
        },
    }


# ---------------------------------------------------------------------------
# Phase 3: Concrete Visual Spot-Check Traces & 2D Radiation Patterns
# ---------------------------------------------------------------------------
def run_spotchecks() -> dict[str, Any]:
    cases_out: dict[str, Any] = {}
    for regime_id, seed, case_key in SPOTCHECK_CASES:
        print(f"  [spotcheck] {case_key} ({regime_id}, seed={seed})")
        prop_d = _replay_rollout_detailed("proposed_admm_issf", regime_id, seed, compute_pattern=True)
        p2_d = _replay_rollout_detailed("Paper2NonISSfHOCBF", regime_id, seed, compute_pattern=False)
        orc_d = _replay_rollout_detailed("CentralizedOracleMVDR", regime_id, seed, compute_pattern=True)

        # Strip None snapshots cleanly
        for d in (prop_d, p2_d, orc_d):
            d.pop("snapshot", None)

        cases_out[case_key] = {
            "regime_id": regime_id,
            "seed": seed,
            "target_uv": prop_d["target_uv"],
            "drop_ids": prop_d["drop_ids"],
            "pattern_step": 119,
            "pattern_jammer_uvs": prop_d["pattern_jammer_uvs"],
            "proposed_admm_issf": prop_d,
            "Paper2NonISSfHOCBF": p2_d,
            "CentralizedOracleMVDR": {
                "method": orc_d["method"],
                "min_euclid_m": orc_d["min_euclid_m"],
                "min_ellip_m": orc_d["min_ellip_m"],
                "timeseries": orc_d["timeseries"],
                "pattern_2d": orc_d["pattern_2d"],
            },
        }
    return {
        "provenance": "simulated_6dof_spotcheck_traces",
        "pattern_grid_n": PATTERN_GRID_N,
        "cases": cases_out,
    }


def _print_verdict_table(regimes_dict: dict[str, Any], ablation: dict[str, Any], serial_prof: dict[str, Any]) -> None:
    print("\n" + "=" * 116)
    print("PROJECT B QUANTITATIVE VERDICT TABLE (n = 30 paired seeds 12000..12029 per regime)")
    print("=" * 116)
    for rid in REGIMES:
        print(f"\n--- {rid} ---")
        hdr = (
            f"{'Method':25s} | {'SINR dB (mean±SD)':18s} | {'Gap vs Orc':10s} | "
            f"{'Safe Euc':10s} | {'Safe Ell':10s} | {'d_euc min/p05':13s} | "
            f"{'QP inf':7s} | {'B/step':>12s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for m in METHODS:
            ms = regimes_dict[rid]["methods"][m]
            print(
                f"{m:25s} | {ms['sinr_db_mean']:7.2f} ± {ms['sinr_db_std']:5.2f}    | "
                f"{ms['sinr_gap_vs_oracle_db_mean']:+9.4f}  | "
                f"{ms['safe_euclid_count']:2d}/30 {ms['safe_euclid_pct']:4.0f}% | "
                f"{ms['safe_ellip_count']:2d}/30 {ms['safe_ellip_pct']:4.0f}% | "
                f"{ms['d_min_euclid_worst']:5.3f}/{ms['d_min_euclid_p05']:5.3f}   | "
                f"{ms['qp_infeasible_steps_mean']:7.1f} | {ms['bytes_per_step_mean']:12,.0f}"
            )
        pt = regimes_dict[rid]["paired_tests"]
        ha = pt["holm_bonferroni_adjusted"]
        print(
            f"  Tests: McNemar(Euc) p={pt['proposed_vs_paper2_safety_mcnemar_p']:.4g} "
            f"(Holm {ha['proposed_vs_paper2_safety_euclid_mcnemar']:.4g}) | "
            f"McNemar(Ell) p={pt['proposed_vs_paper2_safety_ellip_mcnemar_p']:.4g} | "
            f"Wilcox(vs Orc) p={pt['proposed_vs_oracle_sinr_wilcoxon_p']:.4g} | "
            f"Wilcox(vs LocDiag) p={pt['proposed_vs_localdiag_sinr_wilcoxon_p']:.4g} | "
            f"Wilcox(vs Static) p={pt['proposed_vs_static_sinr_wilcoxon_p']:.4g}"
        )

    print("\n--- Phase 2: Strictly Serial R2 Timing & Memory (3 warmup + 5 timed, NO tracemalloc for timing) ---")
    for m in METHODS:
        sp = serial_prof["methods"][m]
        print(
            f"{m:25s} | ctrl={sp['ctrl_ms_per_step']['mean']:6.3f}±{sp['ctrl_ms_per_step']['std']:5.3f} ms | "
            f"bf={sp['bf_ms_per_step']['mean']:6.3f}±{sp['bf_ms_per_step']['std']:5.3f} ms | "
            f"tot={sp['total_ms_per_step']['mean']:6.3f} (p95={sp['total_ms_per_step']['p95']:6.3f}) ms | "
            f"peak_mem={sp['peak_mem_mb']:6.3f} MB"
        )

    print("\n--- Distributed Solver Ablation (R2 lossy, seeds 12000..12004, step 100) ---")
    for mode in ABLATION_MODES:
        rows = ablation["regimes"]["R2_bursty_wind_downwash"]["modes"][mode]
        k40 = [r for r in rows if r["rounds"] == 40][0]
        k120 = [r for r in rows if r["rounds"] == 120][0]
        print(
            f"{mode:16s} | msg={k40['bytes_per_msg']:6,d} B | "
            f"K=40: |gap|={k40['abs_sinr_gap_db_mean']:7.4f} dB, |a^Hw-1|={k40['distortionless_residual_mean']:.2e}, B={k40['bytes_per_step_mean']:13,.0f} | "
            f"K=120: |gap|={k120['abs_sinr_gap_db_mean']:7.4f} dB"
        )


def main() -> None:
    t_global = time.perf_counter()
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    command_str = " ".join([sys.executable] + sys.argv)
    git_sha = get_git_sha()
    ts_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    print("=" * 80)
    print(f"Project B Sweep Runner | {ts_utc} | git_sha={git_sha}")
    print(f"Python: {sys.executable} ({platform.python_version()}) | OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS')}")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Phase 1A: 600 paired rollouts across 4 regimes x 30 seeds x 5 methods
    # ------------------------------------------------------------------
    tasks: list[tuple[str, RegimeId, int]] = [
        (m, r, s) for r in REGIMES for s in SEEDS for m in METHODS
    ]
    print(f"\n[Phase 1A] Running {len(tasks)} paired rollouts with multiprocessing.Pool(max_workers={MAX_WORKERS})...")
    t_p1 = time.perf_counter()
    rollout_rows: list[dict[str, Any]] = []
    with mp.Pool(processes=MAX_WORKERS) as pool:
        for idx, out in enumerate(pool.imap_unordered(_worker_rollout, tasks, chunksize=4), 1):
            rollout_rows.append(out)
            if idx % 60 == 0 or idx == len(tasks):
                print(f"  progress: {idx}/{len(tasks)} ({time.perf_counter() - t_p1:.1f} s elapsed)")
    p1_elapsed = time.perf_counter() - t_p1
    print(f"[Phase 1A] Complete in {p1_elapsed:.1f} s.")

    # ------------------------------------------------------------------
    # Phase 1B: Distributed Solver Ablation (serial, fast snapshots)
    # ------------------------------------------------------------------
    print("\n[Phase 1B] Running distributed solver ablation (cheb_gossip, push_sum_gossip, dual_admm)...")
    t_ab = time.perf_counter()
    solver_ablation = run_solver_ablation()
    print(f"[Phase 1B] Complete in {time.perf_counter() - t_ab:.1f} s.")

    # ------------------------------------------------------------------
    # Phase 2: STRICTLY SERIAL Timing & Memory Profiler
    # ------------------------------------------------------------------
    t_p2 = time.perf_counter()
    serial_profiler = run_serial_profiler()
    print(f"[Phase 2] Complete in {time.perf_counter() - t_p2:.1f} s.")

    # ------------------------------------------------------------------
    # Aggregate Phase 1 + Phase 2 stats
    # ------------------------------------------------------------------
    regimes_out: dict[str, Any] = {}
    for rid in REGIMES:
        regimes_out[rid] = aggregate_regime(rid, rollout_rows, serial_profiler)

    # ------------------------------------------------------------------
    # Phase 3: Visual Spot-Check Traces & 2D Radiation Patterns
    # ------------------------------------------------------------------
    print("\n[Phase 3] Generating visual spot-check traces & 2D radiation patterns...")
    t_p3 = time.perf_counter()
    spotchecks = run_spotchecks()
    print(f"[Phase 3] Complete in {time.perf_counter() - t_p3:.1f} s.")

    # Compact representative telemetry summary embedded inside metrics.json
    rep_telemetry: dict[str, Any] = {}
    for rid, seed, case_key in SPOTCHECK_CASES:
        if seed != 12000:
            continue
        case = spotchecks["cases"][case_key]
        rep_telemetry[rid] = {
            "seed": seed,
            "proposed_admm_issf": case["proposed_admm_issf"]["timeseries"],
            "Paper2NonISSfHOCBF": case["Paper2NonISSfHOCBF"]["timeseries"],
        }

    # Global cross-regime Holm-Bonferroni check for primary safety claims
    global_raw_p = {
        f"{rid}_safety_euclid_mcnemar": regimes_out[rid]["paired_tests"]["proposed_vs_paper2_safety_mcnemar_p"]
        for rid in REGIMES
    }
    global_raw_p.update({
        f"{rid}_safety_ellip_mcnemar": regimes_out[rid]["paired_tests"]["proposed_vs_paper2_safety_ellip_mcnemar_p"]
        for rid in REGIMES
    })
    global_holm = holm_bonferroni(global_raw_p)

    metrics_payload: dict[str, Any] = {
        "provenance": {
            "study": "project_b_distributed_admm_issf_hocbf_6dof",
            "data_provenance": "simulated_6dof_physics_rollouts",
            "analytic_components": [
                "clopper_pearson_exact_ci",
                "mcnemar_exact_binomial",
                "wilcoxon_signed_rank",
                "holm_bonferroni_stepdown",
                "leishman_momentum_downwash",
                "lca_ruze_coherence_bound",
            ],
            "timestamp_utc": ts_utc,
            "git_sha": git_sha,
            "command": command_str,
            "python": sys.version,
            "python_executable": sys.executable,
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
            "n_seeds_per_regime": len(SEEDS),
            "seeds": SEEDS,
            "regimes": list(REGIMES),
            "methods": list(METHODS),
            "total_rollouts_phase1": len(tasks),
            "phase1_wall_s": round(p1_elapsed, 2),
            "total_wall_s": round(time.perf_counter() - t_global, 2),
        },
        "regimes": regimes_out,
        "global_safety_holm_bonferroni": {
            "raw_p": global_raw_p,
            "adjusted_p": global_holm,
        },
        "solver_ablation": solver_ablation,
        "serial_profiler": serial_profiler,
        "spot_checks": {
            "companion_file": "results/spotchecks.json",
            "cases": list(spotchecks["cases"].keys()),
            "representative_telemetry": rep_telemetry,
            "admm_convergence_curve": {
                "rounds": solver_ablation["convergence_curves"]["rounds"],
                "gap_db_connected": solver_ablation["convergence_curves"]["gap_db_connected_push_sum"],
                "gap_db_lossy": solver_ablation["convergence_curves"]["gap_db_lossy_push_sum"],
                "gap_db_partitioned": solver_ablation["convergence_curves"]["gap_db_partitioned_push_sum"],
                "all_modes": solver_ablation["convergence_curves"],
            },
        },
    }

    # Strict finite validation before writing
    assert_all_finite(metrics_payload, "metrics")
    assert_all_finite(spotchecks, "spotchecks")

    metrics_path = results_dir / "metrics.json"
    spotchecks_path = results_dir / "spotchecks.json"

    metrics_json = json.dumps(metrics_payload, indent=2, allow_nan=False)
    spotchecks_json = json.dumps(spotchecks, indent=None, separators=(",", ":"), allow_nan=False)

    metrics_path.write_text(metrics_json + "\n", encoding="utf-8")
    spotchecks_path.write_text(spotchecks_json + "\n", encoding="utf-8")

    print(f"\nWrote {metrics_path} ({len(metrics_json) / 1024:.1f} KB)")
    print(f"Wrote {spotchecks_path} ({len(spotchecks_json) / (1024 * 1024):.2f} MB)")
    print(f"Total runtime: {time.perf_counter() - t_global:.1f} s")

    _print_verdict_table(regimes_out, solver_ablation, serial_profiler)


if __name__ == "__main__":
    main()
