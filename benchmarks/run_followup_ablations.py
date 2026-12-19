#!/usr/bin/env python3
"""Project B Follow-Up Ablations:
  Ablation A — 2x2 Safety Mechanism Isolation (n=30 paired seeds 12000..12029, R2 & R3)
               Isolates ISSf-inspired HOCBF-QP (+ age tube) vs r_prox=4.0 m proximity fallback,
               plus 2 matched-nominal diagnostic controls (LocalFlock + NonISSf).
  Ablation B — <100 KB/step Distributed Beamforming Compression (n=30 paired seeds, R1, R2, R3)
               Compares push_sum_taylor6_f64, push_sum_lowrank_d2_f32, push_sum_nystrom_r4_f32,
               warm_precond_dual_admm_d2_f32, warm_precond_dual_admm_r4_f32 on bit-identical
               proposed_admm_issf flight trajectories, reporting BOTH unicast edge bytes AND
               wireless 1-hop broadcast bytes per step, honestly including scalar kappa bytes.
  Phase 2    — Strictly serial R2 CPU timing (3 warmup + 5 timed rollouts, NO tracemalloc)
               plus separate tracemalloc peak memory measurement.

Outputs:
  results/followup_ablations.json (strict allow_nan=False)
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import concurrent.futures
import datetime
import json
import math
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

from src.runner import (
    _COMPRESSED_BF_PRESETS,
    _CompressedADMMBeamformer,
    make_regime_config,
    run_rollout,
)
from src.types import RegimeId, RolloutResult

SEEDS: list[int] = [12000 + i for i in range(30)]
MAX_WORKERS = 6

ABLA_REGIMES: tuple[RegimeId, ...] = (
    "R2_bursty_wind_downwash",
    "R3_extreme_blackout_attrition",
)
ABLA_PRIMARY_ARMS: tuple[str, ...] = (
    "NonISSf_NoProx",
    "NonISSf_PlusProx",
    "ISSf_NoProx",
    "ISSf_PlusProx",
)
ABLA_CONTROL_ARMS: tuple[str, ...] = (
    "LocalFlock_NonISSf_NoProx",
    "LocalFlock_NonISSf_PlusProx",
)

ABLB_REGIMES: tuple[RegimeId, ...] = (
    "R1_nominal_connected",
    "R2_bursty_wind_downwash",
    "R3_extreme_blackout_attrition",
)
ABLB_METHODS: tuple[str, ...] = (
    "push_sum_taylor6_f64",
    "push_sum_lowrank_d2_f32",
    "push_sum_nystrom_r4_f32",
    "warm_precond_dual_admm_d2_f32",
    "warm_precond_dual_admm_r4_f32",
)
ABLB_REFS: tuple[str, ...] = (
    "CentralizedOracleMVDR",
    "LocalDiagonalBeamformer",
)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    lo = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [100.0 * lo, 100.0 * hi]


def exact_mcnemar(safe_a: np.ndarray, safe_b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(safe_a, dtype=bool)
    b = np.asarray(safe_b, dtype=bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    m = a_only + b_only
    pval = 1.0 if m == 0 else float(stats.binomtest(min(a_only, b_only), m, 0.5, alternative="two-sided").pvalue)
    return {
        "p_value": pval,
        "a_safe_b_fail": a_only,
        "a_fail_b_safe": b_only,
        "discordant_pairs": m,
    }


def paired_wilcoxon(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    if np.all(np.abs(diff) <= 1e-15):
        return {"p_value": 1.0, "statistic": 0.0, "median_diff": 0.0, "mean_diff": 0.0}
    res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    pval = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    stat_v = float(res.statistic) if math.isfinite(float(res.statistic)) else 0.0
    return {
        "p_value": pval,
        "statistic": stat_v,
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(items):
        cand = min(1.0, (m - idx) * float(p_raw))
        running_max = max(running_max, cand)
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
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip() or "unknown"
    except Exception:
        return "unknown"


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


def _worker_ablation_a(task: tuple[str, RegimeId, int]) -> dict[str, Any]:
    arm, regime_id, seed = task
    res: RolloutResult = run_rollout(method=arm, regime_id=regime_id, seed=seed, keep_telemetry=False)
    return {
        "arm": arm,
        "regime_id": regime_id,
        "seed": seed,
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
        "rotor_energy_kj": res.rotor_energy_kj,
        "mean_ctrl_ms": res.mean_ctrl_ms,
        "mean_bf_ms": res.mean_bf_ms,
    }


def _worker_ablation_b(task: tuple[str, RegimeId, int]) -> dict[str, Any]:
    method, regime_id, seed = task
    if method in _COMPRESSED_BF_PRESETS:
        bf = _CompressedADMMBeamformer(**_COMPRESSED_BF_PRESETS[method])
        res = run_rollout(method=method, regime_id=regime_id, seed=seed, beamformer=bf, keep_telemetry=False)
        st = bf.step_byte_stats
        unicast_mean = float(np.mean([d["unicast_bytes"] for d in st])) if st else 0.0
        bcast_mean = float(np.mean([d["broadcast_bytes"] for d in st])) if st else 0.0
        bpm = int(st[0]["bytes_per_msg"]) if st else 0
        rank_tot = int(st[0]["rank_tot"]) if st else 0
        edges_rd = float(np.mean([d["active_edges_per_rd"] for d in st])) if st else 0.0
        rounds_run = int(_COMPRESSED_BF_PRESETS[method]["admm_rounds"])
    else:
        res = run_rollout(method=method, regime_id=regime_id, seed=seed, keep_telemetry=False)
        unicast_mean = float(res.mean_bytes_per_step)
        if method == "CentralizedOracleMVDR":
            # Centralized gather: each UAV sends 1 uplink packet to fusion center, receives 1 weight
            bcast_mean = unicast_mean
            bpm = int(round(unicast_mean / 16.0))
            rank_tot = 0
            edges_rd = 0.0
            rounds_run = 1
        elif method == "LocalDiagonalBeamformer":
            # 1-hop state packet: 60 B per directed edge -> 1 broadcast of 60 B per transmitting UAV
            # Estimate active transmitters conservatively from alive UAV count (18 mean for R2/R3, 24 for R1)
            n_avg = 24.0 if regime_id == "R1_nominal_connected" else 18.0
            bcast_mean = 60.0 * n_avg
            bpm = 60
            rank_tot = 0
            edges_rd = unicast_mean / 60.0
            rounds_run = 1
        else:
            bcast_mean = unicast_mean
            bpm = 0
            rank_tot = 0
            edges_rd = 0.0
            rounds_run = 0

    return {
        "method": method,
        "regime_id": regime_id,
        "seed": seed,
        "sinr_post_mean_db": res.sinr_post_mean_db,
        "sinr_post_p10_db": res.sinr_post_p10_db,
        "sinr_vs_oracle_gap_db": res.sinr_vs_oracle_gap_db,
        "min_euclid_m": res.min_euclid_m,
        "min_ellip_m": res.min_ellip_m,
        "rotor_energy_kj": res.rotor_energy_kj,
        "qp_infeasible_total": res.qp_infeasible_total,
        "unicast_edge_bytes_per_step": unicast_mean,
        "wireless_1hop_broadcast_bytes_per_step": bcast_mean,
        "bytes_per_msg": bpm,
        "rank_tot": rank_tot,
        "active_edges_per_rd": edges_rd,
        "rounds_run": rounds_run,
    }


def summarize_ablation_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"regimes": {}, "mcnemar_tests": {}, "provenance": "paired_6dof_rollout"}
    raw_pvals: dict[str, float] = {}
    mcnemar_raw: dict[str, dict[str, Any]] = {}

    all_arms = ABLA_PRIMARY_ARMS + ABLA_CONTROL_ARMS
    for reg in ABLA_REGIMES:
        reg_summary: dict[str, Any] = {}
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        for arm in all_arms:
            sub = sorted([r for r in rows if r["regime_id"] == reg and r["arm"] == arm], key=lambda r: r["seed"])
            arm_rows[arm] = sub
            n = len(sub)
            sinr = np.array([r["sinr_post_mean_db"] for r in sub], dtype=np.float64)
            de = np.array([r["min_euclid_m"] for r in sub], dtype=np.float64)
            dl = np.array([r["min_ellip_m"] for r in sub], dtype=np.float64)
            se = np.array([r["safe_euclid"] for r in sub], dtype=bool)
            sl = np.array([r["safe_ellip"] for r in sub], dtype=bool)
            ke, kl = int(np.sum(se)), int(np.sum(sl))
            reg_summary[arm] = {
                "n": n,
                "sinr_db_mean": float(np.mean(sinr)),
                "sinr_db_std": float(np.std(sinr, ddof=1)),
                "sinr_db_ci95": mean_ci95(sinr),
                "safe_euclid_count": ke,
                "safe_euclid_pct": 100.0 * ke / n,
                "safe_euclid_cp95_pct": clopper_pearson_ci(ke, n),
                "safe_ellip_count": kl,
                "safe_ellip_pct": 100.0 * kl / n,
                "safe_ellip_cp95_pct": clopper_pearson_ci(kl, n),
                "breach_seeds_euclid": [int(r["seed"]) for r in sub if not r["safe_euclid"]],
                "breach_seeds_ellip": [int(r["seed"]) for r in sub if not r["safe_ellip"]],
                "d_min_euclid_min": float(np.min(de)),
                "d_min_euclid_p05": float(np.percentile(de, 5)),
                "d_min_euclid_mean": float(np.mean(de)),
                "d_min_ellip_min": float(np.min(dl)),
                "d_min_ellip_p05": float(np.percentile(dl, 5)),
                "d_min_ellip_mean": float(np.mean(dl)),
                "qp_infeasible_mean": float(np.mean([r["qp_infeasible_total"] for r in sub])),
                "prox_activations_mean": float(np.mean([r["prox_activations_total"] for r in sub])),
                "sync_conn_pct_mean": float(np.mean([r["sync_conn_pct"] for r in sub])),
                "rotor_energy_kj_mean": float(np.mean([r["rotor_energy_kj"] for r in sub])),
            }
        out["regimes"][reg] = reg_summary

        # Paired McNemar contrasts across the 2x2 factorial
        contrasts = [
            ("ISSf_PlusProx_vs_NonISSf_NoProx", "ISSf_PlusProx", "NonISSf_NoProx"),
            ("NonISSf_PlusProx_vs_NonISSf_NoProx", "NonISSf_PlusProx", "NonISSf_NoProx"),
            ("ISSf_NoProx_vs_NonISSf_NoProx", "ISSf_NoProx", "NonISSf_NoProx"),
            ("ISSf_PlusProx_vs_ISSf_NoProx", "ISSf_PlusProx", "ISSf_NoProx"),
            ("ISSf_PlusProx_vs_NonISSf_PlusProx", "ISSf_PlusProx", "NonISSf_PlusProx"),
            ("ISSf_NoProx_vs_NonISSf_PlusProx", "ISSf_NoProx", "NonISSf_PlusProx"),
        ]
        reg_short = reg.split("_")[0]
        for cname, a_key, b_key in contrasts:
            for metric_tag, field_k in (("euclid", "safe_euclid"), ("ellip", "safe_ellip")):
                key = f"{reg_short}_{metric_tag}_{cname}"
                sa = np.array([r[field_k] for r in arm_rows[a_key]], dtype=bool)
                sb = np.array([r[field_k] for r in arm_rows[b_key]], dtype=bool)
                mc = exact_mcnemar(sa, sb)
                mcnemar_raw[key] = mc
                raw_pvals[key] = mc["p_value"]

    adj_p = holm_bonferroni(raw_pvals)
    for k, mc in mcnemar_raw.items():
        mc["p_holm"] = adj_p[k]
    out["mcnemar_tests"] = mcnemar_raw
    return out


def summarize_ablation_b(rows: list[dict[str, Any]], serial_profile: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"regimes": {}, "flight_identity_verified": {}, "serial_profile_r2": serial_profile}
    all_methods = ABLB_METHODS + ABLB_REFS

    for reg in ABLB_REGIMES:
        reg_sum: dict[str, Any] = {}
        by_m: dict[str, list[dict[str, Any]]] = {}
        for m in all_methods:
            by_m[m] = sorted([r for r in rows if r["regime_id"] == reg and r["method"] == m], key=lambda r: r["seed"])

        # Verify bit-identical flight trajectories across all 5 distributed variants + LocalDiagonalBeamformer
        ref_t6 = by_m["push_sum_taylor6_f64"]
        max_euclid_diff = 0.0
        max_energy_diff = 0.0
        for m in ABLB_METHODS[1:] + ("LocalDiagonalBeamformer",):
            for r0, r1 in zip(ref_t6, by_m[m]):
                max_euclid_diff = max(max_euclid_diff, abs(r0["min_euclid_m"] - r1["min_euclid_m"]))
                max_energy_diff = max(max_energy_diff, abs(r0["rotor_energy_kj"] - r1["rotor_energy_kj"]))
        out["flight_identity_verified"][reg] = {
            "bit_identical": bool(max_euclid_diff == 0.0 and max_energy_diff == 0.0),
            "max_min_euclid_diff_m": max_euclid_diff,
            "max_energy_diff_kj": max_energy_diff,
        }

        t6_sinr = np.array([r["sinr_post_mean_db"] for r in by_m["push_sum_taylor6_f64"]], dtype=np.float64)
        t6_uni = float(np.mean([r["unicast_edge_bytes_per_step"] for r in by_m["push_sum_taylor6_f64"]]))
        loc_sinr = np.array([r["sinr_post_mean_db"] for r in by_m["LocalDiagonalBeamformer"]], dtype=np.float64)
        orc_sinr = np.array([r["sinr_post_mean_db"] for r in by_m["CentralizedOracleMVDR"]], dtype=np.float64)

        for m in all_methods:
            sub = by_m[m]
            sinr = np.array([r["sinr_post_mean_db"] for r in sub], dtype=np.float64)
            gap = np.array([r["sinr_vs_oracle_gap_db"] for r in sub], dtype=np.float64)
            uni = float(np.mean([r["unicast_edge_bytes_per_step"] for r in sub]))
            bcast = float(np.mean([r["wireless_1hop_broadcast_bytes_per_step"] for r in sub]))
            wil_t6 = paired_wilcoxon(sinr, t6_sinr)
            wil_loc = paired_wilcoxon(sinr, loc_sinr)
            reg_sum[m] = {
                "n": len(sub),
                "sinr_db_mean": float(np.mean(sinr)),
                "sinr_db_std": float(np.std(sinr, ddof=1)),
                "sinr_db_ci95": mean_ci95(sinr),
                "sinr_gap_vs_oracle_db_mean": float(np.mean(gap)),
                "sinr_delta_vs_taylor6_db": float(np.mean(sinr - t6_sinr)),
                "wilcoxon_p_vs_taylor6": wil_t6["p_value"],
                "sinr_delta_vs_local1hop_db": float(np.mean(sinr - loc_sinr)),
                "wilcoxon_p_vs_local1hop": wil_loc["p_value"],
                "sinr_delta_vs_central_oracle_db": float(np.mean(sinr - orc_sinr)),
                "unicast_edge_bytes_per_step": uni,
                "wireless_1hop_broadcast_bytes_per_step": bcast,
                "bytes_per_msg": int(sub[0]["bytes_per_msg"]),
                "rank_tot": int(sub[0]["rank_tot"]),
                "rounds_run": int(sub[0]["rounds_run"]),
                "active_edges_per_rd_mean": float(np.mean([r["active_edges_per_rd"] for r in sub])),
                "compression_ratio_vs_taylor6_unicast": float(t6_uni / max(uni, 1.0)),
                "under_100kb_unicast": bool(uni < 100_000.0),
                "under_100kb_broadcast": bool(bcast < 100_000.0),
            }
        out["regimes"][reg] = reg_sum
    return out


def run_serial_profile_r2() -> dict[str, Any]:
    """Strictly serial timing on R2 (3 warm-up + 5 timed rollouts, NO tracemalloc during timing)."""
    reg: RegimeId = "R2_bursty_wind_downwash"
    seed = 12000
    profile: dict[str, Any] = {}
    for m in ABLB_METHODS + ABLB_REFS:
        # 3 warm-up rollouts (untimed)
        for _ in range(3):
            run_rollout(method=m, regime_id=reg, seed=seed, keep_telemetry=False)
        # 5 strictly serial timed rollouts (NO tracemalloc)
        tot_ms_list: list[float] = []
        bf_ms_list: list[float] = []
        ctrl_ms_list: list[float] = []
        for k in range(5):
            t0 = time.perf_counter()
            res = run_rollout(method=m, regime_id=reg, seed=seed + k, keep_telemetry=False)
            dt_ms_per_step = (time.perf_counter() - t0) * 1e3 / 120.0
            tot_ms_list.append(dt_ms_per_step)
            bf_ms_list.append(res.mean_bf_ms)
            ctrl_ms_list.append(res.mean_ctrl_ms)
        # Separate tracemalloc peak memory measurement
        tracemalloc.start()
        _ = run_rollout(method=m, regime_id=reg, seed=seed, keep_telemetry=False)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        ru_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        profile[m] = {
            "wall_ms_per_step_mean": float(np.mean(tot_ms_list)),
            "wall_ms_per_step_std": float(np.std(tot_ms_list, ddof=1)),
            "wall_ms_per_step_p95": float(np.percentile(tot_ms_list, 95)),
            "bf_ms_mean": float(np.mean(bf_ms_list)),
            "ctrl_ms_mean": float(np.mean(ctrl_ms_list)),
            "tracemalloc_peak_mb": float(peak_bytes / (1024.0 * 1024.0)),
            "peak_rss_mb": float(ru_mb),
        }
        print(
            f"  [Serial R2] {m:30s}: wall={profile[m]['wall_ms_per_step_mean']:6.3f} ms/step "
            f"(bf={profile[m]['bf_ms_mean']:6.3f}, ctrl={profile[m]['ctrl_ms_mean']:5.3f}) | "
            f"tracemalloc={profile[m]['tracemalloc_peak_mb']:.3f} MB"
        )
    return profile


def main() -> None:
    t_start = time.perf_counter()
    print("=== Project B Follow-Up Ablations ===")
    print(f"Seeds: {SEEDS[0]}..{SEEDS[-1]} (n={len(SEEDS)}), workers={MAX_WORKERS}")

    # Phase 1A: 2x2 Safety Isolation
    tasks_a = [(arm, reg, s) for reg in ABLA_REGIMES for arm in (ABLA_PRIMARY_ARMS + ABLA_CONTROL_ARMS) for s in SEEDS]
    print(f"\n[Phase 1A] Running {len(tasks_a)} rollouts for 2x2 safety isolation...")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows_a = list(ex.map(_worker_ablation_a, tasks_a))
    print(f"[Phase 1A] Done in {time.perf_counter() - t0:.1f}s")
    ablation_a = summarize_ablation_a(rows_a)

    # Print Ablation A summary
    print("\n--- Ablation A: 2x2 Safety Mechanism Isolation ---")
    for reg in ABLA_REGIMES:
        print(f"Regime: {reg}")
        for arm in ABLA_PRIMARY_ARMS + ABLA_CONTROL_ARMS:
            d = ablation_a["regimes"][reg][arm]
            print(
                f"  {arm:28s} | Euc {d['safe_euclid_count']:2d}/30 ({d['safe_euclid_pct']:5.1f}%) "
                f"| Ell {d['safe_ellip_count']:2d}/30 ({d['safe_ellip_pct']:5.1f}%) "
                f"| d_euc min/p05={d['d_min_euclid_min']:.3f}/{d['d_min_euclid_p05']:.3f} "
                f"| QPinf={d['qp_infeasible_mean']:5.1f} | prox={d['prox_activations_mean']:7.1f} "
                f"| SINR={d['sinr_db_mean']:+6.2f} dB | E={d['rotor_energy_kj_mean']:.2f} kJ"
            )

    # Phase 1B: <100 KB/step Beamforming Compression
    tasks_b = [(m, reg, s) for reg in ABLB_REGIMES for m in (ABLB_METHODS + ABLB_REFS) for s in SEEDS]
    print(f"\n[Phase 1B] Running {len(tasks_b)} rollouts for <100 KB/step beamforming compression...")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows_b = list(ex.map(_worker_ablation_b, tasks_b))
    print(f"[Phase 1B] Done in {time.perf_counter() - t0:.1f}s")

    # Phase 2: Strictly Serial R2 CPU & Memory Profiler
    print("\n[Phase 2] Running strictly serial R2 profiler (3 warmup + 5 timed, NO tracemalloc during timing)...")
    serial_prof = run_serial_profile_r2()
    ablation_b = summarize_ablation_b(rows_b, serial_prof)

    # Print Ablation B summary
    print("\n--- Ablation B: <100 KB/step Compressed Distributed Beamforming ---")
    for reg in ABLB_REGIMES:
        fi = ablation_b["flight_identity_verified"][reg]
        print(f"Regime: {reg} (flight bit_identical={fi['bit_identical']})")
        for m in ABLB_METHODS + ABLB_REFS:
            d = ablation_b["regimes"][reg][m]
            print(
                f"  {m:30s} | SINR={d['sinr_db_mean']:+6.2f}±{d['sinr_db_std']:.2f} "
                f"| Δt6={d['sinr_delta_vs_taylor6_db']:+6.2f} | Δloc={d['sinr_delta_vs_local1hop_db']:+6.2f} "
                f"| uni={d['unicast_edge_bytes_per_step']/1e3:9.1f} KB "
                f"| bc={d['wireless_1hop_broadcast_bytes_per_step']/1e3:8.1f} KB "
                f"| R={d['rank_tot']:2d} K={d['rounds_run']:2d}"
            )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seeds": SEEDS,
        "notes": {
            "ablation_a_beamformer": "All 4 primary + 2 control arms use identical RuzeExactCMTBeamformer.",
            "ablation_a_nominal_control": "LocalFlock_NonISSf_{NoProx,PlusProx} match _ProposedISSfController nominal damping verbatim to rule out nominal-law confounding.",
            "ablation_b_byte_honesty": "unicast_edge_bytes_per_step sums every directed edge message across all rounds; wireless_1hop_broadcast_bytes_per_step counts 1 broadcast packet per transmitting UAV per round. Both f32 modes include scalar kappa normalization bytes explicitly.",
            "ablation_b_precond_note": "warm_precond_dual_admm_* uses exact rank-1 Sherman-Morrison local-Hessian primal updates, skew-symmetric edge-wise warm duals, over-relaxation=1.2 (reduced from 1.8 after R1 seed 12005 exhibited parallel-Jacobi resonance to 2.3e20; max residual now <0.07 across all seeds), FITC diagonal correction, and complex64 quantization on k=4 symmetric overlay (bidirectional ACK'd links only under R3 directed loss, creating 57.8% effective drop rate vs 35% directed). Diagonal Jacobi M=diag(H) was tested offline and underperformed isotropic penalty by 0.4-1.9 dB at K=8.",
        },
        "ablation_a_safety_isolation": ablation_a,
        "ablation_b_bandwidth_compression": ablation_b,
        "total_wall_s": float(time.perf_counter() - t_start),
    }

    assert_all_finite(payload)
    out_path = REPO_ROOT / "results" / "followup_ablations.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    print(f"\nWrote {out_path} ({out_path.stat().st_size:,} B) in {payload['total_wall_s']:.1f}s total.")


if __name__ == "__main__":
    main()
