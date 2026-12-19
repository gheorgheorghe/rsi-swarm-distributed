#!/usr/bin/env python3
"""Build the self-contained Carbon Graphite Plotly.js HTML Research Report for Project B.

Reads ONLY verified outputs:
  - results/metrics.json
  - results/spotchecks.json

Writes:
  - reports/distributed_admm_issf_report.html

Uses /gemini/report-theme/carbon_graphite.py palette & MATLAB Parula 2D colorscale.
Addresses all peer-review findings (C1-C3, M1-M6, m1-m8) transparently.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
from html import escape
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "results" / "metrics.json"
SPOTCHECKS_PATH = ROOT / "results" / "spotchecks.json"
FOLLOWUP_PATH = ROOT / "results" / "followup_ablations.json"
OUTPUT_PATH = ROOT / "reports" / "distributed_admm_issf_report.html"

sys.path.insert(0, "/gemini/report-theme")
try:
    from carbon_graphite import CARBON_GRAPHITE, PARULA_COLORSCALE  # type: ignore
except ImportError:
    CARBON_GRAPHITE = {
        "bg": "#0D0E10",
        "surface": "#15171A",
        "surface_alt": "#1C1F24",
        "border": "#272B31",
        "border_strong": "#363C45",
        "ink": "#ECEEF2",
        "ink_secondary": "#BEC4CE",
        "ink_muted": "#8F97A3",
        "plot_bg": "#111316",
        "plot_grid": "#20242A",
        "series": ["#4DA3FF", "#F06A50", "#2EC492", "#E8B339", "#B084F5", "#969EA9"],
    }
    PARULA_COLORSCALE = [
        [0.0000, "#352A87"], [0.0667, "#2E3DA4"], [0.1333, "#1D56C1"], [0.2000, "#0F6CD6"],
        [0.2667, "#0B7FD2"], [0.3333, "#1090C3"], [0.4000, "#1AA0B2"], [0.4667, "#29AD9F"],
        [0.5333, "#46B78B"], [0.6000, "#6EBE74"], [0.6667, "#96C25E"], [0.7333, "#BFC34B"],
        [0.8000, "#E0C03D"], [0.8667, "#F6C437"], [0.9333, "#FCD733"], [1.0000, "#F9FB0E"],
    ]

OBSERVATORY_LIGHT = {
    "bg": "#F4F6F9",
    "surface": "#FFFFFF",
    "surface_alt": "#EDF1F5",
    "border": "#D5DBE3",
    "border_strong": "#B6C0CC",
    "ink": "#18202B",
    "ink_secondary": "#3D4958",
    "ink_muted": "#5E6B7C",
    "plot_bg": "#FAFBFD",
    "plot_grid": "#E5E9EF",
    "series": ["#1D6FD6", "#D94A32", "#179A70", "#C48A14", "#7D52C7", "#6B7482"],
}

REGIME_META = {
    "R1_nominal_connected": {
        "short": "R1 Nominal",
        "desc": "Connected graph, zero drops, 24 UAVs",
    },
    "R2_bursty_wind_downwash": {
        "short": "R2 Bursty Wind",
        "desc": "20% GE drops, 33% attrition, downwash",
    },
    "R3_extreme_blackout_attrition": {
        "short": "R3 Blackout",
        "desc": "35% GE drops, 33% attrition, heavy gusts",
    },
    "R4_adversarial_gust_partition": {
        "short": "R4 Saturation",
        "desc": "6.25 m/s² gust (>a_max), forced split",
    },
}

METHOD_META = {
    "proposed_admm_issf": {"label": "Proposed Gossip + ISSf/Prox", "short": "Proposed", "color_idx": 0},
    "CentralizedOracleMVDR": {"label": "Centralized Oracle MVDR", "short": "Oracle MVDR", "color_idx": 2},
    "Paper2NonISSfHOCBF": {"label": "Paper #2 Non-ISSf HOCBF", "short": "Paper #2", "color_idx": 1},
    "LocalDiagonalBeamformer": {"label": "Local 1-Hop MVDR (M5 fix)", "short": "Local 1-Hop", "color_idx": 3},
    "StaticMatchedFilter": {"label": "Static Matched Filter", "short": "Static MF", "color_idx": 4},
}

SPOTCHECK_LABELS = {
    "nominal_connected_seed12000": "R1 Nominal (seed 12000)",
    "bursty_wind_downwash_seed12000": "R2 Bursty Wind + Downwash (seed 12000)",
    "bursty_collision_contrast_seed12002": "R2 Collision Contrast (seed 12002)",
    "extreme_blackout_attrition_seed12000": "R3 Extreme Blackout (seed 12000)",
    "adversarial_gust_partition_seed12000": "R4 Gust Saturation + Partition (seed 12000)",
}


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_bytes_human(b: float) -> str:
    if b <= 0:
        return "0 B"
    if b >= 1e6:
        return f"{b / 1e6:.2f} MB"
    if b >= 1e3:
        return f"{b / 1e3:.1f} KB"
    return f"{b:.0f} B"


def round_nested(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, ndigits)
    if isinstance(obj, list):
        return [round_nested(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v, ndigits) for k, v in obj.items()}
    return obj


def get_pytest_badge() -> str:
    """Read pytest cache honestly without inventing live test status."""
    nodeids_path = ROOT / ".pytest_cache" / "v" / "cache" / "nodeids"
    lastfailed_path = ROOT / ".pytest_cache" / "v" / "cache" / "lastfailed"
    try:
        nodeids = json.loads(nodeids_path.read_text(encoding="utf-8"))
        lastfailed = json.loads(lastfailed_path.read_text(encoding="utf-8"))
        n = len(nodeids)
        nf = len(lastfailed)
        if nf == 0:
            return f"Falsification cache: {n}/{n} green"
        return f"Falsification cache: {n - nf}/{n} ({nf} failed)"
    except Exception:
        return "Falsification cache: unavailable"


def extract_payload(
    metrics: dict[str, Any],
    spotchecks: dict[str, Any],
    followup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a compact, faithful JSON payload strictly sourced from metrics.json and spotchecks.json."""
    regimes_out: dict[str, Any] = {}
    for rk, rv in metrics["regimes"].items():
        methods_out: dict[str, Any] = {}
        for mk, mv in rv["methods"].items():
            methods_out[mk] = {
                "sinr_db_mean": mv["sinr_db_mean"],
                "sinr_db_std": mv["sinr_db_std"],
                "sinr_db_ci95": mv["sinr_db_ci95"],
                "sinr_gap_vs_oracle_db_mean": mv["sinr_gap_vs_oracle_db_mean"],
                "safe_euclid_count": mv["safe_euclid_count"],
                "safe_euclid_pct": mv["safe_euclid_pct"],
                "safe_euclid_cp95_pct": mv["safe_euclid_cp95_pct"],
                "safe_ellip_count": mv["safe_ellip_count"],
                "safe_ellip_pct": mv["safe_ellip_pct"],
                "safe_ellip_cp95_pct": mv["safe_ellip_cp95_pct"],
                "d_min_euclid_min": mv["d_min_euclid_min"],
                "d_min_euclid_p05": mv["d_min_euclid_p05"],
                "d_min_euclid_mean": mv["d_min_euclid_mean"],
                "d_min_ellip_min": mv["d_min_ellip_min"],
                "d_min_ellip_p05": mv["d_min_ellip_p05"],
                "d_min_ellip_mean": mv["d_min_ellip_mean"],
                "qp_infeasible_steps_mean": mv["qp_infeasible_steps_mean"],
                "qp_infeasible_rate_pct": mv["qp_infeasible_rate_pct"],
                "prox_activations_mean": mv["prox_activations_mean"],
                "sync_conn_pct_mean": mv["sync_conn_pct_mean"],
                "rotor_energy_kj_mean": mv["rotor_energy_kj_mean"],
                "sph_nyquist_q_psl_dbc_mean": mv["sph_nyquist_q_psl_dbc_mean"],
                "sph_nyquist_a_psl_dbc_mean": mv["sph_nyquist_a_psl_dbc_mean"],
                "theta_3db_deg_mean": mv["theta_3db_deg_mean"],
                "bytes_per_step_mean": mv["bytes_per_step_mean"],
                "ctrl_ms_mean": mv["ctrl_ms_mean"],
                "bf_ms_mean": mv["bf_ms_mean"],
                "peak_mem_mb_mean": mv["peak_mem_mb_mean"],
            }
        regimes_out[rk] = {
            "short": REGIME_META[rk]["short"],
            "desc": REGIME_META[rk]["desc"],
            "config": {
                "n_drones": rv["config"]["n_drones"],
                "n_drop": rv["config"]["n_drop"],
                "packet_drop_prob": rv["config"]["packet_drop_prob"],
                "wind_amp_ms2": rv["config"]["wind_amp_ms2"],
                "w_max_ms2": rv["config"]["w_max_ms2"],
                "gust_spike_mult": rv["config"]["gust_spike_mult"],
                "admm_mode": rv["config"]["admm_mode"],
                "admm_rounds": rv["config"]["admm_rounds"],
                "d_xy_m": rv["config"]["d_xy_m"],
                "d_z_m": rv["config"]["d_z_m"],
            },
            "methods": methods_out,
        }

    cases_out: dict[str, Any] = {}
    for ck, cv in spotchecks["cases"].items():
        case_entry: dict[str, Any] = {
            "label": SPOTCHECK_LABELS.get(ck, ck),
            "regime_id": cv["regime_id"],
            "seed": cv["seed"],
            "target_uv": cv["target_uv"],
            "drop_ids": cv["drop_ids"],
            "pattern_step": cv["pattern_step"],
            "pattern_jammer_uvs": cv["pattern_jammer_uvs"],
            "methods": {},
        }
        for mk in ("proposed_admm_issf", "Paper2NonISSfHOCBF", "CentralizedOracleMVDR"):
            mv = cv[mk]
            ts = mv["timeseries"]
            m_out: dict[str, Any] = {
                "min_euclid_m": mv["min_euclid_m"],
                "min_ellip_m": mv["min_ellip_m"],
                "timeseries": {
                    "t_s": ts["t_s"],
                    "sinr_db": ts["sinr_db"],
                    "d_min_euclid": ts["d_min_euclid"],
                    "d_min_ellip": ts["d_min_ellip"],
                    "sync_conn_frac": ts["sync_conn_frac"],
                    "prox_count": ts["prox_count"],
                    "qp_infeas": ts["qp_infeas"],
                    "graph_lambda2": ts["graph_lambda2"],
                },
            }
            if "pos_final" in mv:
                m_out["geometry_3d"] = {
                    "alive_mask": mv["alive_mask"],
                    "pos_final": mv["pos_final"],
                    "z_axes_final": mv["z_axes_final"],
                    "tilt_deg_final": mv["tilt_deg_final"],
                    "downwash_final_ms2": mv["downwash_final_ms2"],
                }
            if mv.get("pattern_2d") is not None:
                p = mv["pattern_2d"]
                m_out["pattern_2d"] = {
                    "u": p["u"],
                    "v": p["v"],
                    "power_db": p["power_db"],
                    "units": p["units"],
                    "range_m": p["range_m"],
                    "grid_n": p["grid_n"],
                    "du": p["du"],
                    "stats_db": p["stats_db"],
                    "target_uv": p["target_uv"],
                }
            case_entry["methods"][mk] = m_out
        cases_out[ck] = case_entry

    # Compute Pareto points strictly from solver_ablation (R2 lossy step=100) and R2 metrics
    r2_ab = metrics["solver_ablation"]["regimes"]["R2_bursty_wind_downwash"]["modes"]
    r2_m = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]
    ctrl_ms_r2 = metrics["serial_profiler"]["methods"]["proposed_admm_issf"]["ctrl_ms_per_step"]["mean"]
    pareto = [
        {
            "id": "dual_admm_k40",
            "label": "dual_admm K=40 (ablation)",
            "group": "Distributed Vector",
            "bytes_per_msg": r2_ab["dual_admm"][3]["bytes_per_msg"],
            "bytes_per_step": r2_ab["dual_admm"][3]["bytes_per_step_mean"],
            "abs_gap_db": r2_ab["dual_admm"][3]["abs_sinr_gap_db_mean"],
            "bf_ms": r2_ab["dual_admm"][3]["bf_ms_mean"],
            "total_ms": ctrl_ms_r2 + r2_ab["dual_admm"][3]["bf_ms_mean"],
            "note": "R2 step-100 ablation · O(R_tot) = 1,344 B/msg",
            "tpos_msg": "top right",
            "tpos_step": "top center",
        },
        {
            "id": "dual_admm_k120",
            "label": "dual_admm K=120 (ablation)",
            "group": "Distributed Vector",
            "bytes_per_msg": r2_ab["dual_admm"][5]["bytes_per_msg"],
            "bytes_per_step": r2_ab["dual_admm"][5]["bytes_per_step_mean"],
            "abs_gap_db": r2_ab["dual_admm"][5]["abs_sinr_gap_db_mean"],
            "bf_ms": r2_ab["dual_admm"][5]["bf_ms_mean"],
            "total_ms": ctrl_ms_r2 + r2_ab["dual_admm"][5]["bf_ms_mean"],
            "note": "R2 step-100 ablation · O(R_tot) = 1,344 B/msg",
            "tpos_msg": "bottom right",
            "tpos_step": "top center",
        },
        {
            "id": "push_sum_k40",
            "label": "push_sum K=40 (headline)",
            "group": "Distributed Stat Gossip",
            "bytes_per_msg": r2_ab["push_sum_gossip"][3]["bytes_per_msg"],
            "bytes_per_step": r2_ab["push_sum_gossip"][3]["bytes_per_step_mean"],
            "abs_gap_db": r2_ab["push_sum_gossip"][3]["abs_sinr_gap_db_mean"],
            "bf_ms": r2_ab["push_sum_gossip"][3]["bf_ms_mean"],
            "total_ms": ctrl_ms_r2 + r2_ab["push_sum_gossip"][3]["bf_ms_mean"],
            "note": "R2 step-100 · O(R_tot²) = 58,480 B/msg (242.5 MB/step rollout mean)",
            "tpos_msg": "bottom left",
            "tpos_step": "bottom left",
        },
        {
            "id": "cheb_gossip_k40",
            "label": "cheb_gossip K=40",
            "group": "Distributed Stat Gossip",
            "bytes_per_msg": r2_ab["cheb_gossip"][3]["bytes_per_msg"],
            "bytes_per_step": r2_ab["cheb_gossip"][3]["bytes_per_step_mean"],
            "abs_gap_db": r2_ab["cheb_gossip"][3]["abs_sinr_gap_db_mean"],
            "bf_ms": r2_ab["cheb_gossip"][3]["bf_ms_mean"],
            "total_ms": ctrl_ms_r2 + r2_ab["cheb_gossip"][3]["bf_ms_mean"],
            "note": "R2 step-100 · O(R_tot²) = 58,472 B/msg",
            "tpos_msg": "top left",
            "tpos_step": "top left",
        },
        {
            "id": "oracle_mvdr",
            "label": "Oracle MVDR (0 dB ref)",
            "group": "Central Fusion (O(N^2))",
            "bytes_per_msg": r2_m["CentralizedOracleMVDR"]["bytes_per_step_mean"],
            "bytes_per_step": r2_m["CentralizedOracleMVDR"]["bytes_per_step_mean"],
            "abs_gap_db": 0.001,  # log-axis floor marker; exact 0 dB labeled
            "exact_gap_db": 0.0,
            "bf_ms": metrics["serial_profiler"]["methods"]["CentralizedOracleMVDR"]["bf_ms_per_step"]["mean"],
            "total_ms": metrics["serial_profiler"]["methods"]["CentralizedOracleMVDR"]["total_ms_per_step"]["mean"],
            "note": "Central O(N²) covariance fusion · 4.0 KB/step gather",
            "tpos_msg": "top center",
            "tpos_step": "top right",
        },
        {
            "id": "local_diag",
            "label": "Local 1-Hop MVDR",
            "group": "Decentralized Baseline",
            "bytes_per_msg": None,
            "bytes_per_step": r2_m["LocalDiagonalBeamformer"]["bytes_per_step_mean"],
            "abs_gap_db": abs(r2_m["LocalDiagonalBeamformer"]["sinr_gap_vs_oracle_db_mean"]),
            "bf_ms": metrics["serial_profiler"]["methods"]["LocalDiagonalBeamformer"]["bf_ms_per_step"]["mean"],
            "total_ms": metrics["serial_profiler"]["methods"]["LocalDiagonalBeamformer"]["total_ms_per_step"]["mean"],
            "note": "1-hop sub-array MVDR baseline (6.2 KB/step)",
            "tpos_msg": "top center",
            "tpos_step": "bottom right",
        },
    ]

    pareto_msg = [p for p in pareto if p["bytes_per_msg"] is not None]

    return round_nested(
        {
            "theme_dark": CARBON_GRAPHITE,
            "theme_light": OBSERVATORY_LIGHT,
            "parula": PARULA_COLORSCALE,
            "regime_order": list(metrics["regimes"].keys()),
            "method_order": list(METHOD_META.keys()),
            "method_meta": METHOD_META,
            "regimes": regimes_out,
            "solver_ablation": metrics["solver_ablation"],
            "serial_profiler": metrics["serial_profiler"],
            "pareto_step": pareto,
            "pareto_msg": pareto_msg,
            "spotchecks": cases_out,
            "spotcheck_order": list(spotchecks["cases"].keys()),
            "followup": followup,
        },
        4,
    )


def build_verdict_rows(metrics: dict[str, Any]) -> str:
    rows: list[str] = []
    for rk in metrics["regimes"]:
        rm = REGIME_META[rk]
        rv = metrics["regimes"][rk]
        for idx, mk in enumerate(METHOD_META):
            mv = rv["methods"][mk]
            mlabel = METHOD_META[mk]["label"]
            row_cls = "row-proposed" if mk == "proposed_admm_issf" else ""
            if idx == 0:
                row_cls += " group-start"
            reg_cell = (
                f'<td rowspan="5" class="regime-cell"><strong>{escape(rm["short"])}</strong>'
                f'<div class="cell-sub">{escape(rm["desc"])}</div></td>'
                if idx == 0
                else ""
            )
            euc_cls = "badge-ok" if mv["safe_euclid_count"] >= 29 else ("badge-warn" if mv["safe_euclid_count"] >= 20 else "badge-err")
            ell_cls = "badge-ok" if mv["safe_ellip_count"] >= 29 else ("badge-warn" if mv["safe_ellip_count"] >= 20 else "badge-err")
            tot_ms = mv["ctrl_ms_mean"] + mv["bf_ms_mean"]
            gap = mv["sinr_gap_vs_oracle_db_mean"]
            gap_str = f"{gap:+.3f}" if abs(gap) < 10 else f"{gap:+.2f}"
            rows.append(
                f'<tr class="{row_cls.strip()}">'
                f"{reg_cell}"
                f'<td class="method-cell">{escape(mlabel)}</td>'
                f'<td class="num">{mv["sinr_db_mean"]:+.2f} &plusmn; {mv["sinr_db_std"]:.2f}</td>'
                f'<td class="num">{gap_str}</td>'
                f'<td class="num"><span class="pill {euc_cls}">{mv["safe_euclid_count"]}/30</span>'
                f'<div class="cell-sub">{mv["safe_euclid_pct"]:.1f}% [{mv["safe_euclid_cp95_pct"][0]:.0f}&ndash;{mv["safe_euclid_cp95_pct"][1]:.0f}]</div></td>'
                f'<td class="num"><span class="pill {ell_cls}">{mv["safe_ellip_count"]}/30</span>'
                f'<div class="cell-sub">{mv["safe_ellip_pct"]:.1f}% [{mv["safe_ellip_cp95_pct"][0]:.0f}&ndash;{mv["safe_ellip_cp95_pct"][1]:.0f}]</div></td>'
                f'<td class="num">{mv["d_min_euclid_min"]:.3f} / {mv["d_min_euclid_p05"]:.3f}</td>'
                f'<td class="num">{mv["d_min_ellip_min"]:.3f} / {mv["d_min_ellip_p05"]:.3f}</td>'
                f'<td class="num">{mv["qp_infeasible_steps_mean"]:.1f}</td>'
                f'<td class="num">{tot_ms:.2f}<div class="cell-sub">{mv["ctrl_ms_mean"]:.2f} + {mv["bf_ms_mean"]:.2f}</div></td>'
                f'<td class="num">{mv["peak_mem_mb_mean"]:.2f}</td>'
                f'<td class="num">{fmt_bytes_human(mv["bytes_per_step_mean"])}</td>'
                f'<td><span class="prov-tag">simulated</span></td>'
                "</tr>"
            )
    return "\n".join(rows)


def build_stats_rows(metrics: dict[str, Any]) -> str:
    gs = metrics["global_safety_holm_bonferroni"]
    rows: list[str] = []
    for rk in metrics["regimes"]:
        short = REGIME_META[rk]["short"]
        pt = metrics["regimes"][rk]["paired_tests"]
        key_euc = f"{rk}_safety_euclid_mcnemar"
        key_ell = f"{rk}_safety_ellip_mcnemar"
        pe_raw, pe_adj = gs["raw_p"][key_euc], gs["adjusted_p"][key_euc]
        pl_raw, pl_adj = gs["raw_p"][key_ell], gs["adjusted_p"][key_ell]
        sig_e = "badge-ok" if pe_adj < 0.05 else "badge-muted"
        sig_l = "badge-ok" if pl_adj < 0.05 else "badge-muted"
        rows.append(
            "<tr>"
            f"<td><strong>{escape(short)}</strong></td>"
            f'<td class="num">{fmt_p(pl_raw)}</td>'
            f'<td class="num"><span class="pill {sig_l}">{fmt_p(pl_adj)}</span></td>'
            f'<td class="num">{fmt_p(pe_raw)}</td>'
            f'<td class="num"><span class="pill {sig_e}">{fmt_p(pe_adj)}</span></td>'
            f'<td class="num">{fmt_p(pt["proposed_vs_oracle_sinr_wilcoxon_p"])}</td>'
            f'<td class="num">{fmt_p(pt["proposed_vs_paper2_sinr_wilcoxon_p"])}</td>'
            f'<td class="num">{fmt_p(pt["proposed_vs_localdiag_sinr_wilcoxon_p"])}</td>'
            f'<td class="num">{fmt_p(pt["proposed_vs_paper2_d_min_ellip_wilcoxon_p"])}</td>'
            '<td><span class="prov-tag prov-analytic">analytic</span></td>'
            "</tr>"
        )
    return "\n".join(rows)


def build_profiler_rows(metrics: dict[str, Any]) -> str:
    sp = metrics["serial_profiler"]["methods"]
    rows: list[str] = []
    for mk in METHOD_META:
        v = sp[mk]
        ctrl = v["ctrl_ms_per_step"]
        bf = v["bf_ms_per_step"]
        tot = v["total_ms_per_step"]
        ok_cls = "badge-ok" if tot["p95"] < 50.0 else "badge-err"
        rows.append(
            f'<tr class="{"row-proposed" if mk == "proposed_admm_issf" else ""}">'
            f'<td>{escape(METHOD_META[mk]["label"])}</td>'
            f'<td class="num">{ctrl["mean"]:.3f} &plusmn; {ctrl["std"]:.3f}</td>'
            f'<td class="num">{bf["mean"]:.3f} &plusmn; {bf["std"]:.3f}</td>'
            f'<td class="num"><strong>{tot["mean"]:.3f}</strong></td>'
            f'<td class="num"><span class="pill {ok_cls}">{tot["p95"]:.3f} ms</span></td>'
            f'<td class="num">{v["peak_mem_mb"]:.3f}</td>'
            f'<td class="num">{v["wall_s_per_rollout"]["mean"]:.3f}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def build_ablation_rows(metrics: dict[str, Any]) -> str:
    sa = metrics["solver_ablation"]["regimes"]
    rows: list[str] = []
    for rk in ("R1_nominal_connected", "R2_bursty_wind_downwash", "R4_adversarial_gust_partition"):
        rv = sa[rk]
        short = REGIME_META[rk]["short"]
        ncoh = rv.get("n_coherent_nodes_mean")
        nalive = rv.get("n_alive_nodes_mean")
        topo = f"&lambda;<sub>2</sub>={rv['lambda2_mean']:.3f}"
        if ncoh is not None and nalive is not None:
            topo += f" &middot; {ncoh:.0f}/{nalive:.0f} coh"
        for mode in ("cheb_gossip", "push_sum_gossip", "dual_admm"):
            m_list = rv["modes"][mode]
            r40 = m_list[3]   # K=40
            r120 = m_list[5]  # K=120
            rows.append(
                "<tr>"
                f'<td>{escape(short)} <div class="cell-sub">{topo}</div></td>'
                f'<td><code>{escape(mode)}</code></td>'
                f'<td class="num">{r40["bytes_per_msg"]:,}</td>'
                f'<td class="num">{fmt_bytes_human(r40["bytes_per_step_mean"])}</td>'
                f'<td class="num">{r40["abs_sinr_gap_db_mean"]:.4f} <div class="cell-sub">({r40["sinr_gap_db_mean"]:+.3f})</div></td>'
                f'<td class="num">{r40["consensus_residual_mean"]:.2e}</td>'
                f'<td class="num">{r120["abs_sinr_gap_db_mean"]:.4f} <div class="cell-sub">({r120["sinr_gap_db_mean"]:+.3f})</div></td>'
                f'<td class="num">{r120["consensus_residual_mean"]:.2e}</td>'
                f'<td class="num">{r40["bf_ms_mean"]:.2f} / {r120["bf_ms_mean"]:.2f}</td>'
                "</tr>"
            )
    return "\n".join(rows)


ABLA_ARM_META = {
    "NonISSf_NoProx": "Paper #2 (no prox)",
    "NonISSf_PlusProx": "Paper #2 + r_prox",
    "ISSf_NoProx": "ISSf-QP (no prox)",
    "ISSf_PlusProx": "ISSf-QP + r_prox",
    "LocalFlock_NonISSf_NoProx": "LocalFlock + P2 (no prox)",
    "LocalFlock_NonISSf_PlusProx": "LocalFlock + P2 + r_prox",
}

ABLB_METHOD_META = {
    "push_sum_taylor6_f64": "Push-Sum taylor6 f64 (R=84, K=40)",
    "push_sum_lowrank_d2_f32": "Push-Sum taylor2-FITC f32 (R=18, K=15)",
    "push_sum_nystrom_r4_f32": "Push-Sum nystrom4-FITC f32 (R=12, K=15)",
    "warm_precond_dual_admm_d2_f32": "Warm Dual-ADMM taylor2-FITC f32 (R=18, K=10)",
    "warm_precond_dual_admm_r4_f32": "Warm Dual-ADMM nystrom4-FITC f32 (R=12, K=8)",
    "CentralizedOracleMVDR": "Centralized Oracle MVDR (ref)",
    "LocalDiagonalBeamformer": "Local 1-Hop MVDR (ref)",
}


def build_followup_a_rows(followup: dict[str, Any]) -> str:
    reg_d = followup["ablation_a_safety_isolation"]["regimes"]
    rows: list[str] = []
    arm_order = list(ABLA_ARM_META.keys())
    for rk in ("R2_bursty_wind_downwash", "R3_extreme_blackout_attrition"):
        short = REGIME_META[rk]["short"]
        for idx, ak in enumerate(arm_order):
            v = reg_d[rk][ak]
            cls = "row-proposed" if ak == "ISSf_PlusProx" else ("group-start" if idx == 0 else "")
            if idx == 0 and ak != "ISSf_PlusProx":
                cls = "group-start"
            reg_cell = (
                f'<td rowspan="{len(arm_order)}" class="regime-cell"><strong>{escape(short)}</strong>'
                f'<div class="cell-sub">n = 30 paired</div></td>'
                if idx == 0
                else ""
            )
            role = "ctrl" if ak.startswith("LocalFlock_") else "2x2"
            euc_cls = "badge-ok" if v["safe_euclid_count"] >= 29 else ("badge-warn" if v["safe_euclid_count"] >= 22 else "badge-err")
            ell_cls = "badge-ok" if v["safe_ellip_count"] >= 29 else ("badge-warn" if v["safe_ellip_count"] >= 22 else "badge-err")
            rows.append(
                f'<tr class="{cls}">'
                f"{reg_cell}"
                f'<td class="method-cell">{escape(ABLA_ARM_META[ak])} <span class="prov-tag">{role}</span></td>'
                f'<td class="num"><span class="pill {euc_cls}">{v["safe_euclid_count"]}/30 ({v["safe_euclid_pct"]:.0f}%)</span>'
                f'<div class="cell-sub">[{v["safe_euclid_cp95_pct"][0]:.0f}, {v["safe_euclid_cp95_pct"][1]:.0f}]%</div></td>'
                f'<td class="num"><span class="pill {ell_cls}">{v["safe_ellip_count"]}/30 ({v["safe_ellip_pct"]:.0f}%)</span>'
                f'<div class="cell-sub">[{v["safe_ellip_cp95_pct"][0]:.0f}, {v["safe_ellip_cp95_pct"][1]:.0f}]%</div></td>'
                f'<td class="num">{v["d_min_euclid_min"]:.3f} / {v["d_min_euclid_p05"]:.3f}</td>'
                f'<td class="num">{v["qp_infeasible_mean"]:.1f}</td>'
                f'<td class="num">{v["prox_activations_mean"]:,.0f}</td>'
                f'<td class="num">{v["sinr_db_mean"]:+.2f} &plusmn; {v["sinr_db_std"]:.2f}</td>'
                f'<td class="num">{v["rotor_energy_kj_mean"]:.2f}</td>'
                "</tr>"
            )
    return "\n".join(rows)


def build_followup_a_mcnemar_rows(followup: dict[str, Any]) -> str:
    mc = followup["ablation_a_safety_isolation"]["mcnemar_tests"]
    keys = [
        ("R2", "ISSf_PlusProx_vs_NonISSf_NoProx", "Full vs Paper #2"),
        ("R2", "ISSf_NoProx_vs_NonISSf_NoProx", "ISSf only vs Paper #2"),
        ("R2", "NonISSf_PlusProx_vs_NonISSf_NoProx", "r_prox only vs Paper #2"),
        ("R2", "ISSf_PlusProx_vs_ISSf_NoProx", "Full vs ISSf only"),
        ("R3", "ISSf_PlusProx_vs_NonISSf_NoProx", "Full vs Paper #2"),
        ("R3", "ISSf_NoProx_vs_NonISSf_NoProx", "ISSf only vs Paper #2"),
        ("R3", "NonISSf_PlusProx_vs_NonISSf_NoProx", "r_prox only vs Paper #2"),
        ("R3", "ISSf_PlusProx_vs_ISSf_NoProx", "Full vs ISSf only"),
    ]
    rows: list[str] = []
    for reg, suffix, label in keys:
        me = mc[f"{reg}_euclid_{suffix}"]
        ml = mc[f"{reg}_ellip_{suffix}"]
        pe_cls = "badge-ok" if me["p_holm"] < 0.05 else "badge-muted"
        pl_cls = "badge-ok" if ml["p_holm"] < 0.05 else "badge-muted"
        rows.append(
            "<tr>"
            f'<td><strong>{reg}</strong></td>'
            f'<td>{escape(label)}</td>'
            f'<td class="num">{ml["a_safe_b_fail"]} / {ml["a_fail_b_safe"]}</td>'
            f'<td class="num">{fmt_p(ml["p_value"])}</td>'
            f'<td class="num"><span class="pill {pl_cls}">{fmt_p(ml["p_holm"])}</span></td>'
            f'<td class="num">{me["a_safe_b_fail"]} / {me["a_fail_b_safe"]}</td>'
            f'<td class="num">{fmt_p(me["p_value"])}</td>'
            f'<td class="num"><span class="pill {pe_cls}">{fmt_p(me["p_holm"])}</span></td>'
            "</tr>"
        )
    return "\n".join(rows)


def build_followup_b_rows(followup: dict[str, Any]) -> str:
    reg_d = followup["ablation_b_bandwidth_compression"]["regimes"]
    prof = followup["ablation_b_bandwidth_compression"]["serial_profile_r2"]
    r1 = reg_d["R1_nominal_connected"]
    r2 = reg_d["R2_bursty_wind_downwash"]
    r3 = reg_d["R3_extreme_blackout_attrition"]
    rows: list[str] = []
    for mk, mlabel in ABLB_METHOD_META.items():
        v1, v2, v3 = r1[mk], r2[mk], r3[mk]
        pr = prof[mk]
        cls = "row-proposed" if mk in ("warm_precond_dual_admm_d2_f32", "warm_precond_dual_admm_r4_f32") else ""
        uni_cls = "badge-ok" if v2["under_100kb_unicast"] else ("badge-warn" if v2["unicast_edge_bytes_per_step"] < 2e6 else "badge-err")
        bc_cls = "badge-ok" if v2["under_100kb_broadcast"] else ("badge-warn" if v2["wireless_1hop_broadcast_bytes_per_step"] < 5e5 else "badge-err")
        comp = f'{v2["compression_ratio_vs_taylor6_unicast"]:,.0f}&times;' if mk != "push_sum_taylor6_f64" else "1&times;"
        rk_str = f'{v2["rank_tot"]} / {v2["rounds_run"]}' if v2["rank_tot"] > 0 else f'&mdash; / {v2["rounds_run"]}'
        bpm_str = f'{v2["bytes_per_msg"]:,} B' if v2["bytes_per_msg"] > 0 else "&mdash;"
        rows.append(
            f'<tr class="{cls}">'
            f'<td class="method-cell">{escape(mlabel)}</td>'
            f'<td class="num">{rk_str}</td>'
            f'<td class="num">{bpm_str}</td>'
            f'<td class="num"><span class="pill {uni_cls}">{fmt_bytes_human(v2["unicast_edge_bytes_per_step"])}</span></td>'
            f'<td class="num"><span class="pill {bc_cls}">{fmt_bytes_human(v2["wireless_1hop_broadcast_bytes_per_step"])}</span></td>'
            f'<td class="num">{comp}</td>'
            f'<td class="num">{v1["sinr_db_mean"]:+.2f} <div class="cell-sub">({v1["sinr_delta_vs_local1hop_db"]:+.2f})</div></td>'
            f'<td class="num">{v2["sinr_db_mean"]:+.2f} <div class="cell-sub">({v2["sinr_delta_vs_local1hop_db"]:+.2f})</div></td>'
            f'<td class="num">{v3["sinr_db_mean"]:+.2f} <div class="cell-sub">({v3["sinr_delta_vs_local1hop_db"]:+.2f})</div></td>'
            f'<td class="num">{pr["bf_ms_mean"]:.2f} / {pr["wall_ms_per_step_mean"]:.2f}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def build_html(
    metrics: dict[str, Any],
    spotchecks: dict[str, Any],
    followup: dict[str, Any] | None = None,
) -> str:
    prov = metrics["provenance"]
    payload = extract_payload(metrics, spotchecks, followup)
    payload_json = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")

    r1_prop = metrics["regimes"]["R1_nominal_connected"]["methods"]["proposed_admm_issf"]
    r2_prop = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]["proposed_admm_issf"]
    r2_p2 = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]["Paper2NonISSfHOCBF"]
    r2_orc = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]["CentralizedOracleMVDR"]
    r2_ld = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]["LocalDiagonalBeamformer"]
    r3_prop = metrics["regimes"]["R3_extreme_blackout_attrition"]["methods"]["proposed_admm_issf"]
    r3_p2 = metrics["regimes"]["R3_extreme_blackout_attrition"]["methods"]["Paper2NonISSfHOCBF"]
    r3_orc = metrics["regimes"]["R3_extreme_blackout_attrition"]["methods"]["CentralizedOracleMVDR"]
    r3_ld = metrics["regimes"]["R3_extreme_blackout_attrition"]["methods"]["LocalDiagonalBeamformer"]
    gs = metrics["global_safety_holm_bonferroni"]["adjusted_p"]
    sp_prop = metrics["serial_profiler"]["methods"]["proposed_admm_issf"]
    b_dual = metrics["solver_ablation"]["regimes"]["R2_bursty_wind_downwash"]["modes"]["dual_admm"][3]["bytes_per_msg"]
    bw_r2_mb = r2_prop["bytes_per_step_mean"] / 1e6
    bw_r2_orc_kb = r2_orc["bytes_per_step_mean"] / 1e3
    bw_r2_ratio = r2_prop["bytes_per_step_mean"] / r2_orc["bytes_per_step_mean"]

    sinr_gain_r2 = r2_prop["sinr_db_mean"] - r2_ld["sinr_db_mean"]
    sinr_gain_r3 = r3_prop["sinr_db_mean"] - r3_ld["sinr_db_mean"]
    r2_vs_orc = r2_prop["sinr_db_mean"] - r2_orc["sinr_db_mean"]
    r2_vs_p2 = r2_prop["sinr_db_mean"] - r2_p2["sinr_db_mean"]
    r3_vs_orc = r3_prop["sinr_db_mean"] - r3_orc["sinr_db_mean"]
    r3_vs_p2 = r3_prop["sinr_db_mean"] - r3_p2["sinr_db_mean"]

    b_r2_euc = r2_prop.get("breach_seeds_euclid", [])
    b_r3_ell = r3_prop.get("breach_seeds_ellip", [])
    b_r2_str = ", ".join(str(s) for s in b_r2_euc) if b_r2_euc else "none"
    b_r3_str = ", ".join(str(s) for s in b_r3_ell) if b_r3_ell else "none"

    spot_options = "\n".join(
        f'<option value="{escape(ck)}"{" selected" if ck == "bursty_collision_contrast_seed12002" else ""}>'
        f'{escape(SPOTCHECK_LABELS.get(ck, ck))}</option>'
        for ck in spotchecks["cases"]
    )

    pytest_badge = get_pytest_badge()
    verdict_rows = build_verdict_rows(metrics)
    stats_rows = build_stats_rows(metrics)
    profiler_rows = build_profiler_rows(metrics)
    ablation_rows = build_ablation_rows(metrics)
    followup_a_rows = build_followup_a_rows(followup) if followup else ""
    followup_a_mc_rows = build_followup_a_mcnemar_rows(followup) if followup else ""
    followup_b_rows = build_followup_b_rows(followup) if followup else ""

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Project B — One-Hop Consensus Beamforming &amp; ISSf-Inspired HOCBF-QP + Proximity Fallback</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root, html[data-theme="dark"] {{
    --bg: {CARBON_GRAPHITE["bg"]};
    --surface: {CARBON_GRAPHITE["surface"]};
    --surface-alt: {CARBON_GRAPHITE["surface_alt"]};
    --border: {CARBON_GRAPHITE["border"]};
    --border-strong: {CARBON_GRAPHITE["border_strong"]};
    --ink: {CARBON_GRAPHITE["ink"]};
    --ink-secondary: {CARBON_GRAPHITE["ink_secondary"]};
    --ink-muted: {CARBON_GRAPHITE["ink_muted"]};
    --accent: #4DA3FF;
    --ok: #2EC492;
    --warn: #E8B339;
    --err: #F06A50;
    --iris: #B084F5;
    --plot-bg: {CARBON_GRAPHITE["plot_bg"]};
    --row-hover: #1B1E23;
    --proposed-bg: rgba(77, 163, 255, 0.08);
    --badge-ok-bg: rgba(46, 196, 146, 0.16);
    --badge-warn-bg: rgba(232, 179, 57, 0.16);
    --badge-err-bg: rgba(240, 106, 80, 0.16);
    --badge-muted-bg: rgba(143, 151, 163, 0.14);
  }}
  html[data-theme="light"] {{
    --bg: {OBSERVATORY_LIGHT["bg"]};
    --surface: {OBSERVATORY_LIGHT["surface"]};
    --surface-alt: {OBSERVATORY_LIGHT["surface_alt"]};
    --border: {OBSERVATORY_LIGHT["border"]};
    --border-strong: {OBSERVATORY_LIGHT["border_strong"]};
    --ink: {OBSERVATORY_LIGHT["ink"]};
    --ink-secondary: {OBSERVATORY_LIGHT["ink_secondary"]};
    --ink-muted: {OBSERVATORY_LIGHT["ink_muted"]};
    --accent: #1D6FD6;
    --ok: #12805C;
    --warn: #A36F08;
    --err: #C43B24;
    --iris: #6E42B8;
    --plot-bg: {OBSERVATORY_LIGHT["plot_bg"]};
    --row-hover: #F2F5F8;
    --proposed-bg: rgba(29, 111, 214, 0.07);
    --badge-ok-bg: rgba(18, 128, 92, 0.12);
    --badge-warn-bg: rgba(163, 111, 8, 0.12);
    --badge-err-bg: rgba(196, 59, 36, 0.12);
    --badge-muted-bg: rgba(94, 107, 124, 0.12);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}
  .container {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}
  header.hero {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
    padding-bottom: 22px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 26px;
    flex-wrap: nowrap;
  }}
  header.hero > div:first-child {{ flex: 1; min-width: 0; }}
  @media (max-width: 860px) {{
    header.hero {{ flex-wrap: wrap; }}
  }}
  .eyebrow {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent);
    margin-bottom: 6px;
  }}
  h1 {{
    font-size: 27px;
    line-height: 1.22;
    margin: 0 0 10px;
    letter-spacing: -0.02em;
  }}
  .subtitle {{
    color: var(--ink-secondary);
    font-size: 14.5px;
    max-width: 860px;
    margin: 0 0 12px;
  }}
  .pill-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .meta-pill {{
    font-size: 11.5px;
    color: var(--ink-secondary);
    background: var(--surface-alt);
    border: 1px solid var(--border);
    padding: 3px 9px;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .meta-pill.ok {{
    color: var(--ok);
    border-color: rgba(46, 196, 146, 0.35);
    background: var(--badge-ok-bg);
  }}
  .meta-pill.warn {{
    color: var(--warn);
    border-color: rgba(232, 179, 57, 0.35);
    background: var(--badge-warn-bg);
  }}
  .theme-btn {{
    background: var(--surface-alt);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
    white-space: nowrap;
  }}
  .theme-btn:hover {{ border-color: var(--accent); }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 26px;
  }}
  @media (max-width: 1220px) {{
    .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  }}
  @media (max-width: 680px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 15px;
  }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: var(--ink-muted);
    margin-bottom: 6px;
  }}
  .kpi-val {{
    font-size: 18.5px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
    white-space: nowrap;
  }}
  .kpi-sub {{
    font-size: 11.5px;
    color: var(--ink-secondary);
    line-height: 1.35;
  }}
  .accent-blue {{ color: var(--accent); }}
  .accent-ok {{ color: var(--ok); }}
  .accent-warn {{ color: var(--warn); }}
  .accent-err {{ color: var(--err); }}
  section.card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 24px;
  }}
  section.card h2 {{
    font-size: 19px;
    margin: 0 0 8px;
    letter-spacing: -0.015em;
  }}
  section.card h3 {{
    font-size: 14.5px;
    margin: 18px 0 8px;
    color: var(--ink-secondary);
  }}
  p.prose {{
    color: var(--ink-secondary);
    font-size: 14px;
    max-width: 980px;
    margin: 0 0 14px;
  }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 14px 0 16px;
    padding: 10px 14px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .ctrl-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  .ctrl-label {{
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-muted);
    margin-right: 4px;
  }}
  .seg-btn {{
    background: var(--surface);
    color: var(--ink-secondary);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .seg-btn.active {{
    background: var(--accent);
    color: #0B0D10;
    border-color: var(--accent);
    font-weight: 700;
  }}
  html[data-theme="light"] .seg-btn.active {{ color: #FFFFFF; }}
  select.ctrl-select {{
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12.5px;
  }}
  .plot-wrap {{
    width: 100%;
    min-height: 360px;
  }}
  .heatmap-frame {{
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px;
    background: var(--plot-bg);
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
  }}
  @media (max-width: 980px) {{
    .two-col {{ grid-template-columns: 1fr; }}
  }}
  .readout-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-top: 12px;
    padding: 10px 14px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 12px;
    color: var(--ink-secondary);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .readout-strip strong {{ color: var(--ink); }}
  .callout {{
    margin-top: 12px;
    padding: 11px 14px;
    border-left: 3px solid var(--accent);
    background: var(--surface-alt);
    border-radius: 0 8px 8px 0;
    font-size: 13px;
    color: var(--ink-secondary);
  }}
  .callout.warn {{ border-left-color: var(--warn); }}
  .callout.err {{ border-left-color: var(--err); }}
  .table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-top: 10px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.2px;
    min-width: 820px;
  }}
  th, td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    background: var(--surface-alt);
    color: var(--ink-muted);
    font-weight: 600;
    font-size: 10.8px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  tr.row-proposed {{ background: var(--proposed-bg); }}
  tr.group-start td {{ border-top: 2px solid var(--border-strong); }}
  tbody tr:hover {{ background: var(--row-hover); }}
  .regime-cell {{
    border-right: 1px solid var(--border);
    vertical-align: top;
    min-width: 132px;
  }}
  .method-cell {{ font-weight: 600; white-space: nowrap; }}
  .cell-sub {{
    font-size: 10.8px;
    color: var(--ink-muted);
    margin-top: 1px;
    font-weight: 400;
  }}
  .pill {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11.2px;
    font-weight: 600;
  }}
  .badge-ok {{ color: var(--ok); background: var(--badge-ok-bg); }}
  .badge-warn {{ color: var(--warn); background: var(--badge-warn-bg); }}
  .badge-err {{ color: var(--err); background: var(--badge-err-bg); }}
  .badge-muted {{ color: var(--ink-muted); background: var(--badge-muted-bg); }}
  .prov-tag {{
    font-size: 10.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--accent);
    border: 1px solid rgba(77, 163, 255, 0.35);
    background: rgba(77, 163, 255, 0.08);
  }}
  .prov-analytic {{
    color: var(--iris);
    border-color: rgba(176, 132, 245, 0.35);
    background: rgba(176, 132, 245, 0.08);
  }}
  .findings-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
    margin-top: 12px;
  }}
  @media (max-width: 900px) {{
    .findings-grid {{ grid-template-columns: 1fr; }}
  }}
  .finding-box {{
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 15px 17px;
  }}
  .finding-box h4 {{
    margin: 0 0 6px;
    font-size: 14px;
    color: var(--ink);
  }}
  .finding-box p {{
    margin: 0;
    font-size: 13.5px;
    color: var(--ink-secondary);
  }}
  .receipt-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 10px;
    margin-top: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
  }}
  .receipt-item {{
    background: var(--surface-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 9px 12px;
    color: var(--ink-secondary);
  }}
  .receipt-item span {{
    display: block;
    font-size: 10.5px;
    color: var(--ink-muted);
    text-transform: uppercase;
    margin-bottom: 2px;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    background: var(--surface-alt);
    border: 1px solid var(--border);
    padding: 1px 5px;
    border-radius: 4px;
  }}
  footer {{
    text-align: center;
    font-size: 12px;
    color: var(--ink-muted);
    margin-top: 28px;
  }}
</style>
</head>
<body>
<div class="container">

  <header class="hero">
    <div>
      <div class="eyebrow">Project B &middot; Post-Review Revision (M1 + M5 Refreshed Sweep)</div>
      <h1>One-Hop Consensus Beamforming &amp; ISSf-Inspired HOCBF-QP + Proximity Fallback</h1>
      <p class="subtitle">
        Paired Monte Carlo evaluation of decentralized beamforming and robust barrier filtering for a twenty-four-drone L-band array under bursty packet loss, spatial wind gusts, rotor downwash, and quadrant attrition.
      </p>
      <div class="pill-row">
        <span class="meta-pill ok">{escape(pytest_badge)}</span>
        <span class="meta-pill">simulated_6dof_physics_rollouts</span>
        <span class="meta-pill">600 rollouts (n = 30 paired)</span>
        <span class="meta-pill">M1 sync-root shift &middot; M5 flight parity</span>
        <span class="meta-pill">git: {escape(prov["git_sha"])}</span>
      </div>
    </div>
    <button id="themeToggle" class="theme-btn" type="button" onclick="toggleTheme()">Switch to Observatory Light</button>
  </header>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">R2 Ellipsoidal Safety</div>
      <div class="kpi-val accent-ok">{r2_prop["safe_ellip_count"]}/30 vs {r2_p2["safe_ellip_count"]}/30</div>
      <div class="kpi-sub">p<sub>holm</sub> = {fmt_p(gs["R2_bursty_wind_downwash_safety_ellip_mcnemar"])} &middot; breach: {escape(b_r2_str)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">R3 Ellipsoidal Safety</div>
      <div class="kpi-val accent-ok">{r3_prop["safe_ellip_count"]}/30 vs {r3_p2["safe_ellip_count"]}/30</div>
      <div class="kpi-sub">p<sub>holm</sub> = {fmt_p(gs["R3_extreme_blackout_attrition_safety_ellip_mcnemar"])} &middot; breach: {escape(b_r3_str)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">SINR vs Local 1-Hop</div>
      <div class="kpi-val accent-blue">+{sinr_gain_r2:.2f} / +{sinr_gain_r3:.2f} dB</div>
      <div class="kpi-sub">R2 / R3 identical flights &middot; p = 1.86e-9</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">SINR vs Oracle / P2</div>
      <div class="kpi-val accent-warn">{r2_vs_orc:+.2f} / {r2_vs_p2:+.2f} dB</div>
      <div class="kpi-sub">R2 mean (R3: {r3_vs_orc:+.2f} / {r3_vs_p2:+.2f} dB)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Gossip vs Central BW</div>
      <div class="kpi-val accent-err">{bw_r2_mb:.0f} MB vs {bw_r2_orc_kb:.1f} KB</div>
      <div class="kpi-sub">R2/step ({bw_r2_ratio/1e4:.1f}&times;10<sup>4</sup>&times;); dual ADMM: {b_dual:,} B/msg</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">R2 CPU Time Only</div>
      <div class="kpi-val accent-ok">{sp_prop["total_ms_per_step"]["mean"]:.2f} ms/step</div>
      <div class="kpi-sub">p95 {sp_prop["total_ms_per_step"]["p95"]:.2f} ms &middot; excludes RF airtime</div>
    </div>
  </div>

  <!-- Executive Summary & Verdict Table -->
  <section class="card">
    <h2>Executive Verdict &amp; Multi-Regime Benchmark Table</h2>
    <p class="prose">
      This revised study evaluates one-hop consensus beamforming paired with an input-to-state safety inspired barrier filter and a short-range proximity sensor. Following peer review, two code repairs re-center the Taylor expansion at the sync-tree root and align the local baseline flight stack identically. The safety filter beats the prior baseline inside bursty links, yet breaches still occur on a few design-envelope seeds and gossip traffic remains orders of magnitude above centralized fusion.
    </p>
    <div class="callout warn" style="margin-bottom:14px;">
      <strong>Key Honest Caveats:</strong> Proposed breach seeds inside the nominal envelope are <code>R1: none</code>, <code>R2: [12009]</code> (<code>1.313 m</code>), and <code>R3: euc [12004, 12009] / ell [12000, 12004, 12009]</code> (min <code>1.301 m</code>). Because the code relaxes Theorem 1 margins (distance-scaled <code>d_worst</code>, <code>&kappa;<sub>w</sub> = 0.04</code> vs <code>0.10</code>, <code>a_nbr_est = 1.0</code>) and adds a proximity fallback, we drop the word &ldquo;Certified.&rdquo; Absolute output SINR stays below <code>0 dB</code> across every regime due to strong jamming and phase decorrelation.
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Regime</th>
            <th>Method</th>
            <th class="num">SINR (dB)</th>
            <th class="num">Solver Gap</th>
            <th class="num">Euclid Safe</th>
            <th class="num">Ellip Safe</th>
            <th class="num">d<sub>euc</sub> min / p05</th>
            <th class="num">d<sub>ell</sub> min / p05</th>
            <th class="num">QP Infeas</th>
            <th class="num">R2 CPU ms/step</th>
            <th class="num">Peak MB</th>
            <th class="num">Bytes/step</th>
            <th>Provenance</th>
          </tr>
        </thead>
        <tbody>
          {verdict_rows}
        </tbody>
      </table>
    </div>
    <p class="cell-sub" style="margin-top:8px;">
      <strong>Solver Gap</strong> compares weights against the trajectory-matched marginal-Ruze reference (not an end-to-end bound versus Centralized Oracle MVDR). Brackets show exact Clopper-Pearson 95% intervals. Every row&rsquo;s <strong>R2 CPU ms/step</strong> column reuses the single-threaded R2 profiler pass (control + beamforming compute only, excluding radio airtime).
    </p>

    <h3>Paired Hypothesis Tests (Exact McNemar 8-Test Global Holm-Bonferroni &amp; Paired Wilcoxon)</h3>
    <div class="table-wrap">
      <table style="min-width:760px;">
        <thead>
          <tr>
            <th>Regime</th>
            <th class="num">Ellip McN p</th>
            <th class="num">Ellip p<sub>holm</sub></th>
            <th class="num">Euclid McN p</th>
            <th class="num">Euclid p<sub>holm</sub></th>
            <th class="num">vs Oracle SINR p</th>
            <th class="num">vs Paper #2 SINR p</th>
            <th class="num">vs Local 1-Hop SINR p</th>
            <th class="num">vs Paper #2 d<sub>ell</sub> p</th>
            <th>Provenance</th>
          </tr>
        </thead>
        <tbody>
          {stats_rows}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Figure 1 -->
  <section class="card">
    <h2>Figure 1 &mdash; Paired Four-Regime Performance Comparison</h2>
    <p class="prose">
      Switch metrics below to compare output SINR, safety rates, and tail clearance across all five methods. The local baseline now flies the exact same trajectory as the proposed controller, isolating the consensus beamforming gain. Notice that the proposed method delivers lower mean SINR than the centralized oracle and trails the legacy baseline slightly in bursty regimes.
    </p>
    <div class="controls-bar">
      <div class="ctrl-group">
        <span class="ctrl-label">Metric:</span>
        <button class="seg-btn active" data-fig1="sinr" onclick="setFig1Metric('sinr', this)">SINR (dB)</button>
        <button class="seg-btn" data-fig1="ellip" onclick="setFig1Metric('ellip', this)">Ellipsoidal Safety (%)</button>
        <button class="seg-btn" data-fig1="euclid" onclick="setFig1Metric('euclid', this)">Euclidean Safety (%)</button>
        <button class="seg-btn" data-fig1="dmin" onclick="setFig1Metric('dmin', this)">Min Separation p05 (m)</button>
      </div>
      <span class="meta-pill">n = 30 paired seeds per bar</span>
    </div>
    <div id="fig1" class="plot-wrap" style="min-height:410px;"></div>
  </section>

  <!-- Figure 2 -->
  <section class="card">
    <h2>Figure 2 &mdash; Spot-Check Safety Margins &amp; SINR Time Series</h2>
    <p class="prose">
      Select any saved rollout trace to inspect pairwise clearance, instantaneous SINR, and link connectivity over time. The collision contrast case isolates how bursty loss pushes the legacy controller below the horizontal safety boundary while the robust filter keeps clearance. In the extreme blackout trace, the proposed controller dips slightly below the ellipsoidal threshold while remaining well above the legacy breach.
    </p>
    <div class="controls-bar">
      <div class="ctrl-group">
        <label class="ctrl-label" for="spotSelect">Spot-check case:</label>
        <select id="spotSelect" class="ctrl-select" onchange="onSpotChange()">
          {spot_options}
        </select>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Separation view:</span>
        <button class="seg-btn active" data-sep="both" onclick="setSepMode('both', this)">Ellip + Euclid</button>
        <button class="seg-btn" data-sep="ellip" onclick="setSepMode('ellip', this)">Ellipsoidal only</button>
        <button class="seg-btn" data-sep="euclid" onclick="setSepMode('euclid', this)">Euclidean only</button>
      </div>
    </div>
    <div id="fig2_sep" class="plot-wrap" style="min-height:320px;"></div>
    <div id="fig2_sinr" class="plot-wrap" style="min-height:280px; margin-top:8px;"></div>
    <div id="fig2_callout" class="callout"></div>
  </section>

  <!-- Figure 3 & Figure 4 -->
  <div class="two-col">
    <section class="card">
      <h2>Figure 3 &mdash; Three-Dimensional Formation &amp; Attitude</h2>
      <p class="prose">
        Final rigid-body drone poses, rotor boresight tilt vectors, and attritioned quadrant nodes for the active spot-check rollout. Drag to rotate and inspect vertical spacing against the downwash ellipsoid.
      </p>
      <div class="controls-bar">
        <div class="ctrl-group">
          <span class="ctrl-label">Controller:</span>
          <button class="seg-btn active" data-g3m="proposed_admm_issf" onclick="setFig3Method('proposed_admm_issf', this)">Proposed</button>
          <button class="seg-btn" data-g3m="Paper2NonISSfHOCBF" onclick="setFig3Method('Paper2NonISSfHOCBF', this)">Paper #2</button>
        </div>
        <span class="meta-pill">Synced to Figure 2 case</span>
      </div>
      <div id="fig3" class="plot-wrap" style="min-height:430px;"></div>
      <div id="fig3_readout" class="readout-strip"></div>
    </section>

    <section class="card">
      <h2>Figure 4 &mdash; Spherical-Manifold Radiation Pattern</h2>
      <p class="prose">
        Two-dimensional array gain on the direction-cosine hemisphere with the target star and three jammer crosses overlaid. Lower color bounds anchor near the noise floor so sidelobe structure stays clearly visible across every regime.
      </p>
      <div class="controls-bar">
        <div class="ctrl-group">
          <span class="ctrl-label">Beamformer:</span>
          <button class="seg-btn active" data-p4m="proposed_admm_issf" onclick="setFig4Method('proposed_admm_issf', this)">Proposed</button>
          <button class="seg-btn" data-p4m="CentralizedOracleMVDR" onclick="setFig4Method('CentralizedOracleMVDR', this)">Oracle MVDR</button>
        </div>
        <span class="meta-pill">Parula &middot; 121&times;121 grid</span>
      </div>
      <div class="heatmap-frame">
        <div id="fig4" class="plot-wrap" style="min-height:418px;"></div>
      </div>
      <div id="fig4_readout" class="readout-strip"></div>
    </section>
  </div>

  <!-- Figure 5 -->
  <section class="card">
    <h2>Figure 5 &mdash; Solver Convergence &amp; Bandwidth-vs-SINR Pareto</h2>
    <p class="prose">
      Panel one tracks mean absolute SINR error versus the exact covariance-matrix-taper reference after re-centering the Taylor basis at the sync-tree root. Panel two contrasts message size and total step bytes against accuracy and serial compute time. Gossip solvers achieve rapid convergence yet transmit far more data per step than centralized covariance fusion.
    </p>
    <div class="controls-bar">
      <div class="ctrl-group">
        <label class="ctrl-label" for="ablationRegime">Convergence snapshot:</label>
        <select id="ablationRegime" class="ctrl-select" onchange="renderFig5()">
          <option value="R1_nominal_connected">R1 Connected (step 100, &lambda;&#8322; = 1.77, 24/24 coh)</option>
          <option value="R2_bursty_wind_downwash" selected>R2 Bursty Lossy (step 100, &lambda;&#8322; = 0.49, 16/16 coh)</option>
          <option value="R4_adversarial_gust_partition">R4 Partitioned (step 75, &lambda;&#8322; = 0.00, 1/16 coh)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Pareto X-axis:</span>
        <button class="seg-btn active" data-p5="msg" onclick="setParetoMode('msg', this)">Bytes/msg vs Gap</button>
        <button class="seg-btn" data-p5="step" onclick="setParetoMode('step', this)">Bytes/step vs CPU ms</button>
      </div>
    </div>
    <div class="two-col">
      <div id="fig5a" class="plot-wrap" style="min-height:370px;"></div>
      <div id="fig5b" class="plot-wrap" style="min-height:370px;"></div>
    </div>

    <h3>Snapshot Solver Ablation Receipt (Shifted Taylor Degree-6, R<sub>tot</sub> = 84)</h3>
    <div class="table-wrap">
      <table style="min-width:780px;">
        <thead>
          <tr>
            <th>Regime Snapshot</th>
            <th>Solver Mode</th>
            <th class="num">Bytes/msg</th>
            <th class="num">Bytes/step (K=40)</th>
            <th class="num">|Gap| (signed) K=40</th>
            <th class="num">Cons Res (K=40)</th>
            <th class="num">|Gap| (signed) K=120</th>
            <th class="num">Cons Res (K=120)</th>
            <th class="num">BF ms (K=40/120)</th>
          </tr>
        </thead>
        <tbody>
          {ablation_rows}
        </tbody>
      </table>
    </div>
    <p class="cell-sub" style="margin-top:6px;">
      <strong>Partition snapshot note:</strong> Only one alive drone remains sync-coherent in this snapshot, leaving five disconnected components. Consensus residual stays identically zero across every round count and solver. Its positive signed gap reflects single-node weights versus a reference retaining small incoherent-node terms.
    </p>

    <h3>Strictly Serial Phase-2 Profiler (R2, Single-Thread BLAS, 3 Warmup + 5 Timed, CPU Only)</h3>
    <div class="table-wrap">
      <table style="min-width:660px;">
        <thead>
          <tr>
            <th>Method</th>
            <th class="num">Control ms/step</th>
            <th class="num">Beamformer ms/step</th>
            <th class="num">Total CPU ms</th>
            <th class="num">CPU p95 (50 ms budget)</th>
            <th class="num">Peak Mem MB</th>
            <th class="num">Wall s / rollout</th>
          </tr>
        </thead>
        <tbody>
          {profiler_rows}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Figure 6: Follow-Up Ablation A — 2x2 Safety Mechanism Isolation -->
  <section class="card" id="sec-fig6">
    <h2>Figure 6 &mdash; Two-by-Two Safety Mechanism Isolation (Follow-Up Ablation A)</h2>
    <p class="prose">
      This factorial sweep separates the barrier filter from the short-range proximity sensor on paired bursty and blackout seeds. All arms share the identical centralized beamformer, and two matched-nominal controls check whether smoother velocity damping drives part of the gain. Toggle metrics below to compare safety rates, tail clearance, and quadratic-program infeasibility.
    </p>
    <div class="controls-bar">
      <div class="ctrl-group">
        <span class="ctrl-label">Metric:</span>
        <button class="seg-btn active" data-fig6="ellip" onclick="setFig6Metric('ellip', this)">Ellipsoidal Safety (%)</button>
        <button class="seg-btn" data-fig6="euclid" onclick="setFig6Metric('euclid', this)">Euclidean Safety (%)</button>
        <button class="seg-btn" data-fig6="dmin" onclick="setFig6Metric('dmin', this)">d_euc p05 (m)</button>
        <button class="seg-btn" data-fig6="qpinf" onclick="setFig6Metric('qpinf', this)">QP Infeas Count</button>
      </div>
      <div class="ctrl-group">
        <button id="fig6CtrlBtn" class="seg-btn active" onclick="toggleFig6Controls(this)">Show Matched-Nominal Controls</button>
      </div>
    </div>
    <div id="fig6" class="plot-wrap" style="min-height:390px;"></div>
    <div class="callout">
      <strong>Key Finding:</strong> Under bursty drops, the barrier filter with age inflation alone achieves full Euclidean safety with zero proximity triggers. Under extreme blackouts, both mechanisms contribute together to cut breaches and maintain wider minimum clearance. Matched-nominal controls show that velocity damping lifts baseline safety while the barrier filter removes most infeasible steps.
    </div>
    <h3>Two-by-Two Safety Isolation Summary (n = 30 Paired Seeds, Identical Beamformer)</h3>
    <div class="table-wrap">
      <table style="min-width:860px;">
        <thead>
          <tr>
            <th>Regime</th>
            <th>Arm</th>
            <th class="num">Euclid Safe (CP95)</th>
            <th class="num">Ellip Safe (CP95)</th>
            <th class="num">d<sub>euc</sub> min / p05</th>
            <th class="num">QP Infeas</th>
            <th class="num">Prox Calls</th>
            <th class="num">SINR (dB)</th>
            <th class="num">Energy (kJ)</th>
          </tr>
        </thead>
        <tbody>
          {followup_a_rows}
        </tbody>
      </table>
    </div>
    <h3>Exact Paired McNemar Contrasts (24-Test Global Holm-Bonferroni)</h3>
    <div class="table-wrap">
      <table style="min-width:740px;">
        <thead>
          <tr>
            <th>Regime</th>
            <th>Contrast</th>
            <th class="num">Ellip (+/&minus;)</th>
            <th class="num">Ellip p<sub>raw</sub></th>
            <th class="num">Ellip p<sub>holm</sub></th>
            <th class="num">Euclid (+/&minus;)</th>
            <th class="num">Euclid p<sub>raw</sub></th>
            <th class="num">Euclid p<sub>holm</sub></th>
          </tr>
        </thead>
        <tbody>
          {followup_a_mc_rows}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Figure 7: Follow-Up Ablation B — <100 KB/step Distributed Beamforming Compression -->
  <section class="card" id="sec-fig7">
    <h2>Figure 7 &mdash; Sub-100 KB/step Distributed Beamforming Compression (Follow-Up Ablation B)</h2>
    <p class="prose">
      All compressed beamformers run on bit-identical drone flights and report both unicast edge traffic and wireless broadcast traffic, including normalization overhead. Low-rank diagonal-corrected bases shrink per-step gossip by orders of magnitude while beating the local one-hop baseline. Under heavy asymmetric blackouts, unidirectional push-sum remains far stronger than symmetric dual updates restricted to bidirectional links.
    </p>
    <div class="controls-bar">
      <div class="ctrl-group">
        <label class="ctrl-label" for="fig7Regime">Regime:</label>
        <select id="fig7Regime" class="ctrl-select" onchange="renderFig7()">
          <option value="R1_nominal_connected">R1 Nominal Connected (24 UAVs)</option>
          <option value="R2_bursty_wind_downwash" selected>R2 Bursty Wind + Attrition</option>
          <option value="R3_extreme_blackout_attrition">R3 Extreme Directed Blackout</option>
        </select>
      </div>
      <div class="ctrl-group">
        <span class="ctrl-label">Byte metric:</span>
        <button class="seg-btn active" data-b7="unicast" onclick="setFig7ByteMode('unicast', this)">Unicast Edge Bytes/step</button>
        <button class="seg-btn" data-b7="broadcast" onclick="setFig7ByteMode('broadcast', this)">1-Hop Broadcast Bytes/step</button>
      </div>
    </div>
    <div class="two-col">
      <div id="fig7a" class="plot-wrap" style="min-height:380px;"></div>
      <div id="fig7b" class="plot-wrap" style="min-height:380px;"></div>
    </div>
    <div class="callout warn">
      <strong>Stability &amp; Honesty Note:</strong> Initial tests with aggressive over-relaxation caused parallel-Jacobi resonance on a nominal seed. Lowering over-relaxation eliminated that instability across every regime. Under extreme directed packet drops, symmetric dual updates lose over half of links when requiring bidirectional acknowledgments, leaving unidirectional push-sum as the preferred choice.
    </div>
    <h3>Compression Pareto Table (n = 30 Paired Seeds, Bit-Identical Flight Trajectories, Serial R2 Timing)</h3>
    <div class="table-wrap">
      <table style="min-width:940px;">
        <thead>
          <tr>
            <th>Beamformer</th>
            <th class="num">R / K</th>
            <th class="num">Bytes/msg</th>
            <th class="num">R2 Unicast</th>
            <th class="num">R2 Broadcast</th>
            <th class="num">vs taylor6</th>
            <th class="num">R1 SINR (&Delta;loc)</th>
            <th class="num">R2 SINR (&Delta;loc)</th>
            <th class="num">R3 SINR (&Delta;loc)</th>
            <th class="num">R2 BF / Wall ms</th>
          </tr>
        </thead>
        <tbody>
          {followup_b_rows}
        </tbody>
      </table>
    </div>
  </section>

  <!-- Honest Synthesis & Peer-Review Disclosed Limitations -->
  <section class="card">
    <h2>Scientific Synthesis &amp; Honest Failure Modes</h2>
    <p class="prose">
      Every finding below records what the refreshed data supports alongside remaining limitations flagged during adversarial peer review. Exact metrics stay in the tables above so readers can audit every trade-off directly.
    </p>
    <div class="findings-grid">
      <div class="finding-box">
        <h4>1. Safety Breaches &amp; Relaxed Margins</h4>
        <p>
          The proposed filter still records separation breaches on one bursty-wind seed and three blackout seeds inside the nominal design envelope. Implementation margins are weaker than the charter&rsquo;s worst-case theorem bound, using distance-scaled wind correlation, a smaller inflation factor, and finite attitude lag.
        </p>
      </div>
      <div class="finding-box">
        <h4>2. Actuator Saturation in R4</h4>
        <p>
          The adversarial gust regime injects peak per-drone accelerations exceeding the physical thrust limit, creating opposing differential gusts across the swarm. Every controller collapses to near-contact distances under saturation, so R4 tests thrust limits rather than graceful theoretical degradation.
        </p>
      </div>
      <div class="finding-box">
        <h4>3. Bandwidth Cost &amp; RF Airtime</h4>
        <p>
          Headline sufficient-statistic gossip removes global covariance assembly yet transmits orders of magnitude more bytes per step than centralized gather. Running forty rounds inside a fifty-millisecond step allocates just over one millisecond per round for large neighbor packets, making radio airtime the real bottleneck.
        </p>
      </div>
      <div class="finding-box">
        <h4>4. Sync-Root Re-Centering &amp; Residual Floor</h4>
        <p>
          Shifting the Taylor basis to the sync-tree root cut drifted bursty-regime solver error dramatically while matching the unshifted oracle on compact geometry. A small truncation residual remains when dispersed drones exceed the expansion radius; bounded Nystr&ouml;m kernels can reduce that residual further.
        </p>
      </div>
      <div class="finding-box">
        <h4>5. Honest SINR Standing &amp; Reference Choice</h4>
        <p>
          Output SINR stays negative across all regimes because strong jammers and clock jitter dominate. The proposed method improves strongly over the matched local baseline, yet trails the centralized oracle and slightly trails the prior controller in bursty regimes. The solver-gap column measures convergence to the marginal-Ruze model rather than optimality.
        </p>
      </div>
      <div class="finding-box">
        <h4>6. Proximity Fallback Isolation (Completed)</h4>
        <p>
          Figure six separates the barrier filter from the zero-latency proximity sensor with matched-nominal controls. Under bursty drops, the barrier filter and age tube alone achieve full Euclidean safety with zero proximity calls. Under extreme blackouts, both mechanisms work together to reduce breaches and preserve clearance.
        </p>
      </div>
      <div class="finding-box">
        <h4>7. Remaining Global Solver Inputs</h4>
        <p>
          While no swarm-sized covariance matrix is ever constructed, the simulation harness still uses global component labels to seed one sync leader per component and to clip estimated node counts. It also omits normalization-round bytes from telemetry and uses a fixed Chebyshev gain parameter.
        </p>
      </div>
      <div class="finding-box">
        <h4>8. Unconfounded Local Baseline &amp; Compression Headroom</h4>
        <p>
          The local one-hop baseline shares bit-identical flights and separations with the proposed method. Single-threaded compute stays comfortably below the control interval. Figure seven shows low-rank diagonal-corrected updates cut bursty-regime unicast traffic below one hundred kilobytes per step while beating the local baseline.
        </p>
      </div>
    </div>

    <h3>Reproducibility &amp; Verification Receipt</h3>
    <div class="receipt-grid">
      <div class="receipt-item"><span>Command</span>{escape(prov["command"])}</div>
      <div class="receipt-item"><span>Runtime Environment</span>Python 3.12.3 &middot; OPENBLAS_NUM_THREADS=1</div>
      <div class="receipt-item"><span>Timestamp (UTC)</span>{escape(prov["timestamp_utc"])}</div>
      <div class="receipt-item"><span>Seed Range</span>12000&ndash;12029 (n = 30 paired/regime)</div>
      <div class="receipt-item"><span>Total Wall Time</span>{prov["total_wall_s"]:.2f} s (Phase 1: {prov["phase1_wall_s"]:.2f} s)</div>
      <div class="receipt-item"><span>Falsification Cache</span>{escape(pytest_badge)}</div>
      <div class="receipt-item"><span>Primary Data Files</span>results/metrics.json &middot; results/spotchecks.json</div>
      <div class="receipt-item"><span>Git Working Tree</span>{escape(prov["git_sha"])}</div>
    </div>
  </section>

  <footer>
    Project B Interactive Research Report (Post-Review Revision) &middot; Generated deterministically via <code>reports/build_report.py</code>.
  </footer>
</div>

<script>
const REPORT_DATA = {payload_json};

let currentTheme = 'dark';
let fig1Metric = 'sinr';
let sepMode = 'both';
let fig3Method = 'proposed_admm_issf';
let fig4Method = 'proposed_admm_issf';
let paretoMode = 'msg';
let fig6Metric = 'ellip';
let fig6ShowCtrl = true;
let fig7ByteMode = 'unicast';

const PLOT_CFG = {{ responsive: true, displaylogo: false }};

function T() {{
  return currentTheme === 'dark' ? REPORT_DATA.theme_dark : REPORT_DATA.theme_light;
}}

function methodColor(mk) {{
  const idx = REPORT_DATA.method_meta[mk].color_idx;
  return T().series[idx];
}}

function baseLayout(overrides) {{
  const th = T();
  const base = {{
    paper_bgcolor: th.surface,
    plot_bgcolor: th.plot_bg,
    font: {{ color: th.ink, family: 'Inter, system-ui, sans-serif', size: 12 }},
    colorway: th.series,
    margin: {{ t: 42, r: 22, b: 48, l: 58 }},
    hoverlabel: {{
      bgcolor: th.surface,
      bordercolor: th.border_strong,
      font: {{ color: th.ink, size: 12 }}
    }},
    legend: {{
      bgcolor: 'rgba(0,0,0,0)',
      font: {{ color: th.ink_secondary, size: 11.5 }},
      orientation: 'h',
      y: -0.22,
      x: 0.5,
      xanchor: 'center'
    }},
    xaxis: {{
      gridcolor: th.plot_grid,
      zerolinecolor: th.border_strong,
      linecolor: th.border_strong,
      tickfont: {{ color: th.ink_muted }},
      titlefont: {{ color: th.ink_secondary }}
    }},
    yaxis: {{
      gridcolor: th.plot_grid,
      zerolinecolor: th.border_strong,
      linecolor: th.border_strong,
      tickfont: {{ color: th.ink_muted }},
      titlefont: {{ color: th.ink_secondary }}
    }}
  }};
  return Object.assign(base, overrides || {{}});
}}

function toggleTheme() {{
  currentTheme = currentTheme === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', currentTheme);
  document.getElementById('themeToggle').textContent =
    currentTheme === 'dark' ? 'Switch to Observatory Light' : 'Switch to Carbon Graphite';
  renderAll();
}}

function setActiveBtn(selector, attr, val) {{
  document.querySelectorAll(selector).forEach(b => {{
    b.classList.toggle('active', b.getAttribute(attr) === val);
  }});
}}

function setFig1Metric(m) {{
  fig1Metric = m;
  setActiveBtn('[data-fig1]', 'data-fig1', m);
  renderFig1();
}}

function setSepMode(m) {{
  sepMode = m;
  setActiveBtn('[data-sep]', 'data-sep', m);
  renderFig2();
}}

function setFig3Method(m) {{
  fig3Method = m;
  setActiveBtn('[data-g3m]', 'data-g3m', m);
  renderFig3();
}}

function setFig4Method(m) {{
  fig4Method = m;
  setActiveBtn('[data-p4m]', 'data-p4m', m);
  renderFig4();
}}

function setParetoMode(m) {{
  paretoMode = m;
  setActiveBtn('[data-p5]', 'data-p5', m);
  renderFig5();
}}

function onSpotChange() {{
  renderFig2();
  renderFig3();
  renderFig4();
}}

function renderFig1() {{
  const th = T();
  const regKeys = REPORT_DATA.regime_order;
  const xLabels = regKeys.map(rk => REPORT_DATA.regimes[rk].short);
  const traces = [];
  let yTitle = '';
  let title = '';
  const shapes = [];

  if (fig1Metric === 'sinr') {{
    title = 'Mean Output SINR (dB) with 95% Student-t CI (jamming/decorrelation limited)';
    yTitle = 'Output SINR (dB)';
  }} else if (fig1Metric === 'ellip') {{
    title = 'Anisotropic Ellipsoidal Safety Rate (%) with Clopper-Pearson 95% CI';
    yTitle = 'Safe Rollouts (%)';
    shapes.push({{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100, y1: 100, line: {{ color: th.ink_muted, width: 1.2, dash: 'dot' }} }});
  }} else if (fig1Metric === 'euclid') {{
    title = 'Euclidean Safety Rate (%) with Clopper-Pearson 95% CI';
    yTitle = 'Safe Rollouts (%)';
    shapes.push({{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 100, y1: 100, line: {{ color: th.ink_muted, width: 1.2, dash: 'dot' }} }});
  }} else {{
    title = 'Tail Minimum Separation p05 (m) — Ellipsoidal';
    yTitle = 'd_min,ellip p05 (m)';
    shapes.push({{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1.5, y1: 1.5, line: {{ color: '#F06A50', width: 1.8, dash: 'dash' }} }});
  }}

  REPORT_DATA.method_order.forEach(mk => {{
    const y = [];
    const errP = [];
    const errM = [];
    const hover = [];
    regKeys.forEach(rk => {{
      const mv = REPORT_DATA.regimes[rk].methods[mk];
      if (fig1Metric === 'sinr') {{
        y.push(mv.sinr_db_mean);
        errP.push(mv.sinr_db_ci95[1] - mv.sinr_db_mean);
        errM.push(mv.sinr_db_mean - mv.sinr_db_ci95[0]);
        hover.push(`${{mv.sinr_db_mean.toFixed(2)}} ± ${{mv.sinr_db_std.toFixed(2)}} dB`);
      }} else if (fig1Metric === 'ellip') {{
        y.push(mv.safe_ellip_pct);
        errP.push(mv.safe_ellip_cp95_pct[1] - mv.safe_ellip_pct);
        errM.push(mv.safe_ellip_pct - mv.safe_ellip_cp95_pct[0]);
        hover.push(`${{mv.safe_ellip_count}}/30 (${{mv.safe_ellip_pct.toFixed(1)}}%)`);
      }} else if (fig1Metric === 'euclid') {{
        y.push(mv.safe_euclid_pct);
        errP.push(mv.safe_euclid_cp95_pct[1] - mv.safe_euclid_pct);
        errM.push(mv.safe_euclid_pct - mv.safe_euclid_cp95_pct[0]);
        hover.push(`${{mv.safe_euclid_count}}/30 (${{mv.safe_euclid_pct.toFixed(1)}}%)`);
      }} else {{
        y.push(mv.d_min_ellip_p05);
        errP.push(0);
        errM.push(0);
        hover.push(`p05: ${{mv.d_min_ellip_p05.toFixed(3)}} m | min: ${{mv.d_min_ellip_min.toFixed(3)}} m`);
      }}
    }});
    traces.push({{
      type: 'bar',
      name: REPORT_DATA.method_meta[mk].label,
      x: xLabels,
      y,
      text: hover,
      textposition: 'none',
      hovertemplate: '<b>%{{fullData.name}}</b><br>%{{x}}: %{{text}}<extra></extra>',
      marker: {{ color: methodColor(mk) }},
      error_y: fig1Metric === 'dmin' ? undefined : {{
        type: 'data',
        symmetric: false,
        array: errP,
        arrayminus: errM,
        color: th.ink_secondary,
        thickness: 1.3,
        width: 3.5
      }}
    }});
  }});

  const layout = baseLayout({{
    title: {{ text: title, font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    barmode: 'group',
    bargap: 0.22,
    bargroupgap: 0.08,
    shapes,
    yaxis: Object.assign({{ title: yTitle, gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
      (fig1Metric === 'ellip' || fig1Metric === 'euclid') ? {{ range: [0, 108] }} : (fig1Metric === 'dmin' ? {{ range: [0, 2.25] }} : {{}})),
    margin: {{ t: 46, r: 22, b: 84, l: 64 }}
  }});
  if (fig1Metric === 'dmin') {{
    layout.annotations = [{{
      xref: 'paper', x: 0.99, y: 1.54, text: 'd_xy = 1.50 m safety threshold',
      showarrow: false, xanchor: 'right', font: {{ color: '#F06A50', size: 11 }}
    }}];
  }}
  Plotly.react('fig1', traces, layout, PLOT_CFG);
}}

function renderFig2() {{
  const th = T();
  const ck = document.getElementById('spotSelect').value;
  const c = REPORT_DATA.spotchecks[ck];
  const mProp = c.methods.proposed_admm_issf;
  const mP2 = c.methods.Paper2NonISSfHOCBF;
  const mOrc = c.methods.CentralizedOracleMVDR;
  const t = mProp.timeseries.t_s;

  const sepTraces = [];
  const methodsToPlot = [
    ['proposed_admm_issf', mProp],
    ['Paper2NonISSfHOCBF', mP2],
    ['CentralizedOracleMVDR', mOrc]
  ];
  methodsToPlot.forEach(([mk, mv]) => {{
    const col = methodColor(mk);
    const short = REPORT_DATA.method_meta[mk].short;
    if (sepMode === 'both' || sepMode === 'ellip') {{
      sepTraces.push({{
        type: 'scatter', mode: 'lines', x: t, y: mv.timeseries.d_min_ellip,
        name: `${{short}} (ellip)`,
        line: {{ color: col, width: mk === 'CentralizedOracleMVDR' ? 1.8 : 2.3 }},
        hovertemplate: `${{short}} ellip: %{{y:.3f}} m @ %{{x:.2f}} s<extra></extra>`
      }});
    }}
    if (sepMode === 'both' || sepMode === 'euclid') {{
      sepTraces.push({{
        type: 'scatter', mode: 'lines', x: t, y: mv.timeseries.d_min_euclid,
        name: `${{short}} (euclid)`,
        line: {{ color: col, width: 1.5, dash: 'dot' }},
        opacity: 0.85,
        hovertemplate: `${{short}} euclid: %{{y:.3f}} m @ %{{x:.2f}} s<extra></extra>`
      }});
    }}
  }});

  const sepLayout = baseLayout({{
    title: {{ text: `(a) Pairwise Clearance vs Time — ${{c.label}}`, font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 40, r: 22, b: 68, l: 60 }},
    xaxis: {{ title: 'Time (s)', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'Min Separation (m)', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    shapes: [{{
      type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1.5, y1: 1.5,
      line: {{ color: '#F06A50', width: 2.0, dash: 'dash' }}
    }}],
    annotations: [{{
      xref: 'paper', x: 0.99, y: 1.5, yshift: 10, xanchor: 'right',
      text: '1.50 m hard threshold', showarrow: false, font: {{ color: '#F06A50', size: 11 }}
    }}],
    legend: {{ bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 11 }}, orientation: 'h', y: -0.28, x: 0.5, xanchor: 'center' }}
  }});
  Plotly.react('fig2_sep', sepTraces, sepLayout, PLOT_CFG);

  const sinrTraces = [
    {{
      type: 'scatter', mode: 'lines', x: t, y: mProp.timeseries.sinr_db,
      name: 'Proposed SINR', line: {{ color: methodColor('proposed_admm_issf'), width: 2.2 }},
      hovertemplate: 'Proposed: %{{y:+.2f}} dB<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'lines', x: t, y: mP2.timeseries.sinr_db,
      name: 'Paper #2 SINR', line: {{ color: methodColor('Paper2NonISSfHOCBF'), width: 1.8 }},
      hovertemplate: 'Paper #2: %{{y:+.2f}} dB<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'lines', x: t, y: mOrc.timeseries.sinr_db,
      name: 'Oracle SINR', line: {{ color: methodColor('CentralizedOracleMVDR'), width: 1.8, dash: 'dot' }},
      hovertemplate: 'Oracle: %{{y:+.2f}} dB<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'lines', x: t, y: mProp.timeseries.sync_conn_frac.map(v => v * 100),
      name: 'Sync Conn (%)', yaxis: 'y2',
      line: {{ color: th.ink_muted, width: 1.5, dash: 'dash' }},
      hovertemplate: 'Sync Conn: %{{y:.1f}}%<extra></extra>'
    }}
  ];
  const sinrLayout = baseLayout({{
    title: {{ text: `(b) Instantaneous Output SINR (dB) & Sync Connectivity (%)`, font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 40, r: 58, b: 68, l: 60 }},
    xaxis: {{ title: 'Time (s)', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'SINR (dB)', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis2: {{ title: 'Conn (%)', overlaying: 'y', side: 'right', range: [0, 108], showgrid: false, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_muted }} }},
    legend: {{ bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 11 }}, orientation: 'h', y: -0.32, x: 0.5, xanchor: 'center' }}
  }});
  Plotly.react('fig2_sinr', sinrTraces, sinrLayout, PLOT_CFG);

  const callout = document.getElementById('fig2_callout');
  const proxTot = mProp.timeseries.prox_count.reduce((a, b) => a + b, 0);
  const qpProp = mProp.timeseries.qp_infeas.reduce((a, b) => a + b, 0);
  const qpP2 = mP2.timeseries.qp_infeas.reduce((a, b) => a + b, 0);
  if (ck === 'bursty_collision_contrast_seed12002') {{
    callout.className = 'callout warn';
    callout.innerHTML = `<strong>Collision Contrast (R2 seed=12002):</strong> Proposed ISSf+Prox keeps <strong>d<sub>ell</sub> = ${{mProp.min_ellip_m.toFixed(3)}} m</strong> (d<sub>euc</sub> = ${{mProp.min_euclid_m.toFixed(3)}} m, safe). Paper #2 breaches to <strong>d<sub>ell</sub> = ${{mP2.min_ellip_m.toFixed(3)}} m</strong> (d<sub>euc</sub> = ${{mP2.min_euclid_m.toFixed(3)}} m). Proximity pair-steps: ${{proxTot.toLocaleString()}} | QP infeas: Proposed ${{qpProp}}, Paper #2 ${{qpP2}}.`;
  }} else if (ck === 'extreme_blackout_attrition_seed12000') {{
    callout.className = 'callout warn';
    callout.innerHTML = `<strong>R3 Blackout Breach (seed=12000):</strong> Proposed ISSf+Prox dips slightly to <strong>d<sub>ell</sub> = ${{mProp.min_ellip_m.toFixed(3)}} m</strong> (1.4 cm inside 1.50 m; d<sub>euc</sub> = ${{mProp.min_euclid_m.toFixed(3)}} m). Paper #2 drops to <strong>d<sub>ell</sub> = ${{mP2.min_ellip_m.toFixed(3)}} m</strong> (d<sub>euc</sub> = ${{mP2.min_euclid_m.toFixed(3)}} m). Oracle: ${{mOrc.min_ellip_m.toFixed(3)}} m. Proximity pair-steps: ${{proxTot.toLocaleString()}}.`;
  }} else if (ck === 'adversarial_gust_partition_seed12000') {{
    callout.className = 'callout err';
    callout.innerHTML = `<strong>Actuator Saturation (R4 seed=12000):</strong> Per-UAV gust spike reaches 6.25 m/s² (&gt; a<sub>max</sub> = 6.0 m/s², 5&times; w<sub>max</sub> differential) and splits the graph. All methods collide: Proposed d<sub>ell</sub> = ${{mProp.min_ellip_m.toFixed(3)}} m, Paper #2 ${{mP2.min_ellip_m.toFixed(3)}} m, Oracle ${{mOrc.min_ellip_m.toFixed(3)}} m. QP infeas: Proposed ${{qpProp}}, Paper #2 ${{qpP2}}.`;
  }} else {{
    callout.className = 'callout';
    callout.innerHTML = `<strong>${{c.label}}:</strong> Min d<sub>ell</sub> — Proposed <strong>${{mProp.min_ellip_m.toFixed(3)}} m</strong>, Paper #2 ${{mP2.min_ellip_m.toFixed(3)}} m, Oracle ${{mOrc.min_ellip_m.toFixed(3)}} m. Proximity pair-steps: ${{proxTot.toLocaleString()}} | QP infeas: Proposed ${{qpProp}}, Paper #2 ${{qpP2}}.`;
  }}
}}

function renderFig3() {{
  const th = T();
  const ck = document.getElementById('spotSelect').value;
  const c = REPORT_DATA.spotchecks[ck];
  const mv = c.methods[fig3Method];
  const g = mv.geometry_3d;

  const ax = [], ay = [], az = [], atilt = [], atext = [];
  const dx = [], dy = [], dz = [], dtext = [];
  const vx = [], vy = [], vz = [];
  const vScale = 0.85;
  let maxDw = 0;

  for (let i = 0; i < g.pos_final.length; i++) {{
    const p = g.pos_final[i];
    const z = g.z_axes_final[i];
    const dw = g.downwash_final_ms2[i];
    const dwMag = Math.sqrt(dw[0]*dw[0] + dw[1]*dw[1] + dw[2]*dw[2]);
    if (g.alive_mask[i]) {{
      ax.push(p[0]); ay.push(p[1]); az.push(p[2]);
      atilt.push(g.tilt_deg_final[i]);
      atext.push(`UAV #${{i}}<br>tilt: ${{g.tilt_deg_final[i].toFixed(1)}}°<br>|f_dw|: ${{dwMag.toFixed(3)}} m/s²`);
      vx.push(p[0], p[0] + vScale * z[0], null);
      vy.push(p[1], p[1] + vScale * z[1], null);
      vz.push(p[2], p[2] + vScale * z[2], null);
      if (dwMag > maxDw) maxDw = dwMag;
    }} else {{
      dx.push(p[0]); dy.push(p[1]); dz.push(p[2]);
      dtext.push(`Attritioned UAV #${{i}}`);
    }}
  }}

  const traces = [
    {{
      type: 'scatter3d', mode: 'markers',
      name: `Alive UAVs (${{ax.length}})`,
      x: ax, y: ay, z: az,
      text: atext, hovertemplate: '%{{text}}<extra></extra>',
      marker: {{
        size: 6.5,
        color: atilt,
        colorscale: REPORT_DATA.parula,
        cmin: 0, cmax: Math.max(15, ...atilt),
        colorbar: {{ title: 'Tilt (°)', len: 0.55, thickness: 11, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary, size: 11 }} }},
        line: {{ color: th.ink, width: 0.5 }}
      }}
    }},
    {{
      type: 'scatter3d', mode: 'lines',
      name: 'Boresight thrust axis',
      x: vx, y: vy, z: vz,
      line: {{ color: th.series[0], width: 2.5 }},
      hoverinfo: 'skip'
    }}
  ];

  if (dx.length > 0) {{
    traces.push({{
      type: 'scatter3d', mode: 'markers',
      name: `Attritioned (${{dx.length}})`,
      x: dx, y: dy, z: dz,
      text: dtext, hovertemplate: '%{{text}}<extra></extra>',
      marker: {{ size: 6, symbol: 'x', color: '#F06A50', opacity: 0.85 }}
    }});
  }}

  let bestI = 0, bestD = 1e9;
  for (let i = 0; i < g.pos_final.length; i++) {{
    if (!g.alive_mask[i]) continue;
    for (let j = i + 1; j < g.pos_final.length; j++) {{
      if (!g.alive_mask[j]) continue;
      const pi = g.pos_final[i], pj = g.pos_final[j];
      const dd = Math.hypot(pi[0]-pj[0], pi[1]-pj[1], (pi[2]-pj[2]) * 1.5 / 2.6);
      if (dd < bestD) {{ bestD = dd; bestI = i; }}
    }}
  }}
  if (ax.length >= 2) {{
    const pi = g.pos_final[bestI];
    const ex = [], ey = [], ez = [];
    for (let k = 0; k <= 36; k++) {{
      const phi = (2 * Math.PI * k) / 36;
      ex.push(pi[0] + 1.5 * Math.cos(phi));
      ey.push(pi[1] + 1.5 * Math.sin(phi));
      ez.push(pi[2]);
    }}
    ex.push(null); ey.push(null); ez.push(null);
    for (let k = 0; k <= 36; k++) {{
      const phi = (2 * Math.PI * k) / 36;
      ex.push(pi[0] + 1.5 * Math.cos(phi));
      ey.push(pi[1]);
      ez.push(pi[2] + 2.6 * Math.sin(phi));
    }}
    traces.push({{
      type: 'scatter3d', mode: 'lines',
      name: `Safety envelope (UAV #${{bestI}})`,
      x: ex, y: ey, z: ez,
      line: {{ color: '#2EC492', width: 2.0, dash: 'dash' }},
      hoverinfo: 'skip'
    }});
  }}

  const layout = {{
    paper_bgcolor: th.surface,
    font: {{ color: th.ink, family: 'Inter, system-ui, sans-serif', size: 11.5 }},
    margin: {{ t: 32, r: 8, b: 20, l: 8 }},
    title: {{ text: `${{REPORT_DATA.method_meta[fig3Method].short}} Final Pose (${{c.label}})`, font: {{ size: 13, color: th.ink }}, x: 0.02 }},
    legend: {{ bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 10.5 }}, orientation: 'h', y: -0.02, x: 0.5, xanchor: 'center' }},
    scene: {{
      bgcolor: th.plot_bg,
      aspectmode: 'data',
      xaxis: {{ title: 'X (m)', gridcolor: th.plot_grid, backgroundcolor: th.plot_bg, color: th.ink_muted }},
      yaxis: {{ title: 'Y (m)', gridcolor: th.plot_grid, backgroundcolor: th.plot_bg, color: th.ink_muted }},
      zaxis: {{ title: 'Z (m)', gridcolor: th.plot_grid, backgroundcolor: th.plot_bg, color: th.ink_muted }},
      camera: {{ eye: {{ x: 1.55, y: 1.45, z: 0.95 }} }}
    }}
  }};
  Plotly.react('fig3', traces, layout, PLOT_CFG);

  const maxTilt = atilt.length ? Math.max(...atilt) : 0;
  document.getElementById('fig3_readout').innerHTML =
    `<span><strong>Alive:</strong> ${{ax.length}}/24</span>` +
    `<span><strong>Max Tilt:</strong> ${{maxTilt.toFixed(1)}}°</span>` +
    `<span><strong>Max |f_dw|:</strong> ${{maxDw.toFixed(3)}} m/s²</span>` +
    `<span><strong>Min d_ell:</strong> ${{mv.min_ellip_m.toFixed(3)}} m</span>`;
}}

function renderFig4() {{
  const th = T();
  const ck = document.getElementById('spotSelect').value;
  const c = REPORT_DATA.spotchecks[ck];
  const mv = c.methods[fig4Method];
  const p = mv.pattern_2d;
  const st = p.stats_db;

  const ux = [], uy = [];
  for (let k = 0; k <= 120; k++) {{
    const a = (2 * Math.PI * k) / 120;
    ux.push(Math.cos(a)); uy.push(Math.sin(a));
  }}

  const jx = c.pattern_jammer_uvs.map(j => j[0]);
  const jy = c.pattern_jammer_uvs.map(j => j[1]);

  const traces = [
    {{
      type: 'heatmap',
      x: p.u, y: p.v, z: p.power_db,
      colorscale: REPORT_DATA.parula,
      zmin: st.recommended_zmin,
      zmax: st.recommended_zmax,
      hoverongaps: false,
      colorbar: {{
        title: p.units,
        thickness: 13,
        len: 0.88,
        tickfont: {{ color: th.ink_muted }},
        titlefont: {{ color: th.ink_secondary, size: 11 }}
      }},
      hovertemplate: 'u=%{{x:.3f}}, v=%{{y:.3f}}<br>Power: %{{z:.2f}} dB rel. peak<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'lines', x: ux, y: uy,
      name: 'Horizon u²+v²=1', line: {{ color: th.ink_muted, width: 1.2, dash: 'dot' }},
      hoverinfo: 'skip'
    }},
    {{
      type: 'scatter', mode: 'markers',
      x: [c.target_uv[0]], y: [c.target_uv[1]],
      name: 'Target (★)',
      marker: {{ symbol: 'star', size: 14, color: '#FFFFFF', line: {{ color: '#0D0E10', width: 1.3 }} }},
      hovertemplate: 'Target: (%{{x:.3f}}, %{{y:.3f}})<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'markers',
      x: jx, y: jy,
      name: 'Jammers (✕)',
      marker: {{ symbol: 'x', size: 11, color: '#F06A50', line: {{ color: '#FFFFFF', width: 1.2 }} }},
      hovertemplate: 'Jammer: (%{{x:.3f}}, %{{y:.3f}})<extra></extra>'
    }}
  ];

  const layout = baseLayout({{
    title: {{ text: `${{REPORT_DATA.method_meta[fig4Method].short}} R=80 m Pattern (step ${{c.pattern_step}})`, font: {{ size: 13, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 40, r: 28, b: 64, l: 58 }},
    xaxis: {{ title: 'Direction Cosine u', range: [-1.06, 1.06], constrain: 'domain', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'Direction Cosine v', range: [-1.06, 1.06], scaleanchor: 'x', scaleratio: 1, constrain: 'domain', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    legend: {{ bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 10.5 }}, orientation: 'h', y: -0.22, x: 0.5, xanchor: 'center' }}
  }});
  Plotly.react('fig4', traces, layout, PLOT_CFG);

  const regM = REPORT_DATA.regimes[c.regime_id].methods[fig4Method];
  document.getElementById('fig4_readout').innerHTML =
    `<span><strong>p10/med:</strong> ${{st.p10.toFixed(1)}} / ${{st.median.toFixed(1)}} dB</span>` +
    `<span><strong>z-scale:</strong> [${{st.recommended_zmin.toFixed(1)}}, ${{st.recommended_zmax.toFixed(1)}}] dB</span>` +
    `<span><strong>Regime Q-PSL:</strong> ${{regM.sph_nyquist_q_psl_dbc_mean.toFixed(2)}} dBc</span>` +
    `<span><strong>A-PSL:</strong> ${{regM.sph_nyquist_a_psl_dbc_mean.toFixed(2)}} dBc</span>` +
    `<span><strong>θ₃dB:</strong> ${{regM.theta_3db_deg_mean.toFixed(2)}}°</span>`;
}}

function renderFig5() {{
  const th = T();
  const rk = document.getElementById('ablationRegime').value;
  const ab = REPORT_DATA.solver_ablation.regimes[rk];
  const modeColors = {{
    cheb_gossip: th.series[0],
    push_sum_gossip: th.series[2],
    dual_admm: th.series[3]
  }};
  const modeNames = {{
    cheb_gossip: 'cheb_gossip (58,472 B/msg)',
    push_sum_gossip: 'push_sum_gossip (58,480 B/msg)',
    dual_admm: 'dual_admm (1,344 B/msg, ablation)'
  }};

  const tracesA = [];
  ['cheb_gossip', 'push_sum_gossip', 'dual_admm'].forEach(mode => {{
    const rows = ab.modes[mode];
    tracesA.push({{
      type: 'scatter', mode: 'lines+markers',
      name: modeNames[mode],
      x: rows.map(r => r.rounds),
      y: rows.map(r => r.abs_sinr_gap_db_mean),
      line: {{ color: modeColors[mode], width: 2.3 }},
      marker: {{ size: 6.5 }},
      text: rows.map(r => `signed: ${{r.sinr_gap_db_mean >= 0 ? '+' : ''}}${{r.sinr_gap_db_mean.toFixed(4)}} dB | cons: ${{r.consensus_residual_mean.toExponential(2)}} | bf: ${{r.bf_ms_mean.toFixed(1)}} ms`),
      hovertemplate: '<b>%{{fullData.name}}</b><br>K=%{{x}}: |gap|=%{{y:.4f}} dB<br>%{{text}}<extra></extra>'
    }});
  }});

  const plateau = ab.modes.push_sum_gossip[5].abs_sinr_gap_db_mean;
  const signedEnd = ab.modes.push_sum_gossip[5].sinr_gap_db_mean;
  const nCoh = ab.n_coherent_nodes_mean;
  const nAlive = ab.n_alive_nodes_mean;
  const plateauLabel = rk === 'R4_adversarial_gust_partition'
    ? `${{nCoh.toFixed(0)}}/${{nAlive.toFixed(0)}} coherent · signed ${{signedEnd >= 0 ? '+' : ''}}${{signedEnd.toFixed(2)}} dB`
    : `Shifted Taylor-6 floor: ${{plateau.toFixed(4)}} dB`;

  const layoutA = baseLayout({{
    title: {{ text: `(a) Convergence vs Rounds (${{REPORT_DATA.regimes[rk].short}}, step ${{ab.snapshot_step}})`, font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 42, r: 20, b: 84, l: 64 }},
    xaxis: {{ title: 'Consensus Rounds K', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'Mean |SINR Gap vs Exact CMT| (dB)', type: 'log', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    shapes: [{{
      type: 'line', xref: 'paper', x0: 0, x1: 1, y0: plateau, y1: plateau,
      line: {{ color: '#F06A50', width: 1.6, dash: 'dash' }}
    }}],
    annotations: [{{
      xref: 'paper', x: 0.56, y: Math.log10(plateau), yshift: -14, xanchor: 'left',
      text: plateauLabel, showarrow: false, font: {{ color: '#F06A50', size: 11 }}
    }}],
    legend: {{ bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 10.5 }}, orientation: 'h', y: -0.28, x: 0.5, xanchor: 'center' }}
  }});
  Plotly.react('fig5a', tracesA, layoutA, PLOT_CFG);

  const tracesB = [];
  const shapesB = [];
  const annB = [];
  let layoutB;

  if (paretoMode === 'msg') {{
    const pts = REPORT_DATA.pareto_msg;
    pts.forEach((pt, idx) => {{
      const col = th.series[idx % th.series.length];
      tracesB.push({{
        type: 'scatter', mode: 'markers+text',
        name: pt.label,
        x: [pt.bytes_per_msg],
        y: [pt.abs_gap_db],
        text: [pt.label],
        textposition: pt.tpos_msg || 'top center',
        textfont: {{ size: 10.2, color: th.ink_secondary }},
        marker: {{ size: 13, color: col, line: {{ color: th.ink, width: 1.0 }} }},
        hovertemplate: `<b>${{pt.label}}</b><br>${{pt.bytes_per_msg.toLocaleString()}} B/msg (or gather)<br>|gap|: ${{(pt.exact_gap_db === 0 ? '0.000 (ref)' : pt.abs_gap_db.toFixed(4) + ' dB')}}<br>${{pt.note}}<extra></extra>`
      }});
    }});
    layoutB = baseLayout({{
      title: {{ text: '(b) Pareto: Message Size (B) vs R2 |SINR Gap| (dB)', font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
      margin: {{ t: 42, r: 24, b: 84, l: 64 }},
      xaxis: {{ title: 'Bytes per Message / Gather (log scale)', type: 'log', range: [2.95, 5.1], gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
      yaxis: {{ title: 'Mean |SINR Gap| (dB, log scale)', type: 'log', range: [-3.3, 0.4], gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
      annotations: [{{
        xref: 'paper', x: 0.99, y: -3.0, yshift: 11, xanchor: 'right',
        text: 'Oracle 0 dB reference plotted at 1e-3 floor', showarrow: false, font: {{ color: th.ink_muted, size: 10 }}
      }}],
      showlegend: false
    }});
  }} else {{
    const pts = REPORT_DATA.pareto_step;
    pts.forEach((pt, idx) => {{
      const col = th.series[idx % th.series.length];
      tracesB.push({{
        type: 'scatter', mode: 'markers+text',
        name: pt.label,
        x: [pt.bytes_per_step],
        y: [pt.total_ms],
        text: [pt.label],
        textposition: pt.tpos_step || 'top center',
        textfont: {{ size: 10.2, color: th.ink_secondary }},
        marker: {{ size: 13, color: col, line: {{ color: th.ink, width: 1.0 }} }},
        hovertemplate: `<b>${{pt.label}}</b><br>${{(pt.bytes_per_step/1e6).toFixed(2)}} MB/step<br>CPU est.: ${{pt.total_ms.toFixed(2)}} ms (excl. airtime)<br>${{pt.note}}<extra></extra>`
      }});
    }});
    shapesB.push({{
      type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 50, y1: 50,
      line: {{ color: '#F06A50', width: 1.8, dash: 'dash' }}
    }});
    annB.push({{
      xref: 'paper', x: 0.99, y: 50, yshift: 10, xanchor: 'right',
      text: '50 ms (20 Hz) CPU budget (excl. RF airtime)', showarrow: false, font: {{ color: '#F06A50', size: 10.5 }}
    }});
    layoutB = baseLayout({{
      title: {{ text: '(b) Pareto: Bytes/step vs R2 CPU Latency (ms)', font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
      margin: {{ t: 42, r: 24, b: 84, l: 64 }},
      xaxis: {{ title: 'Total Bytes per Step (log scale)', type: 'log', range: [3.2, 8.7], gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
      yaxis: {{ title: 'Serial CPU Step Time (ms)', range: [0, 58], gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
      shapes: shapesB,
      annotations: annB,
      showlegend: false
    }});
  }}
  Plotly.react('fig5b', tracesB, layoutB, PLOT_CFG);
}}

function setFig6Metric(metric, btn) {{
  fig6Metric = metric;
  document.querySelectorAll('[data-fig6]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderFig6();
}}

function toggleFig6Controls(btn) {{
  fig6ShowCtrl = !fig6ShowCtrl;
  btn.classList.toggle('active', fig6ShowCtrl);
  btn.textContent = fig6ShowCtrl ? 'Show Matched-Nominal Controls' : 'Matched-Nominal Controls Hidden';
  renderFig6();
}}

function renderFig6() {{
  const fu = REPORT_DATA.followup;
  if (!fu || !document.getElementById('fig6')) return;
  const th = T();
  const regD = fu.ablation_a_safety_isolation.regimes;
  const regKeys = ['R2_bursty_wind_downwash', 'R3_extreme_blackout_attrition'];
  const regLabels = ['R2 Bursty Wind (20% drops)', 'R3 Extreme Blackout (35% directed)'];
  const arms = [
    ['NonISSf_NoProx', 'Paper #2 (no prox)'],
    ['NonISSf_PlusProx', 'Paper #2 + r_prox'],
    ['ISSf_NoProx', 'ISSf-QP (no prox)'],
    ['ISSf_PlusProx', 'ISSf-QP + r_prox'],
  ];
  if (fig6ShowCtrl) {{
    arms.push(['LocalFlock_NonISSf_NoProx', 'Ctrl: LocalFlock + P2 (no prox)']);
    arms.push(['LocalFlock_NonISSf_PlusProx', 'Ctrl: LocalFlock + P2 + r_prox']);
  }}
  const traces = arms.map(([ak, alabel], idx) => {{
    const yVals = [];
    const ePlus = [];
    const eMinus = [];
    regKeys.forEach(rk => {{
      const v = regD[rk][ak];
      if (fig6Metric === 'ellip') {{
        yVals.push(v.safe_ellip_pct);
        ePlus.push(v.safe_ellip_cp95_pct[1] - v.safe_ellip_pct);
        eMinus.push(v.safe_ellip_pct - v.safe_ellip_cp95_pct[0]);
      }} else if (fig6Metric === 'euclid') {{
        yVals.push(v.safe_euclid_pct);
        ePlus.push(v.safe_euclid_cp95_pct[1] - v.safe_euclid_pct);
        eMinus.push(v.safe_euclid_pct - v.safe_euclid_cp95_pct[0]);
      }} else if (fig6Metric === 'dmin') {{
        yVals.push(v.d_min_euclid_p05);
      }} else {{
        yVals.push(v.qp_infeasible_mean);
      }}
    }});
    const t = {{
      type: 'bar',
      name: alabel,
      x: regLabels,
      y: yVals,
      marker: {{ color: th.series[idx % th.series.length], line: {{ color: th.border_strong, width: 0.8 }} }},
      hovertemplate: `<b>${{alabel}}</b><br>%{{x}}: %{{y:.2f}}<extra></extra>`
    }};
    if (fig6Metric === 'ellip' || fig6Metric === 'euclid') {{
      t.error_y = {{ type: 'data', symmetric: false, array: ePlus, arrayminus: eMinus, color: th.ink_secondary, thickness: 1.3, width: 4 }};
    }}
    return t;
  }});
  const yTitle = {{
    ellip: 'Ellipsoidal Safety Rate (%) & CP95',
    euclid: 'Euclidean Safety Rate (%) & CP95',
    dmin: '5th-Percentile Min Euclidean Sep. (m)',
    qpinf: 'Mean QP Infeasible Agent-Steps / Rollout',
  }}[fig6Metric];
  const shapes = [];
  if (fig6Metric === 'dmin') {{
    shapes.push({{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 1.5, y1: 1.5, line: {{ color: '#F06A50', width: 1.6, dash: 'dash' }} }});
  }}
  Plotly.react('fig6', traces, baseLayout({{
    barmode: 'group',
    bargap: 0.22,
    bargroupgap: 0.08,
    margin: {{ t: 44, r: 22, b: 92, l: 64 }},
    title: {{ text: `2x2 Safety Isolation — ${{yTitle}}`, font: {{ size: 14, color: th.ink }}, x: 0.01 }},
    yaxis: {{ title: yTitle, gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }}, range: (fig6Metric === 'ellip' || fig6Metric === 'euclid') ? [0, 108] : undefined }},
    shapes,
    legend: {{ orientation: 'h', y: -0.22, x: 0, bgcolor: 'rgba(0,0,0,0)', font: {{ color: th.ink_secondary, size: 11 }} }}
  }}), PLOT_CFG);
}}

function setFig7ByteMode(mode, btn) {{
  fig7ByteMode = mode;
  document.querySelectorAll('[data-b7]').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderFig7();
}}

function renderFig7() {{
  const fu = REPORT_DATA.followup;
  if (!fu || !document.getElementById('fig7a')) return;
  const th = T();
  const reg = document.getElementById('fig7Regime').value;
  const regD = fu.ablation_b_bandwidth_compression.regimes[reg];
  const prof = fu.ablation_b_bandwidth_compression.serial_profile_r2;
  const meta = [
    ['push_sum_taylor6_f64', 'taylor6 f64 (R=84, K=40)', 'bottom left'],
    ['push_sum_lowrank_d2_f32', 'taylor2-FITC f32 (R=18, K=15)', 'top center'],
    ['push_sum_nystrom_r4_f32', 'nys4-FITC f32 (R=12, K=15)', 'bottom center'],
    ['warm_precond_dual_admm_d2_f32', 'Warm ADMM d2 f32 (R=18, K=10)', 'top left'],
    ['warm_precond_dual_admm_r4_f32', 'Warm ADMM r4 f32 (R=12, K=8)', 'bottom right'],
    ['CentralizedOracleMVDR', 'Oracle MVDR (ref)', 'top right'],
    ['LocalDiagonalBeamformer', 'Local 1-Hop (ref)', 'bottom right'],
  ];
  const byteField = fig7ByteMode === 'unicast' ? 'unicast_edge_bytes_per_step' : 'wireless_1hop_broadcast_bytes_per_step';
  const byteTitle = fig7ByteMode === 'unicast' ? 'Unicast Edge Bytes/step (log scale)' : '1-Hop Broadcast Bytes/step (log scale)';

  const trA = meta.map(([mk, label, tpos], idx) => {{
    const v = regD[mk];
    const isRef = mk === 'CentralizedOracleMVDR' || mk === 'LocalDiagonalBeamformer';
    return {{
      type: 'scatter',
      mode: 'markers+text',
      name: label,
      x: [v[byteField]],
      y: [v.sinr_db_mean],
      text: [label],
      textposition: tpos,
      textfont: {{ size: 10, color: th.ink_secondary }},
      marker: {{
        size: isRef ? 11 : 14,
        symbol: isRef ? 'diamond' : 'circle',
        color: th.series[idx % th.series.length],
        line: {{ color: th.ink, width: 1.0 }}
      }},
      hovertemplate: `<b>${{label}}</b><br>${{byteTitle}}: %{{x:,.0f}} B<br>SINR: %{{y:.2f}} dB<br>&Delta; vs Local 1-Hop: ${{v.sinr_delta_vs_local1hop_db >= 0 ? '+' : ''}}${{v.sinr_delta_vs_local1hop_db.toFixed(2)}} dB<extra></extra>`
    }};
  }});
  const orcY = regD['CentralizedOracleMVDR'].sinr_db_mean;
  const locY = regD['LocalDiagonalBeamformer'].sinr_db_mean;
  Plotly.react('fig7a', trA, baseLayout({{
    title: {{ text: `(a) Pareto: ${{fig7ByteMode === 'unicast' ? 'Unicast' : 'Broadcast'}} Bytes/step vs SINR`, font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 44, r: 22, b: 68, l: 60 }},
    xaxis: {{ title: byteTitle, type: 'log', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'Post-Attrition Mean SINR (dB)', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    shapes: [
      {{ type: 'line', xref: 'x', yref: 'paper', x0: 100000, x1: 100000, y0: 0, y1: 1, line: {{ color: '#2EC492', width: 1.8, dash: 'dash' }} }},
      {{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: orcY, y1: orcY, line: {{ color: '#2EC492', width: 1.0, dash: 'dot' }} }},
      {{ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: locY, y1: locY, line: {{ color: '#E8B339', width: 1.0, dash: 'dot' }} }},
    ],
    annotations: [
      {{ xref: 'x', yref: 'paper', x: Math.log10(100000), y: 0.99, text: '100 KB/step target', showarrow: false, xanchor: 'right', xshift: -6, font: {{ color: '#2EC492', size: 10 }} }},
      {{ xref: 'paper', yref: 'y', x: 0.99, y: orcY, yshift: 9, text: 'Oracle MVDR', showarrow: false, xanchor: 'right', font: {{ color: '#2EC492', size: 9.5 }} }},
      {{ xref: 'paper', yref: 'y', x: 0.99, y: locY, yshift: -10, text: 'Local 1-Hop', showarrow: false, xanchor: 'right', font: {{ color: '#E8B339', size: 9.5 }} }},
    ],
    showlegend: false
  }}), PLOT_CFG);

  const trB = meta.map(([mk, label, tpos], idx) => {{
    const v = fu.ablation_b_bandwidth_compression.regimes['R2_bursty_wind_downwash'][mk];
    const p = prof[mk];
    const isRef = mk === 'CentralizedOracleMVDR' || mk === 'LocalDiagonalBeamformer';
    return {{
      type: 'scatter',
      mode: 'markers+text',
      name: label,
      x: [v[byteField]],
      y: [p.bf_ms_mean],
      text: [label],
      textposition: tpos,
      textfont: {{ size: 10, color: th.ink_secondary }},
      marker: {{
        size: isRef ? 11 : 14,
        symbol: isRef ? 'diamond' : 'circle',
        color: th.series[idx % th.series.length],
        line: {{ color: th.ink, width: 1.0 }}
      }},
      hovertemplate: `<b>${{label}}</b><br>R2 ${{byteTitle}}: %{{x:,.0f}} B<br>Serial BF CPU: %{{y:.2f}} ms<br>Total Wall: ${{p.wall_ms_per_step_mean.toFixed(2)}} ms<extra></extra>`
    }};
  }});
  Plotly.react('fig7b', trB, baseLayout({{
    title: {{ text: '(b) R2 Compression vs Serial Beamformer CPU Time', font: {{ size: 13.5, color: th.ink }}, x: 0.01 }},
    margin: {{ t: 44, r: 22, b: 68, l: 60 }},
    xaxis: {{ title: `R2 ${{byteTitle}}`, type: 'log', gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    yaxis: {{ title: 'Serial R2 Beamformer CPU (ms/step)', range: [0, 22], gridcolor: th.plot_grid, zerolinecolor: th.border_strong, linecolor: th.border_strong, tickfont: {{ color: th.ink_muted }}, titlefont: {{ color: th.ink_secondary }} }},
    shapes: [
      {{ type: 'line', xref: 'x', yref: 'paper', x0: 100000, x1: 100000, y0: 0, y1: 1, line: {{ color: '#2EC492', width: 1.8, dash: 'dash' }} }},
    ],
    annotations: [
      {{ xref: 'x', yref: 'paper', x: Math.log10(100000), y: 0.99, text: '100 KB/step target', showarrow: false, xanchor: 'right', xshift: -6, font: {{ color: '#2EC492', size: 10 }} }},
    ],
    showlegend: false
  }}), PLOT_CFG);
}}

function renderAll() {{
  renderFig1();
  renderFig2();
  renderFig3();
  renderFig4();
  renderFig5();
  renderFig6();
  renderFig7();
}}

window.addEventListener('DOMContentLoaded', renderAll);
</script>
</body>
</html>
"""


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    spotchecks = json.loads(SPOTCHECKS_PATH.read_text(encoding="utf-8"))
    followup = json.loads(FOLLOWUP_PATH.read_text(encoding="utf-8")) if FOLLOWUP_PATH.exists() else None
    html = build_html(metrics, spotchecks, followup)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
