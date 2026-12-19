#!/usr/bin/env python3
"""Generate 5 publication-grade vector PDF + 240-DPI PNG figures for Paper #3 (IEEE T-RO).

All data are loaded directly from:
  - results/metrics.json
  - results/spotchecks.json
  - results/followup_ablations.json

Output: paper_tro/figures/fig1..fig5.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METRICS_PATH = REPO_DIR / "results" / "metrics.json"
SPOT_PATH = REPO_DIR / "results" / "spotchecks.json"
ABL_PATH = REPO_DIR / "results" / "followup_ablations.json"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.3,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_BLUE = "#0057B8"
C_RED = "#C83E2B"
C_GREEN = "#0E8A62"
C_AMBER = "#B87A00"
C_PURPLE = "#6D41B5"
C_GRAY = "#5C6672"
C_SLATE = "#2E3742"

PARULA_STOPS = [
    "#352A87",
    "#0F6CD6",
    "#1AA0B2",
    "#6EBE74",
    "#F6C437",
    "#F9FB0E",
]
PARULA_CMAP = mcolors.LinearSegmentedColormap.from_list("matlab_parula", PARULA_STOPS, N=256)
PARULA_CMAP.set_bad("#EFEFEF")


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf = FIG_DIR / f"{stem}.pdf"
    png = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=240)
    plt.close(fig)
    print(f"OK  {pdf.name} ({pdf.stat().st_size:,} B)")


def make_fig1(spot: dict) -> None:
    """3D 6-DOF formation + R2 seed=12002 collision contrast (proposed 1.743 m vs Paper2 1.394 m)."""
    case = spot["cases"]["bursty_collision_contrast_seed12002"]
    prop = case["proposed_admm_issf"]
    p2 = case["Paper2NonISSfHOCBF"]
    orc = case["CentralizedOracleMVDR"]

    fig = plt.figure(figsize=(7.45, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.18, 1.0], wspace=0.48)

    # Panel (a): 3D formation geometry of proposed method
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    pos = np.asarray(prop["pos_final"], dtype=float)
    alive = np.asarray(prop["alive_mask"], dtype=bool)
    pos_init = np.asarray(prop["pos_init"], dtype=float)
    tilts = np.asarray(prop["tilt_deg_final"], dtype=float)
    z_axes = np.asarray(prop["z_axes_final"], dtype=float)

    pa = pos[alive]
    for i in range(len(pa)):
        for j in range(i + 1, len(pa)):
            if np.linalg.norm(pa[i] - pa[j]) <= 4.5:
                ax3.plot(
                    [pa[i, 0], pa[j, 0]],
                    [pa[i, 1], pa[j, 1]],
                    [pa[i, 2], pa[j, 2]],
                    color="#7FA8D9", lw=0.45, alpha=0.55, zorder=1,
                )

    sc = ax3.scatter(
        pa[:, 0], pa[:, 1], pa[:, 2],
        c=tilts[alive], cmap="viridis", vmin=0.0, vmax=20.0,
        s=32, edgecolor="#111111", linewidth=0.4, zorder=4, label="Alive (16)"
    )
    ax3.quiver(
        pa[:, 0], pa[:, 1], pa[:, 2],
        z_axes[alive, 0], z_axes[alive, 1], z_axes[alive, 2],
        length=0.85, color=C_SLATE, linewidth=0.58, arrow_length_ratio=0.35, alpha=0.85
    )
    pd_init = pos_init[case["drop_ids"]]
    ax3.scatter(
        pd_init[:, 0], pd_init[:, 1], pd_init[:, 2],
        marker="x", s=24, color=C_RED, linewidth=1.0, zorder=3, label="Attrited (8)"
    )
    ax3.set_xlim(-7.5, 7.5)
    ax3.set_ylim(-7.5, 7.5)
    ax3.set_zlim(-2.8, 2.8)
    ax3.set_xlabel("x (m)", labelpad=-5, fontsize=6.6)
    ax3.set_ylabel("y (m)", labelpad=-5, fontsize=6.6)
    ax3.set_zlabel("", labelpad=-6, fontsize=6.6)
    ax3.text2D(0.86, 0.79, "z (m)", transform=ax3.transAxes, fontsize=6.1, color="#222222")
    ax3.tick_params(labelsize=5.5, pad=-3)
    ax3.view_init(elev=22, azim=-42)
    ax3.set_title("(a) 6-DOF Swarm (R2, t = 6 s)", pad=8, fontsize=8.0)
    ax3.legend(loc="upper left", bbox_to_anchor=(-0.05, 1.03), frameon=True, framealpha=0.9, fontsize=5.5)

    # Shift panel (a) slightly left so 3D tick labels have wide breathing room from panel (b)
    pos3 = ax3.get_position()
    pos3_new = [pos3.x0 - 0.025, pos3.y0, pos3.width, pos3.height]
    ax3.set_position(pos3_new)
    cax = fig.add_axes([pos3_new[0] + 0.02, pos3_new[1] - 0.06, pos3_new[2] - 0.04, 0.032])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("Element tilt (deg)", fontsize=6.0, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.5, pad=1)

    # Panel (b): Minimum ellipsoidal separation vs time on R2 seed=12002
    ax2 = fig.add_subplot(gs[0, 1])
    t = np.asarray(prop["timeseries"]["t_s"], dtype=float)
    d_prop_el = np.asarray(prop["timeseries"]["d_min_ellip"], dtype=float)
    d_p2_el = np.asarray(p2["timeseries"]["d_min_ellip"], dtype=float)
    d_orc_el = np.asarray(orc["timeseries"]["d_min_ellip"], dtype=float)

    ax2.axhspan(1.12, 1.50, color=C_RED, alpha=0.09, zorder=0)
    ax2.axhline(1.50, color=C_RED, ls="--", lw=0.95, zorder=1, label=r"$d_{xy}=1.50$ m")
    ax2.axvline(1.50, color=C_GRAY, ls=":", lw=0.85, zorder=1)
    ax2.text(1.42, 1.56, "Attrition\n(step 30)", fontsize=5.4, color=C_GRAY, ha="right", va="bottom")

    ax2.plot(t, d_orc_el, color=C_GREEN, lw=1.1, ls="-.", label=f"Oracle ({orc['min_ellip_m']:.3f} m)")
    ax2.plot(t, d_prop_el, color=C_BLUE, lw=1.45, label=f"Proposed ({prop['min_ellip_m']:.3f} m)")
    ax2.plot(t, d_p2_el, color=C_RED, lw=1.3, label=f"Paper #2 ({p2['min_ellip_m']:.3f} m)")

    idx_p2_min = int(np.argmin(d_p2_el))
    ax2.scatter([t[idx_p2_min]], [d_p2_el[idx_p2_min]], color=C_RED, s=26, zorder=5)
    ax2.annotate(
        f"Breach\n{d_p2_el[idx_p2_min]:.3f} m",
        xy=(t[idx_p2_min], d_p2_el[idx_p2_min]),
        xytext=(t[idx_p2_min] + 0.50, 1.24),
        fontsize=5.8, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax2.set_xlim(0.0, 6.0)
    ax2.set_ylim(1.16, 2.52)
    ax2.set_xlabel("Simulation time (s)")
    ax2.set_ylabel(r"Min ellip. sep. $d_{\min}^{\mathrm{el}}$ (m)")
    ax2.set_title("(b) R2 Seed 12002 Contrast", pad=8, fontsize=8.0)
    ax2.grid(True, axis="both")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2,
               frameon=True, framealpha=0.92, fontsize=5.3, handlelength=1.2, columnspacing=0.6)

    # Panel (c): 6-DOF attitude tilt & rotor downwash
    ax4 = fig.add_subplot(gs[0, 2])
    tilt_ts = np.asarray(prop["timeseries"]["max_tilt_deg"], dtype=float)
    dw_ts = np.asarray(prop["timeseries"]["max_downwash_ms2"], dtype=float)
    ax4.plot(t, tilt_ts, color=C_PURPLE, lw=1.25, label="Max tilt (deg)")
    ax4.axhline(31.45, color=C_PURPLE, ls=":", lw=0.8, alpha=0.85)
    ax4.text(0.18, 32.3, "31.5° static cap", fontsize=5.3, color=C_PURPLE, va="bottom")
    ax4.set_xlim(0.0, 6.0)
    ax4.set_ylim(0.0, 44.0)
    ax4.set_xlabel("Simulation time (s)")
    ax4.set_ylabel("Max tilt angle (deg)", color=C_PURPLE)
    ax4.tick_params(axis="y", labelcolor=C_PURPLE)
    ax4.grid(True, axis="both")
    ax4.set_title("(c) Tilt & Downwash Wake", pad=8, fontsize=8.0)

    ax4r = ax4.twinx()
    ax4r.plot(t, dw_ts, color=C_AMBER, lw=1.15, ls="--", label=r"Max $|f_{\mathrm{dw}}|$")
    ax4r.set_ylabel(r"Max downwash (m/s$^2$)", color=C_AMBER)
    ax4r.tick_params(axis="y", labelcolor=C_AMBER, labelsize=6.6)
    ax4r.set_ylim(0.0, 0.65)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(0.99, 0.99),
               frameon=True, framealpha=0.92, fontsize=5.4, handlelength=1.2)

    save_fig(fig, "fig1_6dof_architecture_spotcheck")


def make_fig2(metrics: dict) -> None:
    """4-regime paired n=30 SINR & Ellipsoidal Safety % comparison across all 5 methods with 95% CIs."""
    regimes = [
        ("R1_nominal_connected", "R1: Nominal\n(0% drop)"),
        ("R2_bursty_wind_downwash", "R2: Bursty\n(20% GE)"),
        ("R3_extreme_blackout_attrition", "R3: Directed\n(35% GE)"),
        ("R4_adversarial_gust_partition", "R4: Gust +\nPartition"),
    ]
    methods = [
        ("proposed_admm_issf", "Proposed Push-Sum + ISSf-Insp. QP", C_BLUE),
        ("CentralizedOracleMVDR", "Centralized Oracle MVDR+CMT", C_GREEN),
        ("Paper2NonISSfHOCBF", "Paper #2 Non-ISSf HOCBF [2]", C_RED),
        ("LocalDiagonalBeamformer", "Local 1-Hop MVDR", C_AMBER),
        ("StaticMatchedFilter", "Static Matched Filter", C_GRAY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.75), gridspec_kw={"wspace": 0.25})
    x = np.arange(len(regimes))
    width = 0.162
    offsets = np.linspace(-2 * width, 2 * width, len(methods))

    for idx, (mkey, mlabel, col) in enumerate(methods):
        sinr_m, sinr_lo, sinr_hi = [], [], []
        safe_m, safe_lo, safe_hi = [], [], []
        for rk, _ in regimes:
            mv = metrics["regimes"][rk]["methods"][mkey]
            mu = mv["sinr_db_mean"]
            ci = mv["sinr_db_ci95"]
            sinr_m.append(mu)
            sinr_lo.append(mu - ci[0])
            sinr_hi.append(ci[1] - mu)

            sp = mv["safe_ellip_pct"]
            cp = mv["safe_ellip_cp95_pct"]
            safe_m.append(sp)
            safe_lo.append(max(0.0, sp - cp[0]))
            safe_hi.append(max(0.0, cp[1] - sp))

        ax1.bar(
            x + offsets[idx], sinr_m, width=width * 0.90,
            color=col, edgecolor="#1F2429", linewidth=0.35, alpha=0.92, label=mlabel, zorder=3
        )
        ax1.errorbar(
            x + offsets[idx], sinr_m, yerr=[sinr_lo, sinr_hi],
            fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.5, zorder=4
        )
        ax2.bar(
            x + offsets[idx], safe_m, width=width * 0.90,
            color=col, edgecolor="#1F2429", linewidth=0.35, alpha=0.92, zorder=3
        )
        ax2.errorbar(
            x + offsets[idx], safe_m, yerr=[safe_lo, safe_hi],
            fmt="none", ecolor="#111111", elinewidth=0.7, capsize=1.5, zorder=4
        )

    ax1.axhline(0.0, color="#222222", lw=0.75, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in regimes], fontsize=6.8)
    ax1.set_ylabel("Post-attrition mean SINR (dB)")
    ax1.set_ylim(-27.2, 2.2)
    ax1.set_title("(a) Paired Mean SINR (95% CI, n = 30)", pad=6)
    ax1.grid(True, axis="y", zorder=0)

    # Clean non-overlapping delta badges tucked well below 0 dB or in open whitespace
    ax1.text(1 + offsets[0], -14.2, "−0.90 dB\nvs Orc\n+3.75 dB\nvs L1", ha="center", va="top",
             fontsize=5.2, color=C_BLUE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0F6FF", edgecolor=C_BLUE, lw=0.45))
    ax1.text(2 + offsets[0], -16.2, "−1.01 dB\nvs Orc\n+6.53 dB\nvs L1", ha="center", va="top",
             fontsize=5.2, color=C_BLUE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0F6FF", edgecolor=C_BLUE, lw=0.45))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in regimes], fontsize=6.8)
    ax2.set_ylabel("Ellipsoidal safety rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Downwash Safety (Clopper-Pearson 95% CI)", pad=6)
    ax2.grid(True, axis="y", zorder=0)

    # Put counts cleanly above CI upper bounds so zero overlap occurs
    r2_p = metrics["regimes"]["R2_bursty_wind_downwash"]["methods"]
    r3_p = metrics["regimes"]["R3_extreme_blackout_attrition"]["methods"]
    ax2.text(1 + offsets[0], r2_p["proposed_admm_issf"]["safe_ellip_cp95_pct"][1] + 2.5, "29/30\n(12009)",
             ha="center", va="bottom", fontsize=5.1, color=C_BLUE, fontweight="bold")
    ax2.text(1 + offsets[2], r2_p["Paper2NonISSfHOCBF"]["safe_ellip_cp95_pct"][1] + 3.0, "18/30",
             ha="center", va="bottom", fontsize=5.1, color=C_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88))
    ax2.text(2 + offsets[0], r3_p["proposed_admm_issf"]["safe_ellip_cp95_pct"][1] + 2.5, "27/30",
             ha="center", va="bottom", fontsize=5.1, color=C_BLUE, fontweight="bold")
    ax2.text(2 + offsets[2], r3_p["Paper2NonISSfHOCBF"]["safe_ellip_cp95_pct"][1] + 3.0, "12/30",
             ha="center", va="bottom", fontsize=5.1, color=C_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88))
    ax2.text(3, 21.0, "0/30 all methods\n(gust 6.25 > 6.0 m/s²)", ha="center", va="bottom", fontsize=5.3, color=C_SLATE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F3", edgecolor=C_RED, lw=0.5))

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.09),
        ncol=5, frameon=True, framealpha=0.95, fontsize=5.8, handlelength=1.1, columnspacing=0.9
    )
    save_fig(fig, "fig2_regime_verdict_pareto")


def make_fig3(abl: dict) -> None:
    """2x2 Safety Isolation (NonISSf/ISSf x NoProx/PlusProx) + matched-nominal LocalFlock controls."""
    aa = abl["ablation_a_safety_isolation"]["regimes"]
    arms = [
        ("NonISSf_NoProx", "P2\nNoProx"),
        ("NonISSf_PlusProx", "P2\n+Prox"),
        ("ISSf_NoProx", "ISSf\nNoProx"),
        ("ISSf_PlusProx", "ISSf\n+Prox"),
        ("LocalFlock_NonISSf_NoProx", "Flock*\nNoProx"),
        ("LocalFlock_NonISSf_PlusProx", "Flock*\n+Prox"),
    ]
    regs = [("R2_bursty_wind_downwash", "R2"), ("R3_extreme_blackout_attrition", "R3")]

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.68), gridspec_kw={"wspace": 0.36})
    x = np.arange(len(arms))
    w = 0.37

    # (a) Ellipsoidal Safety % + Euclidean diamond markers
    ax = axes[0]
    for ri, (rk, rlbl) in enumerate(regs):
        off = (-w / 2) if ri == 0 else (w / 2)
        el = [aa[rk][a[0]]["safe_ellip_pct"] for a in arms]
        eu = [aa[rk][a[0]]["safe_euclid_pct"] for a in arms]
        col = C_BLUE if ri == 0 else C_PURPLE
        hatch = "" if ri == 0 else "///"
        ax.bar(x + off, el, width=w * 0.90, color=col, alpha=0.88, edgecolor="#1F2429", lw=0.4, hatch=hatch, zorder=3)
        ax.scatter(x + off, eu, marker="D", s=16, facecolor="white", edgecolor="#111111", lw=0.7, zorder=5)
        for xi, ve, vu in zip(x + off, el, eu):
            top = max(ve, vu)
            ax.text(xi, top + 2.8, f"{int(round(ve))}", ha="center", va="bottom", fontsize=4.8, color=C_SLATE)
    ax.axvline(3.5, color=C_GRAY, ls="--", lw=0.8)
    ax.text(1.5, 113.5, "2×2 Matrix", ha="center", fontsize=5.8, color=C_SLATE, fontweight="bold")
    ax.text(4.5, 113.5, "Controls*", ha="center", fontsize=5.8, color=C_GRAY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in arms], fontsize=4.85)
    ax.set_ylabel("Safe rollouts (%)")
    ax.set_ylim(0, 123)
    ax.set_title("(a) Safety Rate (%)", pad=6, fontsize=8.0)
    ax.grid(True, axis="y", zorder=0)

    # (b) p05 minimum ellipsoidal clearance
    ax = axes[1]
    for ri, (rk, rlbl) in enumerate(regs):
        off = (-w / 2) if ri == 0 else (w / 2)
        p05 = [aa[rk][a[0]]["d_min_ellip_p05"] for a in arms]
        col = C_BLUE if ri == 0 else C_PURPLE
        hatch = "" if ri == 0 else "///"
        ax.bar(x + off, p05, width=w * 0.90, color=col, alpha=0.88, edgecolor="#1F2429", lw=0.4, hatch=hatch, zorder=3)
    ax.axhline(1.50, color=C_RED, ls="--", lw=1.0, zorder=4)
    ax.text(0.05, 1.535, "1.50 m safe limit", fontsize=5.2, color=C_RED, fontweight="bold")
    ax.axvline(3.5, color=C_GRAY, ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in arms], fontsize=4.85)
    ax.set_ylabel(r"5th-pct. $d_{\min}^{\mathrm{el}}$ (m)")
    ax.set_ylim(0.0, 2.02)
    ax.set_title(r"(b) Tail Clearance ($p_{05}$)", pad=6, fontsize=8.0)
    ax.grid(True, axis="y", zorder=0)

    # (c) Mean QP infeasibility count per rollout
    ax = axes[2]
    for ri, (rk, rlbl) in enumerate(regs):
        off = (-w / 2) if ri == 0 else (w / 2)
        qp = [aa[rk][a[0]]["qp_infeasible_mean"] for a in arms]
        col = C_BLUE if ri == 0 else C_PURPLE
        hatch = "" if ri == 0 else "///"
        bars = ax.bar(x + off, qp, width=w * 0.90, color=col, alpha=0.88, edgecolor="#1F2429", lw=0.4, hatch=hatch, zorder=3)
        for b, val in zip(bars, qp):
            ax.text(b.get_x() + b.get_width() / 2, val + 12, f"{int(round(val))}", ha="center", va="bottom", fontsize=4.8, color=C_SLATE)
    ax.axvline(3.5, color=C_GRAY, ls="--", lw=0.8)
    ax.annotate("3.9–4.0× R2\n2.6–3.5× R3\nvs Flock*", xy=(2.5, 145), xytext=(2.45, 330),
                ha="center", fontsize=5.2, color=C_GREEN, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.75))
    ax.set_xticks(x)
    ax.set_xticklabels([a[1] for a in arms], fontsize=4.85)
    ax.set_ylabel("Mean QP infeasible / rollout")
    ax.set_ylim(0, 700)
    ax.set_title("(c) QP Infeasibility Burden", pad=6, fontsize=8.0)
    ax.grid(True, axis="y", zorder=0)

    leg_items = [
        Patch(facecolor=C_BLUE, edgecolor="#1F2429", lw=0.4, label="R2 Bursty (20% GE) — bar: Ellip. %"),
        Patch(facecolor=C_PURPLE, edgecolor="#1F2429", lw=0.4, hatch="///", label="R3 Directed (35% GE) — bar: Ellip. %"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#111111", ms=5.0, label="Diamond: Euclid. %"),
        Line2D([0], [0], color=C_RED, ls="--", lw=1.0, label="1.50 m separation limit"),
    ]
    fig.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.5, 1.11),
               ncol=4, frameon=True, framealpha=0.95, fontsize=5.7, handlelength=1.4, columnspacing=1.0)
    save_fig(fig, "fig3_safety_2x2_disentanglement")


def make_fig4(metrics: dict, abl: dict) -> None:
    """Log-scale bandwidth (unicast & 1-hop broadcast) vs SINR gain over Local 1-Hop + solver convergence."""
    ab = abl["ablation_b_bandwidth_compression"]["regimes"]
    sa = metrics["solver_ablation"]["regimes"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.28, 3.05), gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.25})

    reg_meta = [
        ("R1_nominal_connected", "R1", C_GREEN, "o"),
        ("R2_bursty_wind_downwash", "R2", C_BLUE, "s"),
        ("R3_extreme_blackout_attrition", "R3", C_RED, "^"),
    ]
    dist_modes = [
        ("push_sum_taylor6_f64", "PS-T6 f64"),
        ("push_sum_lowrank_d2_f32", "PS-D2 f32"),
        ("push_sum_nystrom_r4_f32", "PS-N4 f32"),
        ("warm_precond_dual_admm_d2_f32", "DA-D2 f32"),
        ("warm_precond_dual_admm_r4_f32", "DA-R4 f32"),
    ]

    ax1.axvspan(1.0, 100.0, color=C_GREEN, alpha=0.06, zorder=0)
    ax1.axvline(100.0, color=C_GREEN, ls="--", lw=1.0, zorder=1)
    ax1.text(85.0, 7.85, "100 KB/step\ntarget", ha="right", va="top", fontsize=5.3, color=C_GREEN, fontweight="bold")
    ax1.axhline(0.0, color=C_GRAY, ls=":", lw=0.85, zorder=1)

    for rk, rlbl, col, mk in reg_meta:
        uni_list, gain_list = [], []
        for mkey, short in dist_modes:
            row = ab[rk][mkey]
            u_kb = row["unicast_edge_bytes_per_step"] / 1000.0
            b_kb = row["wireless_1hop_broadcast_bytes_per_step"] / 1000.0
            gain = row["sinr_delta_vs_local1hop_db"]
            uni_list.append(u_kb)
            gain_list.append(gain)
            ax1.plot([b_kb, u_kb], [gain, gain], color=col, lw=0.85, alpha=0.45, zorder=2)
            ax1.scatter([b_kb], [gain], marker=mk, s=26, facecolor="white", edgecolor=col, lw=0.9, zorder=4)
            ax1.scatter([u_kb], [gain], marker=mk, s=32, facecolor=col, edgecolor="#111111", lw=0.45, zorder=5)

            if rk == "R2_bursty_wind_downwash" and mkey == "warm_precond_dual_admm_r4_f32":
                ax1.annotate("DA-R4 R2\n49.4 / 14.8 KB\n(4,906×)", xy=(u_kb, gain), xytext=(22.0, -0.82),
                             fontsize=5.0, color=C_BLUE, ha="center",
                             arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.6))
            if rk == "R2_bursty_wind_downwash" and mkey == "push_sum_taylor6_f64":
                ax1.annotate("T6 f64\n242.5 MB", xy=(u_kb, gain), xytext=(1.5e5, 2.25),
                             fontsize=5.0, color=C_BLUE, ha="center",
                             arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.6))
            if rk == "R3_extreme_blackout_attrition" and mkey == "push_sum_nystrom_r4_f32":
                ax1.annotate("R3 PS-N4\n+5.62 dB\n(659 / 197 KB)", xy=(u_kb, gain), xytext=(4.2e3, 4.82),
                             fontsize=5.0, color=C_RED, ha="center",
                             arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.6))
            if rk == "R3_extreme_blackout_attrition" and mkey == "warm_precond_dual_admm_r4_f32":
                ax1.annotate("R3 DA-R4\n57.8% ACK drop\n(−1.62 dB)", xy=(u_kb, gain), xytext=(1.0e3, -2.05),
                             fontsize=5.0, color=C_RED, ha="center",
                             arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.6))

        order = np.argsort(uni_list)
        ax1.plot(np.array(uni_list)[order], np.array(gain_list)[order], color=col, lw=1.05, alpha=0.75, zorder=3)

        orc_row = ab[rk]["CentralizedOracleMVDR"]
        ax1.scatter([orc_row["unicast_edge_bytes_per_step"] / 1000.0],
                    [orc_row["sinr_delta_vs_local1hop_db"]],
                    marker="*", s=60, facecolor=col, edgecolor="#111111", lw=0.4, zorder=6)

    ax1.set_xscale("log")
    ax1.set_xlim(2.5, 9.0e5)
    ax1.set_ylim(-2.8, 8.3)
    ax1.set_xlabel("Payload per 50 ms step (KB, log scale)")
    ax1.set_ylabel(r"$\Delta$SINR vs. Local 1-Hop MVDR (dB)")
    ax1.set_title("(a) Compression vs. SINR (R1–R3, n = 30)", pad=32)
    ax1.grid(True, which="major", axis="both")

    leg_a = [
        Line2D([0], [0], color=C_GREEN, marker="o", ms=4.3, lw=1.0, label="R1 Nominal"),
        Line2D([0], [0], color=C_BLUE, marker="s", ms=4.3, lw=1.0, label="R2 Bursty (20%)"),
        Line2D([0], [0], color=C_RED, marker="^", ms=4.3, lw=1.0, label="R3 Directed (35%)"),
        Line2D([0], [0], color=C_SLATE, marker="o", ms=4.0, lw=0, label="Filled: unicast"),
        Line2D([0], [0], color=C_SLATE, marker="o", ms=4.0, mfc="white", lw=0, label="Hollow: bcast"),
        Line2D([0], [0], color=C_SLATE, marker="*", ms=6.0, lw=0, label="Star: Oracle"),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               frameon=True, framealpha=0.95, fontsize=5.2, ncol=3, handlelength=1.1, columnspacing=0.6)

    # Panel (b): Solver convergence curves
    modes_b = [
        ("cheb_gossip", "Cheb. Gossip", C_BLUE, "-"),
        ("push_sum_gossip", "Push-Sum", C_GREEN, "--"),
        ("dual_admm", "Dual ADMM (cold)", C_PURPLE, "-."),
    ]
    for rk, alpha_line, lw_mult, prefix in [
        ("R1_nominal_connected", 0.60, 0.88, "R1 "),
        ("R2_bursty_wind_downwash", 1.0, 1.15, "R2 "),
    ]:
        for mode, lbl, col, ls in modes_b:
            rows = sa[rk]["modes"][mode]
            ks = [r["rounds"] for r in rows]
            gaps = [max(r["abs_sinr_gap_db_mean"], 1e-3) for r in rows]
            ax2.plot(
                ks, gaps, color=col, ls=ls, lw=1.2 * lw_mult, alpha=alpha_line,
                marker="o" if rk.startswith("R2") else None, ms=2.9,
                label=f"{prefix}{lbl}", zorder=4
            )

    ax2.axhline(0.2217, color=C_BLUE, ls=":", lw=0.8, alpha=0.85)
    ax2.text(119, 0.165, "R2 M1 floor: 0.22 dB", ha="right", va="top", fontsize=5.2, color=C_BLUE, fontweight="bold")
    ax2.axhline(0.0185, color=C_GREEN, ls=":", lw=0.8, alpha=0.85)
    ax2.text(119, 0.023, "R1 M1 floor: 0.019 dB", ha="right", va="bottom", fontsize=5.2, color=C_GREEN, fontweight="bold")

    ax2.text(
        64, 5.1,
        "R4 part. (steps 60–89, snap 75):\n1/16 coherent, 5 comps\n+2.30 dB signed (const. K)",
        ha="center", va="center", fontsize=5.0, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F3", edgecolor=C_RED, lw=0.55),
    )

    ax2.set_yscale("log")
    ax2.set_xlim(2, 124)
    ax2.set_ylim(9e-3, 14.0)
    ax2.set_xlabel("Communication rounds K per step")
    ax2.set_ylabel(r"Mean $|$Solver Gap$|$ vs. ref. (dB)")
    ax2.set_title("(b) Convergence & M1 Shift Floor (n = 5)", pad=32)
    ax2.grid(True, which="major", axis="both")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
               frameon=True, framealpha=0.95, fontsize=5.1, ncol=2, handlelength=1.4, columnspacing=0.6)

    save_fig(fig, "fig4_sub100kb_compression_pareto")


def make_fig5(spot: dict) -> None:
    """121x121 spherical-manifold R=80 m (u,v) radiation patterns in MATLAB Parula with p10 - 4 dB floor."""
    panels = [
        ("bursty_wind_downwash_seed12000", "proposed_admm_issf", "(a) R2 Proposed Push-Sum"),
        ("bursty_wind_downwash_seed12000", "CentralizedOracleMVDR", "(b) R2 Centralized Oracle"),
        ("extreme_blackout_attrition_seed12000", "proposed_admm_issf", "(c) R3 Proposed (35% Dir.)"),
    ]

    p10_vals = []
    for ck, mk, _ in panels:
        arr = np.asarray(spot["cases"][ck][mk]["pattern_2d"]["power_db"], dtype=float)
        fin = arr[np.isfinite(arr)]
        p10_vals.append(float(np.percentile(fin, 10)))
    vmin = round(min(p10_vals) - 4.0, 1)
    vmax = 0.0

    fig, axes = plt.subplots(1, 3, figsize=(7.22, 2.52), gridspec_kw={"wspace": 0.12})
    im = None
    for idx_p, (ax, (ck, mk, title)) in enumerate(zip(axes, panels)):
        case = spot["cases"][ck]
        tgt_u, tgt_v = case["target_uv"]
        jammers = case["pattern_jammer_uvs"]
        p2 = case[mk]["pattern_2d"]
        u = np.asarray(p2["u"], dtype=float)
        v = np.asarray(p2["v"], dtype=float)
        z = np.asarray(p2["power_db"], dtype=float)
        z_masked = np.ma.masked_invalid(z)
        im = ax.imshow(
            z_masked, origin="lower", extent=[u[0], u[-1], v[0], v[-1]],
            cmap=PARULA_CMAP, vmin=vmin, vmax=vmax, aspect="equal", interpolation="bilinear",
        )
        ax.scatter([tgt_u], [tgt_v], marker="*", s=86, facecolor="#FFFFFF", edgecolor="#111111", lw=0.6, zorder=6)
        ju = [j[0] for j in jammers]
        jv = [j[1] for j in jammers]
        ax.scatter(ju, jv, marker="x", s=46, color="#111111", lw=2.4, zorder=5, alpha=0.65)
        ax.scatter(ju, jv, marker="x", s=46, color="#FF3B30", lw=1.45, zorder=6)

        null_db = []
        for jj_u, jj_v in jammers:
            iu = int(np.argmin(np.abs(u - jj_u)))
            iv = int(np.argmin(np.abs(v - jj_v)))
            val = z[iv, iu]
            if np.isfinite(val):
                null_db.append(val)
        mean_null = float(np.mean(null_db)) if null_db else float("nan")
        ax.text(
            0.03, 0.04,
            f"Mean null: {mean_null:.1f} dB\np10 floor: {p10_vals[idx_p]:.1f} dB",
            transform=ax.transAxes, fontsize=5.5, color="#FFFFFF", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#141820", edgecolor="none", alpha=0.76),
        )
        th = np.linspace(0, 2 * np.pi, 240)
        ax.plot(np.cos(th), np.sin(th), color="#FFFFFF", lw=0.45, ls="--", alpha=0.45)

        ax.set_xlim(-0.90, 0.90)
        ax.set_ylim(-0.90, 0.90)
        ax.set_xlabel("Direction cosine u")
        if ax is axes[0]:
            ax.set_ylabel("Direction cosine v")
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=7.6, pad=5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#272B31")
            sp.set_linewidth(0.8)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022, pad=0.028, shrink=0.90)
    cbar.set_label("Normalized gain (dB rel. peak)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.4)

    leg_items = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#FFFFFF", markeredgecolor="#111111", ms=7.8,
               label="Target (R = 80 m, s = 12000, step 119)"),
        Line2D([0], [0], marker="x", color="#FF3B30", markeredgewidth=1.4, ms=5.8, lw=0,
               label="Weaving Jammers (M = 3, +30 dB INR)"),
    ]
    fig.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.46, 1.09),
               ncol=2, frameon=True, framealpha=0.94, fontsize=6.2)

    save_fig(fig, "fig5_spherical_parula_patterns")


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text())
    spot = json.loads(SPOT_PATH.read_text())
    abl = json.loads(ABL_PATH.read_text())
    make_fig1(spot)
    make_fig2(metrics)
    make_fig3(abl)
    make_fig4(metrics, abl)
    make_fig5(spot)
    print(f"All 5 figures generated in {FIG_DIR}")


if __name__ == "__main__":
    main()
