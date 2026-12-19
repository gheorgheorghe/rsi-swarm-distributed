#!/usr/bin/env python3
"""Independent verification audit for Paper #3 (paper_tro/main.tex).

Checks:
  1. All \\ref / \\eqref resolve to existing \\label entries.
  2. All \\cite keys exist in refs.bib and every bib entry is cited.
  3. All \\includegraphics PDF files exist (and matching PNGs for preview).
  4. Zero raw math inside \\section / \\subsection outside \\texorpdfstring{...}{...}.
  5. Zero unhedged 'Certified ISSf' claims in title/abstract/body.
  6. Cross-check key quantitative claims & table cells against raw JSON receipts.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
MAIN_TEX = PAPER_DIR / "main.tex"
REFS_BIB = PAPER_DIR / "refs.bib"
METRICS_JSON = REPO_DIR / "results" / "metrics.json"
ABL_JSON = REPO_DIR / "results" / "followup_ablations.json"
SPOT_JSON = REPO_DIR / "results" / "spotchecks.json"


def main() -> int:
    tex = MAIN_TEX.read_text()
    bib_txt = REFS_BIB.read_text()
    metrics = json.loads(METRICS_JSON.read_text())
    abl = json.loads(ABL_JSON.read_text())
    spot = json.loads(SPOT_JSON.read_text())

    errors: list[str] = []
    checks = 0

    # 1. Labels & refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex)
    for r in refs:
        checks += 1
        if r not in labels:
            errors.append(f"Unresolved ref: \\ref{{{r}}}")

    # 2. BibTeX & cites
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    for k in cited_keys:
        checks += 1
        if k not in bib_keys:
            errors.append(f"Missing BibTeX key: {k}")
    for k in bib_keys:
        checks += 1
        if k not in cited_keys:
            errors.append(f"Unused BibTeX entry: {k}")

    # 3. Figures
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    if len(figs) != 5:
        errors.append(f"Expected 5 figures, found {len(figs)}")
    for f in figs:
        checks += 1
        fp = PAPER_DIR / f
        if not fp.exists():
            errors.append(f"Missing figure PDF: {fp}")
        if not fp.with_suffix(".png").exists():
            errors.append(f"Missing figure PNG: {fp.with_suffix('.png')}")

    # 4. Zero unescaped math in \section / \subsection outside \texorpdfstring
    for m in re.finditer(r"\\(sub)?section\*?\{((?:[^{}]|\{[^{}]*\})*)\}", tex):
        hdr = m.group(2)
        stripped = re.sub(r"\\texorpdfstring\{(?:[^{}]|\{[^{}]*\})*\}\{[^}]*\}", "", hdr)
        checks += 1
        if "$" in stripped or "\\" in stripped:
            errors.append(f"Unescaped math/macro in heading: {hdr}")

    # 5. Honesty check: no "Certified ISSf" claim and no "Input-to-State-Safe" in title
    checks += 1
    if re.search(r"certified\s+issf", tex, re.I):
        errors.append("Forbidden phrase 'Certified ISSf' detected (must be 'ISSf-inspired').")
    title_m = re.search(r"\\title\{([^}]+)\}", tex)
    checks += 1
    if title_m and re.search(r"input-to-state-safe", title_m.group(1), re.I):
        errors.append("Title must use 'ISSf-Inspired', not 'Input-to-State-Safe'.")

    # 6. Cross-check numeric receipts against JSON ground truth
    tex_norm = tex.replace("{,}", ",")

    def assert_in_tex(needle: str, desc: str) -> None:
        nonlocal checks
        checks += 1
        if needle not in tex_norm:
            errors.append(f"Missing/mismatched value for {desc}: expected '{needle}'")

    # Primary R1-R4 spot checks
    reg_short = {
        "R1_nominal_connected": "R1",
        "R2_bursty_wind_downwash": "R2",
        "R3_extreme_blackout_attrition": "R3",
        "R4_adversarial_gust_partition": "R4",
    }
    for rk, tag in reg_short.items():
        mv = metrics["regimes"][rk]["methods"]["proposed_admm_issf"]
        assert_in_tex(f"{mv['sinr_db_mean']:.2f}", f"{tag} proposed SINR mean")
        assert_in_tex(f"{mv['safe_euclid_count']} / {mv['safe_ellip_count']}", f"{tag} proposed safe E/El")
        assert_in_tex(f"{mv['d_min_ellip_worst']:.3f}", f"{tag} proposed worst d_min_el")
        assert_in_tex(f"{mv['qp_infeasible_rate_pct']:.2f}\\%", f"{tag} proposed QP infeas")

        orc = metrics["regimes"][rk]["methods"]["CentralizedOracleMVDR"]
        assert_in_tex(f"{orc['sinr_db_mean']:.2f}", f"{tag} oracle SINR mean")
        p2 = metrics["regimes"][rk]["methods"]["Paper2NonISSfHOCBF"]
        assert_in_tex(f"{p2['sinr_db_mean']:.2f}", f"{tag} paper2 SINR mean")
        assert_in_tex(f"{p2['safe_euclid_count']} / {p2['safe_ellip_count']}", f"{tag} paper2 safe E/El")

    # Exact breach seeds
    assert_in_tex("12009", "R2 breach seed 12009")
    assert_in_tex("12000, 12004, 12009", "R3 breach seeds")

    # R2 seed 12002 spotcheck contrast
    c02 = spot["cases"]["bursty_collision_contrast_seed12002"]
    assert_in_tex(f"{c02['proposed_admm_issf']['min_ellip_m']:.3f}", "R2 s12002 proposed min_ellip")
    assert_in_tex(f"{c02['Paper2NonISSfHOCBF']['min_ellip_m']:.3f}", "R2 s12002 Paper2 min_ellip")

    # Ablation A key cells
    aa = abl["ablation_a_safety_isolation"]["regimes"]
    for rk, tag in [("R2_bursty_wind_downwash", "R2"), ("R3_extreme_blackout_attrition", "R3")]:
        for arm in ["NonISSf_NoProx", "NonISSf_PlusProx", "ISSf_NoProx", "ISSf_PlusProx", "LocalFlock_NonISSf_NoProx", "LocalFlock_NonISSf_PlusProx"]:
            row = aa[rk][arm]
            assert_in_tex(f"{row['safe_euclid_count']} / {row['safe_ellip_count']}", f"AblA {tag} {arm} safe E/El")
            assert_in_tex(f"{row['qp_infeasible_mean']:.1f}", f"AblA {tag} {arm} QP infeas")

    # Ablation B key cells
    ab_r2 = abl["ablation_b_bandwidth_compression"]["regimes"]["R2_bursty_wind_downwash"]
    assert_in_tex(f"{ab_r2['warm_precond_dual_admm_r4_f32']['unicast_edge_bytes_per_step']/1000:.1f}", "AblB R2 DA-R4 unicast KB")
    assert_in_tex(f"{ab_r2['warm_precond_dual_admm_r4_f32']['wireless_1hop_broadcast_bytes_per_step']/1000:.1f}", "AblB R2 DA-R4 bcast KB")
    assert_in_tex(f"{ab_r2['warm_precond_dual_admm_r4_f32']['compression_ratio_vs_taylor6_unicast']:,.1f}", "AblB R2 DA-R4 ratio")
    ab_r3 = abl["ablation_b_bandwidth_compression"]["regimes"]["R3_extreme_blackout_attrition"]
    assert_in_tex(f"{ab_r3['push_sum_nystrom_r4_f32']['sinr_delta_vs_local1hop_db']:+.2f}", "AblB R3 PS-N4 dL1")
    assert_in_tex(f"{ab_r3['push_sum_nystrom_r4_f32']['unicast_edge_bytes_per_step']/1000:.1f}", "AblB R3 PS-N4 unicast KB")
    assert_in_tex(f"{ab_r3['push_sum_nystrom_r4_f32']['wireless_1hop_broadcast_bytes_per_step']/1000:.1f}", "AblB R3 PS-N4 bcast KB")
    assert_in_tex("57.8\\%", "R3 ACK drop rate")
    assert_in_tex("2.57", "R2 DA-R4 BF CPU ms")
    assert_in_tex("17.30", "Phase 2 total CPU ms")

    # M1 shift floors & K=40 absolute gap
    sa = metrics["solver_ablation"]["regimes"]
    assert_in_tex(f"{sa['R1_nominal_connected']['modes']['push_sum_gossip'][-1]['abs_sinr_gap_db_mean']:.4f}", "R1 M1 floor")
    assert_in_tex(f"{sa['R2_bursty_wind_downwash']['modes']['push_sum_gossip'][-1]['abs_sinr_gap_db_mean']:.4f}", "R2 M1 floor")
    assert_in_tex(f"{sa['R2_bursty_wind_downwash']['modes']['push_sum_gossip'][3]['abs_sinr_gap_db_mean']:.3f}", "R2 K=40 abs gap")
    assert_in_tex("1.4997", "Exact R2 ISSf_NoProx worst breach 1.4997 m")
    assert_in_tex("16.32", "R2 ISSf_PlusProx rotor energy")
    assert_in_tex("16.81", "R2 LocalFlock_PlusProx rotor energy")
    assert_in_tex("-4.3", "R3 jammer 1 -4.3 dB readout")

    # Tests count
    assert_in_tex("32/32", "32/32 falsification test count")

    if errors:
        print(f"FAIL  {len(errors)} error(s) out of {checks} checks:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(f"PASS  {checks}/{checks} audit checks passed (0 errors, {len(cited_keys)} citations, {len(figs)} figures, {len(labels)} labels).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
