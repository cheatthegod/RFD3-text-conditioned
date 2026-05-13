#!/usr/bin/env python3
"""Aggregate scTM (existing), TM-score/GDT-TS, and Foldseek for the EIGHT groups
into one summary JSON + a flat CSV, and print the final markdown mega-table.

Reads:
  metrics/sctm_A_vanilla.json
  metrics/sctm_C_v3.json
  metrics/sctm_v4_20match.json | sctm_v4_20.json | sctm_v4.json   (best-available)
  metrics/sctm_D_retrieval.json
  metrics/tmscore_gdtts_eight_group.json
  metrics/foldseek_eight_group.json

Writes:
  metrics/eight_group_summary.json
  metrics/eight_group_summary.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
M = ROOT / "metrics"

GROUPS_ORDER = [
    "A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval",
    "Pinal", "ProDVa", "CFP-Gen", "DPLM",
]

# Known mean pLDDT from inference logs (for groups whose B-factor is sequence pLDDT)
KNOWN_PLDDT = {
    "Pinal":   85.7,
    "ProDVa":  45.8,
    "CFP-Gen": 71.9,
    "DPLM":    None,   # unconditional co-gen, no separate seq-quality reported
}


def load(p: Path):
    return json.load(open(p)) if p.exists() else None


def sctm_summary(sctm):
    if sctm is None:
        return None
    s = sctm.get("summary", {})
    return {
        "pass_strict_1.5": s.get("pass_strict_1.5"),
        "scRMSD_med": s.get("scRMSD_median"),
        "scRMSD_mean": s.get("scRMSD_mean"),
        "n": s.get("n_evaluated"),
    }


def tm_summary(tm, grp):
    if tm is None:
        return None
    s = tm["summary"].get(grp, {})
    return {
        "TM_med": s.get("tm_median"),
        "GDT_med": s.get("gdt_median"),
        "Pass_TM_0.5": s.get("pass_tm_0.5"),
        "n": s.get("n"),
        "plddt_mean": s.get("plddt_mean"),
    }


def fs_summary(fs, grp):
    if fs is None:
        return None
    s = fs["summary"].get(grp, {})
    return {
        "FS_anyhit": f"{s.get('n_with_any_hit', 0)}/{s.get('n', 0)}",
        "FS_evalue<1e-3": f"{s.get('n_with_evalue_lt_1e-3', 0)}/{s.get('n', 0)}",
        "FS_best_TM_med": s.get("best_tmscore_median"),
        "FS_evalue_med_log10": s.get("best_evalue_median_log10"),
    }


def main():
    sctm = {
        "A_vanilla": load(M / "sctm_A_vanilla.json"),
        "C_v3_ft": load(M / "sctm_C_v3.json"),
        "V4_v4_ft": load(M / "sctm_v4_20match.json") or load(M / "sctm_v4_20.json") or load(M / "sctm_v4.json"),
        "D_retrieval": load(M / "sctm_D_retrieval.json"),
    }
    tm = load(M / "tmscore_gdtts_eight_group.json")
    fs = load(M / "foldseek_eight_group.json")

    groups = {}
    for grp in GROUPS_ORDER:
        g = {}
        # scRMSD: only for diffusion / retrieval (already-computed)
        sc = sctm_summary(sctm.get(grp))
        if sc:
            g.update({
                "scRMSD_pass_1.5": sc["pass_strict_1.5"],
                "scRMSD_med": sc["scRMSD_med"],
                "scRMSD_mean": sc["scRMSD_mean"],
                "n_sctm": sc["n"],
            })
        tmm = tm_summary(tm, grp)
        if tmm:
            g.update({
                "n": tmm["n"],
                "TM_med": tmm["TM_med"],
                "GDT_med": tmm["GDT_med"],
                "Pass_TM_0.5": tmm["Pass_TM_0.5"],
                "pLDDT_from_pdb": tmm["plddt_mean"],
            })
        fss = fs_summary(fs, grp)
        if fss:
            g.update(fss)
        g["pLDDT_known"] = KNOWN_PLDDT.get(grp)
        groups[grp] = g

    out = {"groups": groups}
    out_path = M / "eight_group_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")

    # ----- CSV -----
    csv_path = M / "eight_group_summary.csv"
    header = [
        "Group", "n",
        "TM_med", "GDT_med",
        "scRMSD_med", "scRMSD_pass_1.5",
        "FS_anyhit", "FS_evalue<1e-3", "FS_best_TM_med",
        "pLDDT",
    ]
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for grp in GROUPS_ORDER:
            g = groups[grp]
            plddt = g.get("pLDDT_known")
            if plddt is None:
                plddt = g.get("pLDDT_from_pdb")
            w.writerow([
                grp,
                g.get("n", g.get("n_sctm", "")),
                f"{g['TM_med']:.3f}" if g.get("TM_med") is not None else "--",
                f"{g['GDT_med']:.3f}" if g.get("GDT_med") is not None else "--",
                f"{g['scRMSD_med']:.2f}" if g.get("scRMSD_med") is not None else "--",
                g.get("scRMSD_pass_1.5", "--"),
                g.get("FS_anyhit", "--"),
                g.get("FS_evalue<1e-3", "--"),
                f"{g['FS_best_TM_med']:.3f}" if g.get("FS_best_TM_med") is not None else "--",
                f"{plddt:.1f}" if isinstance(plddt, (int, float)) else "--",
            ])
    print(f"Wrote {csv_path}")

    # ----- Markdown mega-table -----
    print()
    print("# Eight-group mega-comparison (text -> protein structure)")
    print()
    print("| Group        | n  | TM med | GDT med | scRMSD med | scRMSD pass<1.5 | Foldseek any-hit | best TM med | pLDDT med |")
    print("|--------------|----|--------|---------|------------|-----------------|------------------|-------------|-----------|")
    for grp in GROUPS_ORDER:
        g = groups[grp]
        n = g.get("n") or g.get("n_sctm") or 0
        tm_med = f"{g['TM_med']:.3f}" if g.get("TM_med") is not None else "--"
        gdt_med = f"{g['GDT_med']:.3f}" if g.get("GDT_med") is not None else "--"
        scrmsd_med = f"{g['scRMSD_med']:.2f}" if g.get("scRMSD_med") is not None else "--"
        scrmsd_pass = g.get("scRMSD_pass_1.5", "--")
        fs_any = g.get("FS_anyhit", "--")
        fs_tm = f"{g['FS_best_TM_med']:.3f}" if g.get("FS_best_TM_med") is not None else "--"
        plddt = g.get("pLDDT_known")
        if plddt is None:
            plddt = g.get("pLDDT_from_pdb")
        plddt_s = f"{plddt:.1f}" if isinstance(plddt, (int, float)) else "n/a"
        print(f"| {grp:<12} | {n:>2} | {tm_med:>6} | {gdt_med:>7} | {scrmsd_med:>10} | {scrmsd_pass:<15} | {fs_any:<16} | {fs_tm:>11} | {plddt_s:>9} |")


if __name__ == "__main__":
    main()
