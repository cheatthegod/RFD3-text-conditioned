#!/usr/bin/env python3
"""Aggregate scTM, TM-score/GDT-TS, and Foldseek into one four-group summary JSON
and print a markdown table.

Reads:
  metrics/sctm_A_vanilla.json
  metrics/sctm_C_v3.json
  metrics/sctm_v4.json
  metrics/sctm_D_retrieval.json
  metrics/tmscore_gdtts_four_group.json
  metrics/foldseek_four_group.json

Writes: metrics/four_group_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
M = ROOT / "metrics"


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
    return {"TM_med": s.get("tm_median"), "GDT_med": s.get("gdt_median"), "Pass_TM_0.5": s.get("pass_tm_0.5"), "n": s.get("n")}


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
    tm = load(M / "tmscore_gdtts_four_group.json")
    fs = load(M / "foldseek_four_group.json")

    groups = {}
    for grp in ("A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval"):
        g = {}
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
            g.update({"TM_med": tmm["TM_med"], "GDT_med": tmm["GDT_med"], "Pass_TM_0.5": tmm["Pass_TM_0.5"]})
        fss = fs_summary(fs, grp)
        if fss:
            g.update(fss)
        groups[grp] = g

    out = {"groups": groups}
    out_path = M / "four_group_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}\n")

    def fmt(v, fmt_str="6.3f", na="--"):
        if v is None:
            return na
        if isinstance(v, str):
            return v
        try:
            return format(v, fmt_str)
        except Exception:
            return str(v)

    # markdown table
    print("# Four-group comparison")
    print()
    print("| Group        | scRMSD pass<1.5 | scRMSD med | TM med | GDT med | Foldseek any-hit | Foldseek best TM med |")
    print("|--------------|-----------------|-----------:|-------:|--------:|------------------|---------------------:|")
    for grp in ("A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval"):
        g = groups[grp]
        print(f"| {grp:<12} | {fmt(g.get('scRMSD_pass_1.5'), na='--'):<15} "
              f"| {fmt(g.get('scRMSD_med'), '8.2f'):>10} "
              f"| {fmt(g.get('TM_med'), '6.3f'):>6} "
              f"| {fmt(g.get('GDT_med'), '6.3f'):>7} "
              f"| {fmt(g.get('FS_anyhit'), na='--'):<16} "
              f"| {fmt(g.get('FS_best_TM_med'), '6.3f'):>19} |")


if __name__ == "__main__":
    main()
