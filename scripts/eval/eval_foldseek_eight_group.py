#!/usr/bin/env python3
"""Foldseek search for EIGHT protein-design groups.

A_vanilla / C_v3_ft / V4_v4_ft: sliced first L residues
D_retrieval: real-PDB CA-only structures (gz)
Pinal / ProDVa / CFP-Gen / DPLM: ESMFold-folded full pdb

Output: metrics/foldseek_eight_group.json
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

ROOT = Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3")
METRICS_DIR = ROOT / "metrics"
OUT_PATH = METRICS_DIR / "foldseek_eight_group.json"
FOLDSEEK = "/home/ubuntu/.local/bin/foldseek"

DEFAULT_DB = "/home/ubuntu/foldseek_db/pdb_db"
FALLBACK_DB = "/home/ubuntu/foldseek_db/minigt_db"

GROUPS_ORDER = [
    "A_vanilla", "C_v3_ft", "V4_v4_ft", "D_retrieval",
    "Pinal", "ProDVa", "CFP-Gen", "DPLM",
]
TARGET_ACCS = [
    "A0M2K0", "A1A4L0", "A1BEI1", "A1BHJ1", "A1WXX0",
    "A2BTM6", "A2BU00", "A2SR44", "A3PGM1", "A4FW56",
    "A4X4W1", "A5F2Y7", "A5FPF7", "A6TD85", "A6VM61",
    "A6ZPY9", "A7IAU7", "A7IC03", "A8Z668", "B0G143",
]


def slice_pdb_first_L_residues(src: Path, dst: Path, L: int) -> int:
    kept = 0
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith("ATOM"):
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                if 1 <= resseq <= L:
                    fout.write(line); kept += 1
            elif line.startswith(("TER", "END", "HEADER", "TITLE")):
                continue
        fout.write("TER\nEND\n")
    return kept


def decompress_gz(src: Path, dst: Path) -> None:
    with gzip.open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(fin.read())


def acc_from_diffusion_name(name: str) -> str:
    m = re.match(r"___afdb_plddt____([A-Z0-9]+)__1_____\.pdb$", name)
    return m.group(1) if m else name


def count_residues(pdb_path: Path) -> int:
    seen = set()
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    seen.add(int(line[22:26]))
                except ValueError:
                    pass
    return max(seen) if seen else 0


def prepare_queries(workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    queries_dir = workdir / "queries"
    queries_dir.mkdir(exist_ok=True)
    with open(METRICS_DIR / "sctm_A_vanilla.json") as f:
        A = json.load(f)
    with open(METRICS_DIR / "sctm_C_v3.json") as f:
        C = json.load(f)
    with open(METRICS_DIR / "sctm_D_retrieval.json") as f:
        D = json.load(f)

    groups = {k: [] for k in GROUPS_ORDER}

    # A_vanilla
    A_dir = ROOT / "sanity_vanilla_clean"; A_fb = ROOT / "sanity_vanilla"
    for entry in A["per_protein"]:
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_diffusion_name(pdb_name)
        src = A_dir / pdb_name
        if not src.exists():
            src = A_fb / pdb_name
        if not src.exists():
            print(f"  [A] missing {acc}", file=sys.stderr); continue
        qid = f"A__{acc}"
        dst = queries_dir / f"{qid}.pdb"
        slice_pdb_first_L_residues(src, dst, L)
        groups["A_vanilla"].append({"acc": acc, "L": L, "query_id": qid})

    # C_v3_ft
    C_dir = ROOT / "sanity_v3_clean"
    for entry in C["per_protein"]:
        pdb_name = entry["pdb"]; L = entry["L"]; acc = acc_from_diffusion_name(pdb_name)
        src = C_dir / pdb_name
        if not src.exists():
            print(f"  [C] missing {acc}", file=sys.stderr); continue
        qid = f"C__{acc}"
        dst = queries_dir / f"{qid}.pdb"
        slice_pdb_first_L_residues(src, dst, L)
        groups["C_v3_ft"].append({"acc": acc, "L": L, "query_id": qid})

    # V4_v4_ft (auto-list dir)
    V4_dir = ROOT / "sanity_v4_20match"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_full20"
    if not V4_dir.exists():
        V4_dir = ROOT / "sanity_v4_clean"
    for pdb_path in sorted(V4_dir.glob("___afdb_plddt____*.pdb")):
        L = count_residues(pdb_path)
        if not L:
            continue
        acc = acc_from_diffusion_name(pdb_path.name)
        qid = f"V__{acc}"
        dst = queries_dir / f"{qid}.pdb"
        slice_pdb_first_L_residues(pdb_path, dst, L)
        groups["V4_v4_ft"].append({"acc": acc, "L": L, "query_id": qid})

    # D_retrieval
    D_dir = ROOT / "retrieval_neighbors"
    for entry in D["per_protein"]:
        nb_pdb = entry["pdb"]; nb_acc = nb_pdb.split(".")[0]; L = entry["L"]
        src = D_dir / nb_pdb
        if not src.exists():
            print(f"  [D] missing {nb_acc}", file=sys.stderr); continue
        qid = f"D__{nb_acc}"
        dst = queries_dir / f"{qid}.pdb"
        decompress_gz(src, dst)
        groups["D_retrieval"].append({"acc": nb_acc, "L": L, "query_id": qid})

    # ESMFold groups
    esmfold_specs = [
        ("Pinal",   "P__", ROOT / "sanity_pinal_clean"),
        ("ProDVa",  "Pr_", ROOT / "sanity_prodva_clean"),
        ("CFP-Gen", "CFG", ROOT / "sanity_cfpgen_clean"),
        ("DPLM",    "DPL", ROOT / "sanity_dplm_clean"),
    ]
    for grp_name, prefix, grp_dir in esmfold_specs:
        for acc in TARGET_ACCS:
            src = grp_dir / f"{acc}.pdb"
            if not src.exists():
                print(f"  [{grp_name}] missing {acc}", file=sys.stderr); continue
            L = count_residues(src)
            qid = f"{prefix}__{acc}"
            dst = queries_dir / f"{qid}.pdb"
            shutil.copy(src, dst)
            groups[grp_name].append({"acc": acc, "L": L, "query_id": qid})

    return {"queries_dir": str(queries_dir), "groups": groups}


def run_batched_search(queries_dir: Path, db_path: str, hits_tsv: Path, tmp_dir: Path) -> None:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        FOLDSEEK, "easy-search", str(queries_dir), db_path, str(hits_tsv), str(tmp_dir),
        "-e", "1e-1", "--max-seqs", "50", "-s", "7.5",
        "--alignment-type", "1",
        "--format-output", "query,target,evalue,bits,alntmscore,fident,alnlen",
        "--threads", "8",
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def parse_hits_per_query(hits_tsv: Path) -> dict:
    out: dict[str, list[dict]] = {}
    if not hits_tsv.exists():
        return out
    with open(hits_tsv) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            q, t, ev, bits, tm, fid, aln = parts[:7]
            out.setdefault(q, []).append({
                "target": t, "evalue": float(ev), "bits": float(bits),
                "alntmscore": float(tm), "fident": float(fid), "alnlen": int(aln),
            })
    return out


def per_query_stats(hits: list[dict]) -> dict:
    if not hits:
        return {"n_hits": 0, "best_evalue": None, "best_bits": None, "best_tmscore": None, "best_target": None}
    best = sorted(hits, key=lambda r: r["evalue"])[0]
    return {
        "n_hits": len(hits),
        "best_evalue": best["evalue"],
        "best_bits": max(r["bits"] for r in hits),
        "best_tmscore": max(r["alntmscore"] for r in hits),
        "best_target": best["target"],
    }


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    n_with_hit = sum(1 for r in rows if r["n_hits"] > 0)
    n_signif = sum(1 for r in rows if r["best_evalue"] is not None and r["best_evalue"] < 1e-3)
    evalues = [r["best_evalue"] for r in rows if r["best_evalue"] is not None and r["best_evalue"] > 0]
    log10s = [math.log10(v) for v in evalues]
    tms = [r["best_tmscore"] for r in rows if r["best_tmscore"] is not None]
    return {
        "n": n,
        "n_with_any_hit": n_with_hit,
        "n_with_evalue_lt_1e-3": n_signif,
        "best_evalue_median_log10": (statistics.median(log10s) if log10s else None),
        "best_tmscore_median": (statistics.median(tms) if tms else None),
    }


def main():
    t0 = time.time()
    METRICS_DIR.mkdir(exist_ok=True)
    db_path = DEFAULT_DB
    if not Path(db_path + ".dbtype").exists() and not Path(db_path).exists():
        print(f"PDB DB not at {db_path}, falling back to {FALLBACK_DB}", file=sys.stderr)
        db_path = FALLBACK_DB
    print(f"Using DB: {db_path}", flush=True)

    with tempfile.TemporaryDirectory(prefix="foldseek_eight_") as tdstr:
        td = Path(tdstr)
        prep = prepare_queries(td)
        queries_dir = Path(prep["queries_dir"]); groups = prep["groups"]
        n_total = sum(len(v) for v in groups.values())
        print(f"Prepared {n_total} query PDBs in {queries_dir}", flush=True)

        hits_tsv = td / "hits.m8"
        run_batched_search(queries_dir, db_path, hits_tsv, td / "tmp")
        per_q = parse_hits_per_query(hits_tsv)

        results = {"db_path": db_path, "summary": {}, "per_protein": {k: [] for k in groups.keys()}}
        for grp, items in groups.items():
            for it in items:
                qid = it["query_id"]
                stats = per_query_stats(per_q.get(qid, []))
                results["per_protein"][grp].append({"acc": it["acc"], "L": it["L"], **stats})
            results["summary"][grp] = summarize_group(results["per_protein"][grp])

        OUT_PATH.write_text(json.dumps(results, indent=2))
        elapsed = time.time() - t0
        print(f"\nWrote {OUT_PATH}  (elapsed {elapsed/60:.1f} min)\n", flush=True)

    s = results["summary"]
    print(f"\n=== Foldseek eight-group summary (DB={db_path}) ===")
    print(f"{'Group':<13}{'n':>4}  {'any_hit':>9}  {'evalue<1e-3':>13}  {'med_best_evalue':>18}  {'med_best_TM':>13}")
    for grp in GROUPS_ORDER:
        gs = s[grp]
        log10med = gs["best_evalue_median_log10"]
        med_ev = ("--" if log10med is None else f"1e{log10med:+.2f}")
        med_tm = ("--" if gs["best_tmscore_median"] is None else f"{gs['best_tmscore_median']:.3f}")
        any_hit = f"{gs['n_with_any_hit']}/{gs['n']}"
        signif = f"{gs['n_with_evalue_lt_1e-3']}/{gs['n']}"
        print(f"{grp:<13}{gs['n']:>4}  {any_hit:>9}  {signif:>13}  {med_ev:>18}  {med_tm:>13}")


if __name__ == "__main__":
    main()
