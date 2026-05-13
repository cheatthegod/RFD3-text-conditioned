#!/usr/bin/env python
"""Compute per-protein plDDT statistics from AlphaFoldDB v6 PDB files.

AlphaFoldDB stores plDDT in the standard PDB B-factor column. This script
extracts the per-CA plDDT for each AFDB structure listed in an input parquet/CSV
and writes a parquet with columns:
  accession         : str
  mean_plddt        : float
  min_plddt         : float
  frac_low_plddt    : float   fraction of residues with plDDT < 50
  n_residues        : int

Run on lthpc:
  python compute_afdb_plddt.py \\
      --csv /data/workspace/caiqingran/protein_design_v2/data/prot2text_v2_full.parquet \\
      --pdb_dir /home/caiqingran/workspace/protein_design/AlphaFoldDB/swissprot_pdb_v6 \\
      --out /data/workspace/caiqingran/protein_design_v2/data/afdb_plddt.parquet \\
      --workers 16
"""

from __future__ import annotations

import argparse
import gzip
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

LOW_PLDDT_THR = 50.0


def compute_one(path_str: str, accession: str) -> dict:
    fp = Path(path_str)
    if not fp.exists():
        return {"accession": accession, "mean_plddt": np.nan, "min_plddt": np.nan,
                "frac_low_plddt": np.nan, "n_residues": 0}
    plddts: list[float] = []
    last_resseq = None
    try:
        opener = gzip.open if str(fp).endswith(".gz") else open
        with opener(fp, "rt", encoding="latin-1") as fh:
            for line in fh:
                if not line.startswith("ATOM"):
                    continue
                # CA atom only -> one plDDT per residue
                if line[12:16].strip() != "CA":
                    continue
                if len(line) < 66:
                    continue
                try:
                    plddt = float(line[60:66])
                except ValueError:
                    continue
                resseq = line[22:27]
                if resseq != last_resseq:
                    plddts.append(plddt)
                    last_resseq = resseq
    except Exception:  # noqa: BLE001
        return {"accession": accession, "mean_plddt": np.nan, "min_plddt": np.nan,
                "frac_low_plddt": np.nan, "n_residues": 0}
    if not plddts:
        return {"accession": accession, "mean_plddt": np.nan, "min_plddt": np.nan,
                "frac_low_plddt": np.nan, "n_residues": 0}
    arr = np.asarray(plddts, dtype=np.float32)
    return {
        "accession": accession,
        "mean_plddt": float(arr.mean()),
        "min_plddt": float(arr.min()),
        "frac_low_plddt": float((arr < LOW_PLDDT_THR).mean()),
        "n_residues": int(len(arr)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path,
                   help="parquet or CSV with columns accession, path")
    p.add_argument("--pdb_dir", type=Path, default=None,
                   help="If given, derive path = pdb_dir / AF-{ACC}-F1-model_v6.pdb.gz")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    if args.csv.suffix in (".parquet", ".pq"):
        df = pd.read_parquet(args.csv)
    else:
        df = pd.read_csv(args.csv)
    print(f"[load] {len(df):,} rows", file=sys.stderr)

    if "path" not in df.columns:
        if args.pdb_dir is None:
            raise SystemExit("input has no `path` column and --pdb_dir was not given")
        df["path"] = df["accession"].apply(lambda a: str(args.pdb_dir / f"AF-{a}-F1-model_v6.pdb.gz"))

    rows = []
    n_done = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(compute_one, p, a): a
            for p, a in zip(df["path"].astype(str), df["accession"].astype(str))
        }
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            n_done += 1
            if n_done % 10000 == 0:
                dt = time.time() - t0
                print(f"  {n_done}/{len(df)}  {dt:.0f}s  {n_done/max(dt,1):.0f}/s", file=sys.stderr)

    out_df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)

    # Print quick stats
    valid = out_df.dropna(subset=["mean_plddt"])
    print(f"[OUT] {args.out}  rows={len(out_df):,}  valid={len(valid):,}", file=sys.stderr)
    if len(valid):
        print(f"  mean_plddt:  mean={valid.mean_plddt.mean():.1f}  median={valid.mean_plddt.median():.1f}", file=sys.stderr)
        for thr in (50, 60, 70, 80, 90):
            n = (valid.mean_plddt > thr).sum()
            print(f"  mean_plddt > {thr}: {n:,} ({n/len(valid)*100:.1f}%)", file=sys.stderr)
        for thr in (0.05, 0.1, 0.2, 0.3):
            n = (valid.frac_low_plddt < thr).sum()
            print(f"  frac<50 < {thr}: {n:,} ({n/len(valid)*100:.1f}%)", file=sys.stderr)


if __name__ == "__main__":
    main()
