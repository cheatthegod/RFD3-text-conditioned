#!/usr/bin/env python
"""Combine plDDT-filtered AFDB+Prot2Text with RCSB-PDB ProteinChat into one
unified train/val/test set.

Strategy
--------
1. AFDB+Prot2Text v2 source: keep entries with `mean_plddt > min_mean_plddt`
   AND `frac_low_plddt < max_frac_low`. These have AF-predicted structures plus
   UniProt CC FUNCTION text.

2. RCSB-PDB source: real experimental structures plus paper-abstract /
   polymer-entity-description text. (No plDDT filter; experimental quality
   varies but the structure itself is real.)

3. Splits: hash-based on the row's grouping key (accession for AFDB, pdb_id for
   RCSB) -> 90/5/5. Ensures all chains of the same protein land in the same split.
   The two sources may overlap on UniProt protein but example_ids are distinct
   (different chain / structure source), and we do not attempt to cross-reference;
   acceptable for a research training set, can revisit with MMSeqs2 clustering.

Output
------
  combined_full.parquet : all kept rows (AFDB-filtered + RCSB)
  train_combined.csv / val_combined.csv / test_combined.csv : split CSVs
  Columns: example_id, accession_or_id, chain, path, sequence_length,
           function_text, source ('afdb_plddt_filtered' or 'rcsb_pdb'),
           source_split.

Run:
  python build_combined_dataset.py \\
      --afdb_parquet /data/workspace/caiqingran/protein_design_v2/data/prot2text_v2_full.parquet \\
      --afdb_plddt /data/workspace/caiqingran/protein_design_v2/data/afdb_plddt.parquet \\
      --rcsb_parquet /data/workspace/caiqingran/protein_design_v2/data_proteinchat/rcsb_proteinchat.parquet \\
      --out_dir /data/workspace/caiqingran/protein_design_v2/data_combined \\
      --min_mean_plddt 70 --max_frac_low 0.2
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd


def hash_split(key: str) -> str:
    h = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 1000
    if h < 50:
        return "test"
    if h < 100:
        return "val"
    return "train"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--afdb_parquet", required=True, type=Path)
    p.add_argument("--afdb_plddt", required=True, type=Path)
    p.add_argument("--rcsb_parquet", required=True, type=Path)
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--min_mean_plddt", type=float, default=70.0)
    p.add_argument("--max_frac_low", type=float, default=0.2)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # AFDB (Prot2Text v2 + plDDT join + filter)
    # ------------------------------------------------------------------
    afdb = pd.read_parquet(args.afdb_parquet)
    plddt = pd.read_parquet(args.afdb_plddt)
    afdb = afdb.merge(plddt, on="accession", how="left")
    n_total_afdb = len(afdb)
    afdb_kept = afdb[
        (afdb["mean_plddt"] > args.min_mean_plddt)
        & (afdb["frac_low_plddt"] < args.max_frac_low)
        & (afdb["mean_plddt"].notna())
    ].copy()
    n_keep_afdb = len(afdb_kept)
    print(
        f"[afdb] kept {n_keep_afdb:,} / {n_total_afdb:,} "
        f"({n_keep_afdb / max(n_total_afdb,1) * 100:.1f}%) "
        f"after plDDT filter (mean > {args.min_mean_plddt}, frac<50 < {args.max_frac_low})",
        file=sys.stderr,
    )

    afdb_kept = afdb_kept.rename(columns={"accession": "accession_or_id"})
    afdb_kept["chain"] = "1"  # Prot2Text v2 example_id used "1" as chain placeholder
    # Re-derive example_id with the same {[ds]}{acc}{chain}{[]} format.
    afdb_kept["example_id"] = (
        "{['afdb_plddt']}{" + afdb_kept["accession_or_id"].astype(str) + "}{1}{[]}"
    )
    afdb_kept["source"] = "afdb_plddt_filtered"
    afdb_kept["source_split"] = afdb_kept["accession_or_id"].apply(hash_split)
    afdb_out = afdb_kept[
        [
            "example_id",
            "accession_or_id",
            "chain",
            "path",
            "sequence_length",
            "function_text",
            "source",
            "source_split",
        ]
    ]

    # ------------------------------------------------------------------
    # RCSB (full, no plDDT filter)
    # ------------------------------------------------------------------
    rcsb = pd.read_parquet(args.rcsb_parquet)
    rcsb = rcsb.rename(columns={"pdb_id": "accession_or_id"})
    if "path" not in rcsb.columns:
        # Should already be in (post split_rcsb_dataset.py).
        raise SystemExit("rcsb parquet missing `path` column; run split_rcsb_dataset.py first")
    if "source" not in rcsb.columns:
        rcsb["source"] = "rcsb_pdb"
    if "source_split" not in rcsb.columns:
        rcsb["source_split"] = rcsb["accession_or_id"].apply(hash_split)
    rcsb_out = rcsb[
        [
            "example_id",
            "accession_or_id",
            "chain",
            "path",
            "sequence_length",
            "function_text",
            "source",
            "source_split",
        ]
    ]
    print(f"[rcsb] kept {len(rcsb_out):,} (no plDDT filter)", file=sys.stderr)

    # ------------------------------------------------------------------
    # Combine
    # ------------------------------------------------------------------
    combined = pd.concat([afdb_out, rcsb_out], ignore_index=True)
    print(f"[combined] {len(combined):,} rows", file=sys.stderr)

    combined.to_parquet(args.out_dir / "combined_full.parquet", index=False)
    print(f"[OUT] {args.out_dir / 'combined_full.parquet'}", file=sys.stderr)

    for split in ("train", "val", "test"):
        sub = combined[combined["source_split"] == split].copy()
        out_csv = args.out_dir / f"{split}_combined.csv"
        sub.to_csv(out_csv, index=False)
        n_a = (sub["source"] == "afdb_plddt_filtered").sum()
        n_r = (sub["source"] == "rcsb_pdb").sum()
        print(
            f"[OUT] {out_csv}  rows={len(sub):,}  (afdb_plddt={n_a:,} rcsb={n_r:,})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
