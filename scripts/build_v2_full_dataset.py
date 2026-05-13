#!/usr/bin/env python
"""Build v2.0 expanded SwissProt + AFDB v6 training dataset.

Combines:
  1. Existing Prot2Text 244K parquets (already-cleaned function text + Prot2Text splits)
  2. UniProt Swiss-Prot full ~570K (parsed by parse_uniprot_sprot.py)
  3. AlphaFoldDB swissprot_pdb_v6 PDB filenames (filter to UniProt accessions with structures)

Output:
  - prot2text_v2_full.parquet : every accession with text + AF structure path
  - train_v2_full.csv         : 95% train (~470K rows); columns example_id,path,accession,sequence_length,function_text
  - val_v2.csv                : 2.5% val
  - test_v2.csv               : 2.5% test (overlap with v1.3 test_full preserved as a subset)
  - cumulative stats printed to stderr

Splitting strategy:
  - Pull v1.3 split labels (train/val/test) from Prot2Text parquets where available.
  - For new UniProt-only entries, deterministic random split using sha1(accession).

Run:
  python build_v2_full_dataset.py \\
      --uniprot_parquet /data/workspace/caiqingran/protein_design_v2/data/uniprot_sprot.parquet \\
      --prot2text_dir   /home/caiqingran/workspace/protein_design/Prot2Text-Data/data \\
      --afdb_dir        /home/caiqingran/workspace/protein_design/AlphaFoldDB/swissprot_pdb_v6 \\
      --out_dir         /data/workspace/caiqingran/protein_design_v2/data
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import pandas as pd

# Length filter (matches v1.3 rfd3_monomer_64_1024 conventions)
MIN_LEN = 64
MAX_LEN = 1024

# Standard 20 AAs (drop entries with non-standard residues)
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def deterministic_split(accession: str) -> str:
    """sha1-based 95/2.5/2.5 split."""
    h = int(hashlib.sha1(accession.encode("utf-8")).hexdigest(), 16) % 1000
    if h < 25:
        return "test"
    if h < 50:
        return "val"
    return "train"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uniprot_parquet", required=True, type=Path)
    p.add_argument("--prot2text_dir", required=True, type=Path,
                   help="Dir containing train/validation/test parquet files.")
    p.add_argument("--afdb_dir", required=True, type=Path,
                   help="Dir containing AF-{ACC}-F1-model_v6.pdb.gz files.")
    p.add_argument("--out_dir", required=True, type=Path)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load AFDB structure availability set
    print("[step 1] scan AFDB", file=sys.stderr)
    t0 = time.time()
    afdb_files = list(args.afdb_dir.glob("AF-*-F1-model_v6.pdb*"))
    afdb_acc: dict[str, str] = {}
    for fp in afdb_files:
        # AF-A0A024IK01-F1-model_v6.pdb.gz
        name = fp.name
        try:
            acc = name.split("-")[1]
            afdb_acc[acc] = str(fp)
        except IndexError:
            continue
    print(
        f"  AFDB structures: {len(afdb_acc):,} ({time.time()-t0:.1f}s)",
        file=sys.stderr,
    )

    # 2. Load Prot2Text parquets (with their splits)
    print("[step 2] load Prot2Text 244K", file=sys.stderr)
    t0 = time.time()
    p2t_frames = []
    for split, fname in [
        ("train", "train-00000-of-00001.parquet"),
        ("val", "validation-00000-of-00001.parquet"),
        ("test", "test-00000-of-00001.parquet"),
    ]:
        path = args.prot2text_dir / fname
        if not path.exists():
            print(f"  WARN: {path} not found, skipping", file=sys.stderr)
            continue
        df = pd.read_parquet(path)
        df["source_split"] = split
        df["source"] = "prot2text"
        p2t_frames.append(df)
        print(f"  {split:>5s}: {len(df):>7d} rows  cols={list(df.columns)[:6]}",
              file=sys.stderr)
    p2t = pd.concat(p2t_frames, ignore_index=True) if p2t_frames else pd.DataFrame()
    print(f"  Prot2Text total: {len(p2t):,} ({time.time()-t0:.1f}s)", file=sys.stderr)

    # Identify accession column heuristically
    p2t_acc_col = None
    for c in ("AlphaFoldDB", "uniprot_id", "accession", "uniprot_accession", "id"):
        if c in p2t.columns:
            p2t_acc_col = c
            break
    if p2t_acc_col is None:
        # Fallback to first non-text col
        for c in p2t.columns:
            if c not in ("function", "function_text", "sequence", "sequence_length"):
                p2t_acc_col = c
                break
    if p2t_acc_col is None:
        raise ValueError(f"Couldn't infer accession column from {list(p2t.columns)}")
    print(f"  P2T accession column: {p2t_acc_col!r}", file=sys.stderr)
    p2t["accession"] = p2t[p2t_acc_col].astype(str)
    # Pull function text from p2t (column may be 'function')
    p2t_text_col = "function_text" if "function_text" in p2t.columns else "function"
    if p2t_text_col not in p2t.columns:
        raise ValueError(f"No function text column in Prot2Text; cols={list(p2t.columns)}")
    p2t["function_text"] = p2t[p2t_text_col].astype(str)

    # 3. Load UniProt parsed parquet
    print("[step 3] load UniProt SwissProt full", file=sys.stderr)
    t0 = time.time()
    uni = pd.read_parquet(args.uniprot_parquet)
    print(
        f"  UniProt: {len(uni):,} rows  cols={list(uni.columns)} ({time.time()-t0:.1f}s)",
        file=sys.stderr,
    )

    # Length filter (UniProt rows have sequence_length already)
    uni = uni[
        (uni["sequence_length"] >= MIN_LEN)
        & (uni["sequence_length"] <= MAX_LEN)
        & (uni["function_text"].str.len() > 0)
    ].copy()
    print(f"  after len/filter: {len(uni):,}", file=sys.stderr)

    # Standard AA filter (drop entries with non-standard residues)
    if "sequence" in uni.columns:
        uni["seq_clean"] = uni["sequence"].apply(
            lambda s: bool(s) and set(s).issubset(STD_AA)
        )
        uni = uni[uni["seq_clean"]].copy()
        uni.drop(columns=["seq_clean"], inplace=True)
        print(f"  after STD-AA filter: {len(uni):,}", file=sys.stderr)

    # 4. Cross with AFDB availability
    uni = uni[uni["accession"].isin(afdb_acc)].copy()
    uni["path"] = uni["accession"].map(afdb_acc)
    print(f"  with AFDB structure: {len(uni):,}", file=sys.stderr)

    # 5. Merge: prefer Prot2Text text over UniProt text where overlap exists
    p2t_keep = p2t[p2t["accession"].isin(uni["accession"])].copy()
    p2t_keep["path"] = p2t_keep["accession"].map(afdb_acc)
    p2t_keep["sequence_length"] = p2t_keep.get("sequence_length", 0)
    if (p2t_keep["sequence_length"] == 0).all() and "sequence" in p2t_keep.columns:
        p2t_keep["sequence_length"] = p2t_keep["sequence"].str.len()
    print(
        f"[step 4] Prot2Text accessions with AFDB struct: {len(p2t_keep):,}",
        file=sys.stderr,
    )

    # New: UniProt-only (not in Prot2Text)
    new_acc = set(uni["accession"]) - set(p2t["accession"])
    uni_new = uni[uni["accession"].isin(new_acc)].copy()
    print(f"  UniProt-only new accessions: {len(uni_new):,}", file=sys.stderr)
    uni_new["source"] = "uniprot"
    uni_new["source_split"] = uni_new["accession"].map(deterministic_split)

    # Build final df with consistent columns
    cols = ["accession", "path", "sequence_length", "function_text", "source", "source_split"]
    p2t_keep["source"] = "prot2text"
    p2t_final = p2t_keep[cols].copy()
    uni_new_final = uni_new[cols].copy()
    full = pd.concat([p2t_final, uni_new_final], ignore_index=True)
    # atomworks parse_example_id expects 4 bracketed fields:
    # {[dataset]}{accession}{chain_id}{[conditions]}
    full["example_id"] = (
        "{['prot2text_v2']}{" + full["accession"].astype(str) + "}{1}{[]}"
    )
    full = full[
        ["example_id", "accession", "path", "sequence_length", "function_text", "source", "source_split"]
    ]

    # Save full parquet
    full_out = args.out_dir / "prot2text_v2_full.parquet"
    full.to_parquet(full_out, index=False)
    print(f"[OUT] {full_out}  rows={len(full):,}", file=sys.stderr)

    # Split CSVs
    for split_name in ("train", "val", "test"):
        sub = full[full["source_split"] == split_name].copy()
        out_csv = args.out_dir / f"{split_name}_v2_full.csv"
        sub.to_csv(out_csv, index=False)
        n_p2t = (sub["source"] == "prot2text").sum()
        n_uni = (sub["source"] == "uniprot").sum()
        print(
            f"[OUT] {out_csv}  rows={len(sub):,}  (prot2text={n_p2t:,} uniprot={n_uni:,})",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
