"""Phase 1 — Build enzyme text-conditioned dataset for RFD3 training.

Reads:
  - Prot2Text-Data/rfd3_monomer_64_1024/{train,validation,test}.csv
        (RFD3-ready: length-filtered 64-1024, canonical 20-AA)
  - Prot2Text-Data/enriched/prot2text_enriched_enzyme.parquet
        (136,360 enzyme rows with function, ec_number, enzyme_class)
  - Prot2Text-Data/enriched/probe/embeddings_full_<ENCODER_SLUG>.npz
        (244,631 x 768 fp32 BiomedBERT CLS pool + accession array)

Writes:
  - Prot2Text-Data/rfd3_monomer_64_1024/{train,val,test}_enzyme.csv
        RFD3 CSV columns + function_text / ec_number / enzyme_class
  - Prot2Text-Data/rfd3_monomer_64_1024/text_pool_{train,val,test}_enzyme.npy
        [N, 768] fp16, row-aligned to the CSV above (index == csv row)
  - Prot2Text-Data/rfd3_monomer_64_1024/enzyme_summary.json

Usage:
    /home/ubuntu/miniconda3/envs/bioreason-fast/bin/python \
        scripts/build_enzyme_text_dataset.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path(
    "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Text-Data"
)
CSV_DIR = DATA / "rfd3_monomer_64_1024"
ENRICHED_ENZYME = DATA / "enriched/prot2text_enriched_enzyme.parquet"
PROBE_NPZ = (
    DATA
    / "enriched/probe"
    / "embeddings_full_microsoft_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npz"
)

# RFD3 CSVs have mixed split names: "validation" file contains split name
# but we name the output "val" per the training YAML convention.
SPLITS = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def main():
    t0 = time.time()
    print(f"loading enzyme parquet: {ENRICHED_ENZYME}", flush=True)
    enz = pq.read_table(
        ENRICHED_ENZYME,
        columns=["accession", "function", "ec_number", "enzyme_class", "source_split"],
    ).to_pandas()
    enz["function"] = enz["function"].fillna("").astype(str)
    enz = enz[enz["function"].str.len() > 0].reset_index(drop=True)
    print(
        f"  enzyme rows with non-empty function: {len(enz)} "
        f"(enzyme_class: {enz['enzyme_class'].value_counts().to_dict()})",
        flush=True,
    )

    print(f"loading BiomedBERT pool cache: {PROBE_NPZ}", flush=True)
    z = np.load(PROBE_NPZ, allow_pickle=True)  # accession array is object dtype
    emb_full = z["emb"]  # [244631, 768] fp32
    emb_acc = z["accession"]  # [244631] str (pd.Series.values)
    print(f"  cache shape: {emb_full.shape}  dtype: {emb_full.dtype}", flush=True)
    acc_to_idx = {str(a): i for i, a in enumerate(emb_acc)}
    assert len(acc_to_idx) == len(emb_acc), "duplicate accessions in cache"

    summary = {
        "splits": {},
        "encoder": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "embedding_dim": int(emb_full.shape[1]),
    }

    for src_name, out_name in SPLITS.items():
        src_csv = CSV_DIR / f"{src_name}.csv"
        out_csv = CSV_DIR / f"{out_name}_enzyme.csv"
        out_pool = CSV_DIR / f"text_pool_{out_name}_enzyme.npy"

        print(f"\n[{src_name}] {src_csv}", flush=True)
        df = pd.read_csv(src_csv)
        n_before = len(df)
        # Inner-join on accession to keep only enzyme rows with function text.
        df_enz = df.merge(
            enz[["accession", "function", "ec_number", "enzyme_class"]],
            on="accession",
            how="inner",
        )
        df_enz = df_enz.rename(columns={"function": "function_text"})
        n_after = len(df_enz)
        # Reset index so the text_pool npy lines up with CSV row order.
        df_enz = df_enz.reset_index(drop=True)

        # Slice pool cache into row-aligned array.
        pool = np.empty((n_after, emb_full.shape[1]), dtype=np.float16)
        miss = 0
        for i, acc in enumerate(df_enz["accession"].tolist()):
            idx = acc_to_idx.get(acc)
            if idx is None:
                miss += 1
                pool[i] = 0.0
            else:
                pool[i] = emb_full[idx].astype(np.float16)
        assert miss == 0, f"{miss} accessions missing from pool cache"

        df_enz.to_csv(out_csv, index=False)
        np.save(out_pool, pool)
        size_mb = out_pool.stat().st_size / 1e6
        print(
            f"  kept {n_after}/{n_before} enzyme rows (filter ratio {n_after/n_before:.2%})",
            flush=True,
        )
        print(f"  -> {out_csv}", flush=True)
        print(f"  -> {out_pool}  ({size_mb:.1f} MB, fp16)", flush=True)

        summary["splits"][out_name] = {
            "source_csv": str(src_csv),
            "n_rows_source": int(n_before),
            "n_rows_enzyme": int(n_after),
            "kept_ratio": float(n_after / n_before),
            "enzyme_class_counts": df_enz["enzyme_class"]
            .value_counts()
            .to_dict(),
            "csv": str(out_csv),
            "text_pool_npy": str(out_pool),
            "text_pool_shape": list(pool.shape),
            "text_pool_dtype": str(pool.dtype),
            "sequence_length_stats": {
                "mean": float(df_enz["sequence_length"].mean()),
                "median": float(df_enz["sequence_length"].median()),
                "min": int(df_enz["sequence_length"].min()),
                "max": int(df_enz["sequence_length"].max()),
            },
            "function_text_len_chars_stats": {
                "mean": float(df_enz["function_text"].str.len().mean()),
                "p95": int(df_enz["function_text"].str.len().quantile(0.95)),
                "max": int(df_enz["function_text"].str.len().max()),
            },
        }

    summary_path = CSV_DIR / "enzyme_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nsummary -> {summary_path}", flush=True)
    print(f"total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
