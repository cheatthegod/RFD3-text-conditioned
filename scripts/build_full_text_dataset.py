"""Phase 8.1 — Build FULL 244K text-conditioned dataset for RFD3 training.

v1.3 changes (vs v1.2 enzyme-only builder):
- Source function_text from `prot2text_enriched_full.parquet` (244,631 rows),
  not just the enzyme subset.
- Keep ALL proteins (enzymes + non-enzymes) whose function text is non-empty.
- Row-align a fp16 text_pool cache from the Phase-0 BiomedBERT embeddings.

Reads
-----
  - Prot2Text-Data/rfd3_monomer_64_1024/{train,validation,test}.csv
        RFD3-ready length-filtered CSVs (no function_text).
  - Prot2Text-Data/enriched/prot2text_enriched_full.parquet
        244,631 rows with function, ec_number, enzyme_class, is_enzyme, ...
  - Prot2Text-Data/enriched/probe/embeddings_full_<encoder>.npz
        244,631 x 768 BiomedBERT CLS pool + accession array.

Writes
------
  - Prot2Text-Data/rfd3_monomer_64_1024/{train,val,test}_full.csv
        Original columns + function_text, ec_number, enzyme_class, is_enzyme.
  - Prot2Text-Data/rfd3_monomer_64_1024/text_pool_{train,val,test}_full.npy
        [N, 768] fp16, row-aligned to the CSV above.
  - Prot2Text-Data/rfd3_monomer_64_1024/full_summary.json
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
ENRICHED_FULL = DATA / "enriched/prot2text_enriched_full.parquet"
PROBE_NPZ = (
    DATA
    / "enriched/probe"
    / "embeddings_full_microsoft_BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext.npz"
)

SPLITS = {"train": "train", "validation": "val", "test": "test"}


def main():
    t0 = time.time()
    print(f"loading full enriched parquet: {ENRICHED_FULL}", flush=True)
    full = pq.read_table(
        ENRICHED_FULL,
        columns=[
            "accession",
            "function",
            "ec_number",
            "enzyme_class",
            "is_enzyme",
            "source_split",
        ],
    ).to_pandas()
    full["function"] = full["function"].fillna("").astype(str)
    full = full[full["function"].str.len() > 0].reset_index(drop=True)
    print(
        f"  rows with non-empty function: {len(full)}  "
        f"(is_enzyme True: {int(full['is_enzyme'].sum())})",
        flush=True,
    )

    print(f"loading text_pool cache: {PROBE_NPZ}", flush=True)
    z = np.load(PROBE_NPZ, allow_pickle=True)
    emb = z["emb"]  # [244631, 768] fp32
    emb_acc = z["accession"]  # [244631] object / str
    print(f"  cache: {emb.shape} {emb.dtype}", flush=True)
    acc_to_emb_idx = {str(a): i for i, a in enumerate(emb_acc)}

    summary = {
        "encoder": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        "embedding_dim": int(emb.shape[1]),
        "splits": {},
    }

    for src_name, out_name in SPLITS.items():
        src_csv = CSV_DIR / f"{src_name}.csv"
        out_csv = CSV_DIR / f"{out_name}_full.csv"
        out_pool = CSV_DIR / f"text_pool_{out_name}_full.npy"

        print(f"\n[{src_name}] {src_csv}", flush=True)
        df = pd.read_csv(src_csv)
        n_before = len(df)
        # Inner-join on accession to keep only rows with non-empty function.
        df_full = df.merge(
            full[
                [
                    "accession",
                    "function",
                    "ec_number",
                    "enzyme_class",
                    "is_enzyme",
                ]
            ],
            on="accession",
            how="inner",
        )
        df_full = df_full.rename(columns={"function": "function_text"})
        n_after = len(df_full)
        df_full = df_full.reset_index(drop=True)

        # Row-align pool cache.
        pool = np.empty((n_after, emb.shape[1]), dtype=np.float16)
        miss = 0
        for i, acc in enumerate(df_full["accession"].tolist()):
            idx = acc_to_emb_idx.get(acc)
            if idx is None:
                miss += 1
                pool[i] = 0.0
            else:
                pool[i] = emb[idx].astype(np.float16)
        assert miss == 0, f"{miss} accessions missing from pool cache"

        df_full.to_csv(out_csv, index=False)
        np.save(out_pool, pool)
        enzyme_count = int(df_full["is_enzyme"].sum())
        print(
            f"  kept {n_after}/{n_before} (enzyme: {enzyme_count}, "
            f"non-enzyme: {n_after - enzyme_count})",
            flush=True,
        )
        print(f"  -> {out_csv}", flush=True)
        print(
            f"  -> {out_pool}  ({out_pool.stat().st_size / 1e6:.1f} MB, fp16)",
            flush=True,
        )
        summary["splits"][out_name] = {
            "source_csv": str(src_csv),
            "n_rows_source": int(n_before),
            "n_rows_full": int(n_after),
            "n_enzyme": enzyme_count,
            "n_non_enzyme": int(n_after - enzyme_count),
            "csv": str(out_csv),
            "text_pool_npy": str(out_pool),
            "text_pool_shape": list(pool.shape),
            "text_pool_dtype": str(pool.dtype),
        }

    summary_path = CSV_DIR / "full_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nsummary -> {summary_path}", flush=True)
    print(f"total: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
