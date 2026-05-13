"""Phase 0 Go/No-go gate for RFD3 text-conditioning Path A (full 244K coverage).

Encodes Prot2Text function descriptions on the FULL 244,631-row enriched set,
then runs three linear probes to gauge whether the frozen biomedical-text encoder
carries enough signal to be worth wiring into RFD3.

Probes
------
1. EC-level-1  (7 classes)    -- on enzyme subset (~132K, rows with ec_number)
2. EC-level-2  (~200 classes) -- on enzyme subset
3. is_enzyme   (binary)       -- on all 244K
4. length regression (log10)  -- on all 244K  (target: log10(sequence_length))

Decision rule (matches probe; also written back into design doc v1.1):
    GO iff  EC-1 test top-1 >= 0.60  AND  EC-2 test top-5 >= 0.50

Usage:
    /home/ubuntu/miniconda3/envs/bioreason-fast/bin/python \
        scripts/text_encoder_probe.py \
        --encoder microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
        --out  Prot2Text-Data/enriched/probe/ \
        [--reuse_cache]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    top_k_accuracy_score,
)
from transformers import AutoModel, AutoTokenizer

DATA_ROOT = Path(
    "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/Prot2Text-Data"
)
ENRICHED_PARQUET = DATA_ROOT / "enriched/prot2text_enriched_full.parquet"

# Unified Go/No-go thresholds (sync with RFD3_Text_Conditioned_FineTuning_Plan.md v1.1).
THR_EC1_TOP1 = 0.60
THR_EC2_TOP5 = 0.50


def load_full(parquet_path: Path) -> pd.DataFrame:
    cols = [
        "accession",
        "function",
        "sequence_length",
        "is_enzyme",
        "ec_number",
        "source_split",
    ]
    df = pq.read_table(parquet_path, columns=cols).to_pandas()
    df["function"] = df["function"].fillna("").astype(str)
    df = df[df["function"].str.len() > 0].reset_index(drop=True)
    df["ec1"] = df["ec_number"].fillna("").apply(lambda s: s.split(".")[0] if s else "")
    df["ec2"] = df["ec_number"].fillna("").apply(
        lambda s: ".".join(s.split(".")[:2]) if s else ""
    )
    df["log_length"] = np.log10(df["sequence_length"].clip(lower=1).astype(float))
    return df


@torch.no_grad()
def encode_texts(
    texts: list[str],
    encoder_name: str,
    max_length: int,
    batch_size: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device).to(dtype).eval()
    out_pool = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        t = tok(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        o = model(**t)
        # raw [CLS] vector from last_hidden_state (not the tanh-pooled output).
        out_pool[i : i + batch_size] = o.last_hidden_state[:, 0, :].float().cpu().numpy()
        if (i // batch_size) % 100 == 0:
            rate = (i + batch_size) / max(time.time() - t0, 1e-3)
            eta = (len(texts) - i - batch_size) / max(rate, 1)
            print(
                f"  encoded {i + batch_size}/{len(texts)}  rate={rate:.0f}/s  eta={eta:.0f}s",
                flush=True,
            )
    print(f"  total encode time: {time.time() - t0:.1f}s", flush=True)
    # free GPU mem before sklearn
    del model
    torch.cuda.empty_cache()
    return out_pool


def l2norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-6)
    return X / n


def probe_classification(
    emb: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    mask_valid: np.ndarray,
    label_name: str,
    class_weight: str | None = "balanced",
    C: float = 1.0,
):
    tr = (splits == "train") & mask_valid
    va = (splits == "validation") & mask_valid
    te = (splits == "test") & mask_valid
    n_classes = len(np.unique(labels[tr]))
    print(
        f"\n[{label_name}] n_classes={n_classes} "
        f"train={tr.sum()} val={va.sum()} test={te.sum()}",
        flush=True,
    )
    clf = LogisticRegression(
        max_iter=2000,
        C=C,
        class_weight=class_weight,
        n_jobs=-1,
        solver="lbfgs",
    )
    t0 = time.time()
    clf.fit(emb[tr], labels[tr])
    print(f"  fit: {time.time() - t0:.1f}s", flush=True)

    report = {"label": label_name, "n_classes": int(len(clf.classes_))}
    train_class_set = set(clf.classes_.tolist())
    for name, mask in [("val", va), ("test", te)]:
        if mask.sum() == 0:
            continue
        X = emb[mask]
        y = labels[mask]
        # Unseen-class handling: restrict top-k to rows whose gold label was seen in train.
        seen_mask = np.array([lab in train_class_set for lab in y])
        n_total = int(mask.sum())
        n_seen = int(seen_mask.sum())
        y_pred = clf.predict(X)
        top1 = accuracy_score(y, y_pred)  # unseen labels naturally score 0, keep denominator.
        if len(clf.classes_) >= 5 and n_seen > 0:
            y_proba = clf.predict_proba(X[seen_mask])
            top5_seen = top_k_accuracy_score(
                y[seen_mask], y_proba, k=5, labels=clf.classes_
            )
            # top-k on full set: unseen rows contribute 0 by construction.
            top5 = top5_seen * (n_seen / n_total)
        else:
            top5 = top1
        mf1 = f1_score(y, y_pred, average="macro", zero_division=0)
        report[name] = {
            "top1": float(top1),
            "top5": float(top5),
            "macro_f1": float(mf1),
            "n_total": n_total,
            "n_unseen_label": n_total - n_seen,
        }
        print(
            f"  {name}: top1={top1:.3f}  top5={top5:.3f}  macro_f1={mf1:.3f}  "
            f"(unseen_labels={n_total - n_seen}/{n_total})",
            flush=True,
        )
    return report


def probe_regression(
    emb: np.ndarray,
    targets: np.ndarray,
    splits: np.ndarray,
    label_name: str,
    alpha: float = 1.0,
):
    tr = splits == "train"
    va = splits == "validation"
    te = splits == "test"
    print(
        f"\n[{label_name}] train={tr.sum()} val={va.sum()} test={te.sum()}",
        flush=True,
    )
    model = Ridge(alpha=alpha)
    t0 = time.time()
    model.fit(emb[tr], targets[tr])
    print(f"  fit: {time.time() - t0:.1f}s", flush=True)

    report = {"label": label_name}
    for name, mask in [("val", va), ("test", te)]:
        if mask.sum() == 0:
            continue
        y_pred = model.predict(emb[mask])
        y = targets[mask]
        r2 = r2_score(y, y_pred)
        mae = float(np.mean(np.abs(y_pred - y)))
        report[name] = {"r2": float(r2), "mae": mae}
        print(f"  {name}: r2={r2:.3f}  mae={mae:.3f}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--encoder",
        default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    )
    ap.add_argument("--out", default=str(DATA_ROOT / "enriched/probe"))
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--reuse_cache", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.encoder.replace("/", "_")
    cache_npz = out_dir / f"embeddings_full_{slug}.npz"

    print(f"loading {ENRICHED_PARQUET} ...", flush=True)
    df = load_full(ENRICHED_PARQUET)
    print(f"rows: {len(df)}  (with non-empty function)", flush=True)
    print(
        "  is_enzyme counts:",
        df["is_enzyme"].astype(int).value_counts().to_dict(),
        flush=True,
    )
    print(
        "  splits:",
        df["source_split"].value_counts().to_dict(),
        flush=True,
    )
    print(
        "  rows with EC number:",
        int((df["ec1"] != "").sum()),
        flush=True,
    )

    texts = df["function"].tolist()
    if args.reuse_cache and cache_npz.exists():
        print(f"reusing cached embeddings: {cache_npz}", flush=True)
        z = np.load(cache_npz)
        emb = z["emb"]
        assert emb.shape[0] == len(df), (emb.shape, len(df))
    else:
        print(f"encoding {len(texts)} texts with {args.encoder} ...", flush=True)
        emb = encode_texts(
            texts,
            args.encoder,
            max_length=args.max_length,
            batch_size=args.batch_size,
        )
        np.savez_compressed(cache_npz, emb=emb, accession=df["accession"].values)
        print(f"cached: {cache_npz}  shape={emb.shape}", flush=True)

    emb_norm = l2norm(emb)
    splits = df["source_split"].values

    report = {
        "encoder": args.encoder,
        "n_samples": int(len(df)),
        "embedding_dim": int(emb.shape[1]),
    }

    # Probe 1: EC-1 on enzyme subset only
    mask_ec = (df["ec1"].values != "")
    report["ec1"] = probe_classification(
        emb_norm, df["ec1"].values, splits, mask_ec, "EC-level-1"
    )
    # Probe 2: EC-2 on same subset
    report["ec2"] = probe_classification(
        emb_norm, df["ec2"].values, splits, mask_ec, "EC-level-2"
    )
    # Probe 3: is_enzyme binary on all 244K
    mask_all = np.ones(len(df), dtype=bool)
    report["is_enzyme"] = probe_classification(
        emb_norm,
        df["is_enzyme"].astype(int).values,
        splits,
        mask_all,
        "is_enzyme (binary, 244K)",
    )
    # Probe 4: length regression on all 244K
    report["length"] = probe_regression(
        emb_norm,
        df["log_length"].values.astype(np.float32),
        splits,
        "log10(sequence_length) (244K)",
    )

    # Verdict
    ec1_test_top1 = report["ec1"].get("test", {}).get("top1", 0.0)
    ec2_test_top5 = report["ec2"].get("test", {}).get("top5", 0.0)
    go = (ec1_test_top1 >= THR_EC1_TOP1) and (ec2_test_top5 >= THR_EC2_TOP5)
    report["verdict"] = {
        "ec1_test_top1": ec1_test_top1,
        "ec2_test_top5": ec2_test_top5,
        "thresholds": {"ec1_top1": THR_EC1_TOP1, "ec2_top5": THR_EC2_TOP5},
        "go": bool(go),
    }

    out_json = out_dir / f"probe_report_{slug}.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {out_json}", flush=True)
    print(
        f"\n=== VERDICT: {'GO' if go else 'NO-GO'} ===\n"
        f"  EC-1 top1={ec1_test_top1:.3f}  (thr {THR_EC1_TOP1})\n"
        f"  EC-2 top5={ec2_test_top5:.3f}  (thr {THR_EC2_TOP5})",
        flush=True,
    )


if __name__ == "__main__":
    main()
