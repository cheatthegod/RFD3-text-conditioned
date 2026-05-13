#!/usr/bin/env python
"""Pre-cache SapBERT (768-d) text features for V5 training.

SapBERT (cambridgeltl/SapBERT-from-PubMedBERT-fulltext) was selected after the
encoder-bottleneck diagnostic (experiments/path_a_v5/encoder_diag) showed
PubMedBERT-large pairs at ~0.96 CLS cos sim across 20 test ACCs while SapBERT
gives ~0.44 (4.3x wider spread).

For each input text we save **both**:
  - cls_pool_768:        (768,)        fp16
  - last_hidden_state:   (L_text, 768) fp16  (L_text = real token count, no padding)
  - attention_mask:      (L_text,)     int8
  - text:                str

One ``.npz`` file per ACC, keyed under ``<out_dir>/<acc>.npz``.
A manifest.json maps ``acc -> {file, n_tokens, text_md5}``.

This handles three input types V5 will use:
  - CSV with columns ``accession_or_id``/``accession`` + ``function_text`` (dedup training, OOD test)
  - JSON file with key ``texts: {acc: {"text": ...}}`` (v3 20-ACC test, ``metrics/test_set_texts.json``)

Run on lthpc (GPU is busy with V4-eval but SapBERT-base needs only ~1 GB VRAM):
  conda activate foundry312
  CUDA_VISIBLE_DEVICES=0 python cache_text_features_v5_sapbert.py \\
      --csv /data/workspace/caiqingran/protein_design_v2/dedup_v5/dedup_training_split.csv \\
      --out_dir /data/workspace/caiqingran/protein_design_v2/text_features_sapbert/train_dedup_75k \\
      --batch_size 64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# --------------------------------------------------------------------------- #
# Input loaders                                                                #
# --------------------------------------------------------------------------- #

def _load_csv(path: Path, id_col: str | None, text_col: str) -> list[tuple[str, str]]:
    df = pd.read_csv(path)
    if text_col not in df.columns:
        raise ValueError(f"CSV missing {text_col!r}; cols={list(df.columns)}")
    if id_col is None:
        for c in ("accession_or_id", "accession", "example_id"):
            if c in df.columns:
                id_col = c
                break
    if id_col is None or id_col not in df.columns:
        raise ValueError(f"CSV missing id column; cols={list(df.columns)}")
    ids = df[id_col].astype(str).tolist()
    texts = df[text_col].astype(str).fillna("").tolist()
    return list(zip(ids, texts))


def _load_json(path: Path) -> list[tuple[str, str]]:
    """V3 test JSON layout: {'texts': {acc: {'text': str, ...}}}."""
    with open(path) as f:
        d = json.load(f)
    if "texts" not in d:
        raise ValueError(f"JSON missing 'texts' top-level key: {path}")
    out = []
    for acc, v in d["texts"].items():
        if isinstance(v, dict) and "text" in v:
            txt = v["text"]
        elif isinstance(v, str):
            txt = v
        else:
            raise ValueError(f"Unexpected text entry for {acc}: {type(v).__name__}")
        out.append((str(acc), str(txt)))
    return out


def load_inputs(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.csv:
        return _load_csv(Path(args.csv), args.id_column, args.text_column)
    elif args.json:
        return _load_json(Path(args.json))
    else:
        raise ValueError("Must provide either --csv or --json.")


# --------------------------------------------------------------------------- #
# Dedup & ID resolution                                                        #
# --------------------------------------------------------------------------- #

def dedup_by_id(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep first occurrence of each ID; warn on collisions with different text."""
    seen: dict[str, str] = {}
    dropped = 0
    conflict = 0
    for k, t in pairs:
        if k in seen:
            if seen[k] != t:
                conflict += 1
            dropped += 1
            continue
        seen[k] = t
    if dropped:
        print(f"[dedup] kept {len(seen)} unique IDs, dropped {dropped} duplicates "
              f"({conflict} with conflicting text)", file=sys.stderr)
    return list(seen.items())


# --------------------------------------------------------------------------- #
# Encode                                                                       #
# --------------------------------------------------------------------------- #

@torch.inference_mode()
def encode_and_save(
    pairs: list[tuple[str, str]],
    out_dir: Path,
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str,
    dtype: torch.dtype,
    overwrite: bool = False,
):
    # Strip user-site to avoid stale flash_attn_2_cuda from a stale pip --user install.
    sys.path = [p for p in sys.path if ".local" not in p]

    from transformers import AutoModel, AutoTokenizer

    print(f"[model] loading {model_name}", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, attn_implementation="eager")
    model.eval()
    model = model.to(device=device, dtype=dtype)

    hidden = int(model.config.hidden_size)
    print(f"[model] hidden_size={hidden}  device={device}  dtype={dtype}", file=sys.stderr)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: dict[str, dict] = {}

    n = len(pairs)
    n_skipped = 0
    n_written = 0
    n_tokens_total = 0
    cls_running_sum = np.zeros(hidden, dtype=np.float64)
    cls_running_sq = np.zeros(hidden, dtype=np.float64)

    t0 = time.time()
    for i in range(0, n, batch_size):
        batch = pairs[i : i + batch_size]
        batch_ids = [b[0] for b in batch]
        batch_texts = [b[1] if b[1] else "[unk]" for b in batch]

        if not overwrite:
            need = [(j, bid, txt) for j, (bid, txt) in enumerate(zip(batch_ids, batch_texts))
                    if not (out_dir / f"{bid}.npz").exists()]
            if not need:
                # All already present; just refresh manifest entries from disk header
                for bid, txt in zip(batch_ids, batch_texts):
                    fp = out_dir / f"{bid}.npz"
                    with np.load(fp) as data:
                        n_tok = int(data["last_hidden_state"].shape[0])
                    manifest_entries[bid] = {
                        "file": str(fp.relative_to(out_dir.parent)),
                        "n_tokens": n_tok,
                        "text_md5": hashlib.md5(txt.encode("utf-8")).hexdigest(),
                    }
                    n_skipped += 1
                continue

        enc = tok(
            batch_texts,
            padding=True,  # pad to longest in batch
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, return_dict=True)
        lhs = out.last_hidden_state  # [B, T_pad, H]
        attn = enc["attention_mask"]  # [B, T_pad]

        for b_idx, (bid, txt) in enumerate(zip(batch_ids, batch_texts)):
            fp = out_dir / f"{bid}.npz"
            if fp.exists() and not overwrite:
                with np.load(fp) as data:
                    n_tok = int(data["last_hidden_state"].shape[0])
                manifest_entries[bid] = {
                    "file": str(fp.relative_to(out_dir.parent)),
                    "n_tokens": n_tok,
                    "text_md5": hashlib.md5(txt.encode("utf-8")).hexdigest(),
                }
                n_skipped += 1
                continue

            mask = attn[b_idx].bool()
            n_tok = int(mask.sum().item())
            valid_lhs = lhs[b_idx, :n_tok].float().cpu().numpy().astype(np.float16)
            cls_pool = lhs[b_idx, 0].float().cpu().numpy().astype(np.float16)
            mask_arr = np.ones(n_tok, dtype=np.int8)
            np.savez_compressed(
                fp,
                cls_pool_768=cls_pool,
                last_hidden_state=valid_lhs,
                attention_mask=mask_arr,
                text=np.asarray(txt, dtype="object"),
            )

            manifest_entries[bid] = {
                "file": str(fp.relative_to(out_dir.parent)),
                "n_tokens": n_tok,
                "text_md5": hashlib.md5(txt.encode("utf-8")).hexdigest(),
            }
            n_written += 1
            n_tokens_total += n_tok
            cf = cls_pool.astype(np.float64)
            cls_running_sum += cf
            cls_running_sq += cf * cf

        if (i // batch_size) % 50 == 0 and i > 0:
            done = i + len(batch)
            rate = done / max(time.time() - t0, 1e-6)
            eta = (n - done) / max(rate, 1e-6)
            print(
                f"[encode] {done}/{n}  rate={rate:.1f}/s  eta={eta:.0f}s  "
                f"written={n_written} skipped={n_skipped}",
                file=sys.stderr,
            )

    dt = time.time() - t0
    print(f"[done] {n} inputs in {dt:.1f}s   written={n_written} skipped={n_skipped}", file=sys.stderr)

    # Stats over freshly-written CLS pools (only)
    if n_written > 0:
        mean = cls_running_sum / n_written
        var = cls_running_sq / n_written - mean * mean
        std = np.sqrt(np.maximum(var, 0.0))
        cls_mean = float(mean.mean())
        cls_std = float(std.mean())
    else:
        cls_mean = float("nan")
        cls_std = float("nan")

    return {
        "n_inputs": n,
        "n_written": n_written,
        "n_skipped": n_skipped,
        "wall_seconds": round(dt, 2),
        "hidden_size": hidden,
        "model_name": model_name,
        "max_length": max_length,
        "n_tokens_total_written": n_tokens_total,
        "cls_pool_mean_over_dims": cls_mean,
        "cls_pool_std_over_dims": cls_std,
        "entries": manifest_entries,
    }


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", type=Path, help="CSV with id + function_text columns.")
    src.add_argument("--json", type=Path, help="JSON with 'texts' top-level dict (e.g. v3 test_set_texts.json).")
    p.add_argument("--out_dir", required=True, type=Path,
                   help="Output directory; one .npz per ACC + manifest.json.")
    p.add_argument("--model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--text_column", default="function_text")
    p.add_argument("--id_column", default=None,
                   help="CSV column for ACC. Auto-detects accession_or_id|accession|example_id.")
    p.add_argument("--dtype", default="fp16", choices=("fp16", "fp32"))
    p.add_argument("--overwrite", action="store_true",
                   help="Re-encode and overwrite existing .npz files.")
    p.add_argument("--seed", type=int, default=0,
                   help="Torch/numpy seed (only affects any non-deterministic ops; SapBERT inference is deterministic).")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    pairs = load_inputs(args)
    print(f"[load] {len(pairs)} (id, text) pairs from {args.csv or args.json}", file=sys.stderr)
    pairs = dedup_by_id(pairs)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if (device == "cuda" and args.dtype == "fp16") else torch.float32

    out_dir = Path(args.out_dir)
    summary = encode_and_save(
        pairs=pairs,
        out_dir=out_dir,
        model_name=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=device,
        dtype=torch_dtype,
        overwrite=args.overwrite,
    )

    manifest = {
        "model_name": args.model,
        "model_hidden_size": summary["hidden_size"],
        "max_length": args.max_length,
        "dtype": args.dtype,
        "source": str(args.csv or args.json),
        "n_inputs": summary["n_inputs"],
        "n_written": summary["n_written"],
        "n_skipped": summary["n_skipped"],
        "wall_seconds": summary["wall_seconds"],
        "n_tokens_total_written": summary["n_tokens_total_written"],
        "cls_pool_mean_over_dims": summary["cls_pool_mean_over_dims"],
        "cls_pool_std_over_dims": summary["cls_pool_std_over_dims"],
        "entries": summary["entries"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[OUT] manifest -> {out_dir/'manifest.json'}  ({len(manifest['entries'])} entries)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
