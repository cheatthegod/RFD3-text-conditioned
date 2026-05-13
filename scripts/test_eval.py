"""Standalone test-set evaluation (single-step diffusion loss) for trained ckpt.

Reuses the Hydra-composed val dataset config from the experiment, so transforms
+ conditioning + paths all match training. Only difference vs in-training val:
no dependency on FabricTrainer's prevalidate machinery.

Usage:
    /home/ubuntu/miniconda3/envs/foundry312/bin/torchrun --nproc_per_node=4 \
        scripts/test_eval.py --ckpt /path/to/epoch-0573.ckpt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

SRC = Path(
    "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/foundry/models/rfd3/src"
)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=999)
    ap.add_argument("--val_loader_name", default="prot2text_test",
                    help="Which val_loader to evaluate (prot2text_val, prot2text_val_enzyme, prot2text_test)")
    ap.add_argument("--config_dir", default=str(
        Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/foundry/models/rfd3/configs").resolve()
    ))
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = rank == 0
    if is_main:
        print(f"[rank0] world_size={world_size}", flush=True)

    # Compose the same config training used (full experiment context).
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=args.config_dir):
        cfg = compose(config_name="train", overrides=["experiment=prot2text_text_cond_A"])
    if is_main:
        print(f"[rank0] config composed; val datasets: {list(cfg.datasets.val.keys())}", flush=True)

    # Build model from net config (matches training instantiation)
    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False)
    if is_main:
        print(f"[rank0] model instantiated: {type(model).__name__}", flush=True)

    # Apply LoRA (same call as RFD3.__init__ but we already instantiated -- the
    # lora block is wired through hydra and will auto-apply).
    # Here we just check trainable params count.
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    if is_main:
        print(f"[rank0] params: trainable={n_tr:,} total={n_tot:,}", flush=True)

    # Load checkpoint -- foundry FabricTrainer saves with EMA wrap.
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if isinstance(sd, dict) and any(k.startswith("shadow.") for k in sd.keys()):
        # Use shadow (EMA) weights -- preferred for evaluation
        eval_sd = {k[len("shadow."):]: v for k, v in sd.items() if k.startswith("shadow.")}
        if is_main:
            print(f"[rank0] using EMA shadow weights ({len(eval_sd)} tensors)", flush=True)
    elif isinstance(sd, dict) and any(k.startswith("model.") for k in sd.keys()):
        eval_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        if is_main:
            print(f"[rank0] using live model weights ({len(eval_sd)} tensors)", flush=True)
    else:
        eval_sd = sd

    missing, unexpected = model.load_state_dict(eval_sd, strict=False)
    if is_main:
        print(f"[rank0] load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)
        if len(missing) > 0:
            print(f"[rank0] sample missing: {missing[:5]}", flush=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    # Build dataset from Hydra-composed val cfg (auto-handles transforms)
    val_cfg = cfg.datasets.val[args.val_loader_name]
    if val_cfg is None:
        raise ValueError(f"val loader {args.val_loader_name!r} is null in config")
    if is_main:
        print(f"[rank0] instantiating val loader: {args.val_loader_name}", flush=True)
    dataset = hydra.utils.instantiate(val_cfg.dataset)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=False, drop_last=False)
    loader = DataLoader(
        dataset, sampler=sampler, batch_size=1, num_workers=2, prefetch_factor=3,
        collate_fn=lambda x: x,
    )
    if is_main:
        print(f"[rank0] dataset size {len(dataset)}, per-rank batches {len(loader)}", flush=True)

    # Loss
    from foundry.metrics.losses import Loss
    loss_fn = Loss(**cfg.trainer.loss)

    # Evaluate
    rows = []
    t0 = time.time()
    n_done = 0
    n_failed = 0
    n_skipped = 0
    loader_iter = iter(loader)
    batch_idx = -1
    while True:
        batch_idx += 1
        if batch_idx >= args.limit:
            break
        try:
            batch = next(loader_iter)
        except StopIteration:
            break
        except Exception as e:
            n_skipped += 1
            if n_skipped <= 5:
                print(f"[rank{rank}] data load failed batch {batch_idx}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        try:
            example = batch[0]
            f = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in example["feats"].items()}
            X_noisy = (example["coord_atom_lvl_to_be_noised"] + example["noise"]).to(device)
            t = example["t"].to(device)
            input_dict = {"X_noisy_L": X_noisy, "t": t, "f": f}
            if "function_text" in example:
                input_dict["function_text"] = example["function_text"]

            with torch.no_grad():
                if hasattr(model, "_maybe_encode_text"):
                    model._maybe_encode_text(input_dict)
                init_outs = model.token_initializer(input_dict["f"])
                out = model.diffusion_module(
                    X_noisy_L=input_dict["X_noisy_L"],
                    t=input_dict["t"],
                    f=input_dict["f"],
                    n_recycle=1,
                    **init_outs,
                )

            # Mirror AADesignTrainer._assemble_loss_extra_info exactly.
            from einops import repeat
            d_batch = example["coord_atom_lvl_to_be_noised"].shape[0]
            gt = example["ground_truth"]
            X_gt_L = repeat(
                gt["coord_atom_lvl"], "l c -> d l c", d=d_batch
            ).to(device)
            extra = {
                "X_gt_L": X_gt_L,
                "X_gt_L_in_input_frame": example["coord_atom_lvl_to_be_noised"].to(device),
                "crd_mask_L": gt["mask_atom_lvl"].to(device),
                "is_original_unindexed_token": gt["is_original_unindexed_token"].to(device),
                "seq_token_lvl": gt["sequence_gt_I"].to(device),
                "sequence_valid_mask": gt["sequence_valid_mask"].to(device),
            }
            total_loss, loss_dict = loss_fn(
                network_input=input_dict, network_output=out, loss_input=extra,
            )
            row = {"example_id": str(example["example_id"]),
                   "total_loss": float(total_loss.item())}
            for k, v in loss_dict.items():
                if torch.is_tensor(v) and v.numel() == 1:
                    row[k] = float(v.item())
            rows.append(row)
            n_done += 1
            if is_main and n_done % 25 == 0:
                rate = n_done / max(time.time() - t0, 1e-3)
                eta = (len(loader) - n_done) / max(rate, 1e-3)
                print(f"[rank0] {n_done}/{len(loader)}  rate={rate:.1f}/s  eta={eta:.0f}s", flush=True)
        except Exception as e:
            n_failed += 1
            print(f"[rank{rank}] batch {batch_idx} ({example.get('example_id', '?') if 'example' in dir() else '?'}) failed: {type(e).__name__}: {e}", flush=True)
            continue

    df_local = pd.DataFrame(rows)
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, df_local.to_dict("records"))
        if is_main:
            merged = []
            for r in gathered:
                merged.extend(r)
            df_all = pd.DataFrame(merged)
        else:
            df_all = None
    else:
        df_all = df_local

    if is_main:
        df_all.to_csv(args.out, index=False)
        n = len(df_all)
        print(f"\n=== EVAL SUMMARY: {args.val_loader_name} ===")
        print(f"n examples: {n}  (failed: {n_failed}, skipped data errors: {n_skipped})")
        if n > 0:
            print(f"total_loss mean   : {df_all['total_loss'].mean():.4f}")
            print(f"total_loss std    : {df_all['total_loss'].std():.4f}")
            print(f"total_loss median : {df_all['total_loss'].median():.4f}")
            print(f"total_loss min    : {df_all['total_loss'].min():.4f}")
            print(f"total_loss max    : {df_all['total_loss'].max():.4f}")
        print(f"\nresults written -> {args.out}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
