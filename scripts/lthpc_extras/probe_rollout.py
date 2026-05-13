"""V4 text-conditioning CFG probe.

Loads V4 ckpt with combined_v4 experiment config, then runs the full denoising
rollout on a tiny 5-protein subset (A0M2K0/A1BEI1/A3PGM1/A6VM61/B0G143) at a
single user-specified cfg_scale, with use_classifier_free_guidance forced True.

Saves per-replicate predicted CA coords (PDB) and per-protein metrics.

Differences from test_rollout_v3_fixed.py:
- Hard-codes the 5-protein subset val loader (val_probe_subset.csv + matching
  text_pool_val_probe_subset.npy) so each rollout sees the same 5 examples in
  the same order.
- Forces inference_sampler.use_classifier_free_guidance = True so cfg_scale
  actually has effect (the default config has it False).
- Forces the same noise seed for every rollout so different CFG values share
  the same noise trajectory -> meaningful pairwise distance.
- Optional --override_text "string" overrides function_text for ALL examples
  (used for the wrong-text control). Also deletes the cached text_pool so the
  model re-encodes with the overridden text.
- Saves ALL D replicates as separate PDBs (replicate_<d>.pdb) so we can
  compare exact noise -> coord trajectories across CFG scales.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from torch.utils.data import DataLoader, DistributedSampler

SRC = Path("/data/workspace/caiqingran/protein_design/foundry/models/rfd3/src")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cfg_scale", type=float, required=True)
    ap.add_argument("--noise_seed", type=int, default=12345)
    ap.add_argument("--diffusion_batch_size", type=int, default=2)
    ap.add_argument("--override_text", default=None,
                    help="If set, replace every example's function_text with this. "
                         "Also deletes cached text_pool so model re-encodes.")
    ap.add_argument("--config_dir",
                    default="/data/workspace/caiqingran/protein_design/foundry/models/rfd3/configs")
    ap.add_argument("--experiment", default="combined_v4")
    ap.add_argument("--subset_csv",
                    default="/data/workspace/caiqingran/protein_design_v2/data_combined/val_probe_subset.csv")
    ap.add_argument("--subset_text_pool",
                    default="/data/workspace/caiqingran/protein_design_v2/data_combined/text_pool_val_probe_subset.npy")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = rank == 0

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pdb").mkdir(exist_ok=True)
    if world_size > 1:
        dist.barrier()

    GlobalHydra.instance().clear()
    # Override the val loader to point at the 5-protein subset.
    overrides = [
        f"experiment={args.experiment}",
        f"datasets.val.combined_v2_val.dataset.csv_path={args.subset_csv}",
        f"datasets.val.combined_v2_val.dataset.text_pool_npy={args.subset_text_pool}",
        f"datasets.val.combined_v2_val.dataset.base_dataset.dataset.data={args.subset_csv}",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=args.config_dir):
        cfg = compose(config_name="train", overrides=overrides)
    if is_main:
        print(f"[rank0] config composed (experiment={args.experiment}, cfg_scale={args.cfg_scale})",
              flush=True)

    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if isinstance(sd, dict) and any(k.startswith("shadow.") for k in sd.keys()):
        eval_sd = {k[len("shadow."):]: v for k, v in sd.items() if k.startswith("shadow.")}
    elif isinstance(sd, dict) and any(k.startswith("model.") for k in sd.keys()):
        eval_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    else:
        eval_sd = sd
    missing, unexpected = model.load_state_dict(eval_sd, strict=False)
    if is_main:
        print(f"[rank0] ckpt loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    # Force CFG ON and set the scale.
    model.inference_sampler.use_classifier_free_guidance = True
    model.inference_sampler.cfg_scale = float(args.cfg_scale)
    if is_main:
        print(f"[rank0] use_classifier_free_guidance=True  cfg_scale={args.cfg_scale}", flush=True)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    val_cfg = cfg.datasets.val["combined_v2_val"]
    dataset = hydra.utils.instantiate(val_cfg.dataset)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=False, drop_last=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=0,
                        collate_fn=lambda x: x)
    if is_main:
        print(f"[rank0] dataset size {len(dataset)}, per-rank batches {len(loader)}", flush=True)

    rows = []
    t0 = time.time()
    n_done = n_skipped = n_failed = 0
    # Seed every RNG before iterating so dataset transform (which may use
    # Python random / numpy / torch) is deterministic across cfg_scale runs.
    import random as _random
    _random.seed(args.noise_seed)
    np.random.seed(args.noise_seed)
    torch.manual_seed(args.noise_seed)
    torch.cuda.manual_seed_all(args.noise_seed)
    for batch_idx, batch in enumerate(loader):
        try:
            example = batch[0]
            example_id = str(example["example_id"])
            acc = example_id.split("}{")[1] if "}{" in example_id else example_id
            f = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in example["feats"].items()}

            # Override text: replace function_text and clear cached text_pool/text_hidden.
            input_dict = {"f": f}
            if args.override_text is not None:
                input_dict["function_text"] = args.override_text
                for k in ("text_pool", "text_hidden", "text_mask",
                          "text_hidden_proj"):
                    if k in f:
                        del f[k]
            elif "function_text" in example:
                input_dict["function_text"] = example["function_text"]

            # Force-deterministic noise across CFG scales: regenerate init_noise
            # from a fixed seed (depends only on example_id, not on rank/CFG).
            init_noise_template = example["coord_atom_lvl_to_be_noised"].to(device)
            d_target = args.diffusion_batch_size
            shape = init_noise_template.shape  # [D, L, 3]
            seed_str = f"{args.noise_seed}_{acc}"
            seed_int = abs(hash(seed_str)) % (2**32)
            g = torch.Generator(device="cpu").manual_seed(seed_int)
            init_noise_cpu = torch.randn(d_target, shape[1], shape[2], generator=g)
            # Scale to match the original init_noise magnitude (so we don't end
            # up with unscaled gaussians being fed in).
            init_noise = init_noise_cpu.to(device) * init_noise_template.std()

            # Force fixed-init (de novo, no motif) so cfg is the only conditioner.
            if "is_motif_atom_with_fixed_coord" in f:
                f["is_motif_atom_with_fixed_coord"] = torch.zeros_like(
                    f["is_motif_atom_with_fixed_coord"]).bool()

            with torch.no_grad():
                if hasattr(model, "_maybe_encode_text"):
                    model._maybe_encode_text(input_dict)
                if hasattr(model, "_maybe_project_text_hidden"):
                    model._maybe_project_text_hidden(input_dict)
                # Seed CUDA RNG so the sampler's torch.normal noise calls are
                # identical across different cfg_scale runs. Without this, the
                # sampler injects independent noise each call and we cannot
                # tell CFG-induced trajectory drift from noise-induced drift.
                torch.manual_seed(seed_int)
                torch.cuda.manual_seed_all(seed_int)
                output = model.forward(input=input_dict,
                                       coord_atom_lvl_to_be_noised=init_noise)

            X_pred = output.get("X_L", output)
            X_pred_np = X_pred.detach().float().cpu().numpy() if torch.is_tensor(X_pred) else None

            gt_coord = example["ground_truth"]["coord_atom_lvl"].cpu().numpy()
            mask = example["ground_truth"]["mask_atom_lvl"].cpu().numpy().astype(bool)
            if mask.ndim > 1:
                mask = mask[..., 0] if mask.shape[-1] == 1 else mask.any(-1)

            per_rep_rmsd = []
            per_rep_lddt = []
            for d in range(X_pred_np.shape[0]):
                pred_m = X_pred_np[d][mask] if mask.any() else X_pred_np[d]
                gt_m = gt_coord[mask] if mask.any() else gt_coord
                if pred_m.shape[0] == 0:
                    per_rep_rmsd.append(float("nan"))
                    per_rep_lddt.append(float("nan"))
                    continue
                pred_c = pred_m - pred_m.mean(0)
                gt_c = gt_m - gt_m.mean(0)
                H = pred_c.T @ gt_c
                U, S, Vt = np.linalg.svd(H)
                d_sign = np.sign(np.linalg.det(Vt.T @ U.T))
                R_align = Vt.T @ np.diag([1, 1, d_sign]) @ U.T
                pred_aligned = pred_c @ R_align.T
                rmsd = float(np.sqrt(((pred_aligned - gt_c) ** 2).sum(-1).mean()))
                p_dist = np.linalg.norm(
                    pred_aligned[:, None, :] - pred_aligned[None, :, :], axis=-1)
                g_dist = np.linalg.norm(
                    gt_c[:, None, :] - gt_c[None, :, :], axis=-1)
                close_mask = (g_dist < 15.0) & (g_dist > 0)
                if close_mask.sum() > 0:
                    diff = np.abs(p_dist - g_dist)[close_mask]
                    score = ((diff < 0.5).mean() + (diff < 1.0).mean()
                             + (diff < 2.0).mean() + (diff < 4.0).mean()) / 4
                    per_rep_lddt.append(float(score))
                else:
                    per_rep_lddt.append(float("nan"))
                per_rep_rmsd.append(rmsd)

            # Save the FULL CA-only coord array per replicate to npz for distance analysis.
            n_res = mask.shape[0] // 14
            # CA atoms are at indices 1, 15, 29, ... (every 14)
            ca_idx = np.arange(n_res) * 14 + 1
            valid_ca = ca_idx[ca_idx < mask.shape[0]]
            ca_per_rep = X_pred_np[:, valid_ca, :]  # [D, n_res, 3]
            np.savez(
                out_dir / f"{safe_filename(acc)}_coords.npz",
                ca=ca_per_rep,
                gt_ca=gt_coord[valid_ca],
                mask_ca=mask[valid_ca],
                init_noise_ca=init_noise.detach().float().cpu().numpy()[:, valid_ca, :],
            )

            # Save best PDB
            ATOM14_NAMES = ['N', 'CA', 'C', 'O', 'CB'] + [f'V{j}' for j in range(14 - 5)]
            ATOM14_ELEMENTS = ['N', 'C', 'C', 'O', 'C'] + ['X'] * 9
            best_idx = (int(np.nanargmax(per_rep_lddt))
                        if any(not np.isnan(x) for x in per_rep_lddt) else 0)
            for d in range(X_pred_np.shape[0]):
                fname = f"{safe_filename(acc)}_rep{d}.pdb"
                pdb_path = out_dir / "pdb" / fname
                coords = X_pred_np[d]
                aid = 1
                with open(pdb_path, "w") as fh:
                    for ri in range(n_res):
                        for j in range(14):
                            atom_global_idx = ri * 14 + j
                            if atom_global_idx >= coords.shape[0]:
                                break
                            if not mask[atom_global_idx]:
                                continue
                            c = coords[atom_global_idx]
                            name = ATOM14_NAMES[j]
                            elem = ATOM14_ELEMENTS[j]
                            if name.startswith('V'):
                                continue
                            fh.write(
                                f"ATOM  {aid:5d}  {name:<3s} ALA A{ri + 1:4d}    "
                                f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00           {elem}\n"
                            )
                            aid += 1
                    fh.write("END\n")

            rows.append(dict(
                example_id=example_id,
                acc=acc,
                cfg_scale=args.cfg_scale,
                rmsd_aligned_mean=float(np.nanmean(per_rep_rmsd)),
                rmsd_aligned_min=float(np.nanmin(per_rep_rmsd)),
                lddt_mean=float(np.nanmean(per_rep_lddt)),
                lddt_max=float(np.nanmax(per_rep_lddt)),
                n_replicates=len(per_rep_rmsd),
                L_atom=int(mask.sum()),
                override_text=args.override_text or "",
            ))
            n_done += 1
            dt = time.time() - t0
            print(f"[rank{rank}] {acc} cfg={args.cfg_scale} "
                  f"RMSD_min={rows[-1]['rmsd_aligned_min']:.1f} "
                  f"lDDT_max={rows[-1]['lddt_max']:.3f} dt={dt:.0f}s",
                  flush=True)
        except Exception as e:
            n_failed += 1
            import traceback
            traceback.print_exc()
            print(f"[rank{rank}] eval failed batch {batch_idx}: "
                  f"{type(e).__name__}: {str(e)[:200]}", flush=True)

    df = pd.DataFrame(rows)
    rank_csv = out_dir / f"results_rank{rank}.csv"
    df.to_csv(rank_csv, index=False)
    print(f"[rank{rank}] saved {len(df)} rows -> {rank_csv}  done={n_done} "
          f"failed={n_failed}", flush=True)
    if world_size > 1:
        dist.barrier()

    if is_main:
        all_dfs = []
        for r in range(world_size):
            p = out_dir / f"results_rank{r}.csv"
            if p.exists():
                all_dfs.append(pd.read_csv(p))
        if all_dfs:
            merged = pd.concat(all_dfs, ignore_index=True)
            merged.to_csv(out_dir / "results_all.csv", index=False)
            print(f"[OUT] {out_dir}/results_all.csv  rows={len(merged)}", flush=True)


if __name__ == "__main__":
    main()
