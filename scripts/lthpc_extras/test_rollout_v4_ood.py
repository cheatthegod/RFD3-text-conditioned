"""Full diffusion rollout for v3 ckpt(epoch-571,combined_v3 architecture).

Loads model with v2.0 architecture (PubMedBERT-large + cross-attn + LoRA r=32) via
experiment=combined_v3, then runs inference_sampler full denoising rollout on the
test/val set. Saves predicted CA coords as PDB and computes RMSD/lDDT vs GT.
"""
from __future__ import annotations

import argparse
import os
import re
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
    ap.add_argument("--limit", type=int, default=1000,
                    help="Max samples per rank (total = limit × world_size)")
    ap.add_argument("--diffusion_batch_size", type=int, default=16,
                    help="Noise replicates per protein (parallel on GPU)")
    ap.add_argument("--cfg_scale", type=float, default=5.0)
    ap.add_argument("--val_loader_name", default="combined_v2_val")
    ap.add_argument("--save_pdbs", action="store_true")
    ap.add_argument("--config_dir",
                    default="/data/workspace/caiqingran/protein_design/foundry/models/rfd3/configs")
    ap.add_argument("--experiment", default="combined_v3")
    ap.add_argument("--use_fixed_init", action="store_true",
                    help="Replace coord_to_be_noised with zeros + clear motif mask. Forces de novo gen.")
    ap.add_argument("--ckpt_label", default="v3", help="label for outputs (e.g. v3 or vanilla)")
    ap.add_argument("--groupB_random_init", action="store_true",
                    help="Random-init TextProjection / TextHidden / GatedCrossAttn gate after load. For vanilla+text ablation.")
    ap.add_argument("--remap_lora_keys", action="store_true",
                    help="Remap to_q/k/v/o.weight -> .base_layer.weight when loading vanilla ckpt into v3 arch.")
    ap.add_argument("--rad_motif_csv", default=None,
                    help="Path to retrieval_top1.csv with val_eid + neighbor_path columns. If set, use neighbor GT as motif scaffold.")
    ap.add_argument("--rad_motif_fraction", type=float, default=1.0,
                    help="Fraction (0-1) of residues from neighbor to use as motif (rest free). Default 1.0 = full motif.")
    ap.add_argument("--rad_seed", type=int, default=42)
    ap.add_argument("--rad_motif_atoms", default='ca', choices=['ca', 'backbone'],
                    help="Which atoms from neighbor to use as motif: ca (1 atom/res) or backbone (N/CA/C/O = 4 atoms/res)")
    ap.add_argument("--ood_csv", default=None,
                    help="Override val_loader csv with this CSV (e.g. for OOD eval). Disables text_pool_npy since the OOD CSV has fresh ACCs with no precomputed pool.")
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
    with initialize_config_dir(version_base="1.3", config_dir=args.config_dir):
        cfg = compose(config_name="train",
                      overrides=[f"experiment={args.experiment}"])
    if is_main:
        print(f"[rank0] config composed (experiment={args.experiment})", flush=True)

    model = hydra.utils.instantiate(cfg.model.net, _recursive_=False)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    if isinstance(sd, dict) and any(k.startswith("shadow.") for k in sd.keys()):
        eval_sd = {k[len("shadow."):]: v for k, v in sd.items() if k.startswith("shadow.")}
    elif isinstance(sd, dict) and any(k.startswith("model.") for k in sd.keys()):
        eval_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    else:
        eval_sd = sd
    if args.remap_lora_keys:
        # Remap vanilla "to_q.weight" -> "to_q.base_layer.weight" so it loads
        # into LoRA-wrapped layers (peft renames).
        remapped = {}
        for k, v in eval_sd.items():
            if k.endswith((".to_q.weight", ".to_k.weight", ".to_v.weight", ".to_o.weight",
                           ".to_q.bias",   ".to_k.bias",   ".to_v.bias",   ".to_o.bias")):
                base = k.rsplit(".", 1)[0] + ".base_layer." + k.rsplit(".", 1)[1]
                remapped[base] = v
            else:
                remapped[k] = v
        eval_sd = remapped
        if is_main:
            print(f"[rank0] LoRA-key remap: {len(eval_sd)} keys after remap", flush=True)
    missing, unexpected = model.load_state_dict(eval_sd, strict=False)
    if args.groupB_random_init and is_main:
        print(f"[rank0] GroupB: re-init TextProjection / TextHiddenProjection / GatedCrossAttn (Kaiming + gate=0.1)", flush=True)
    if args.groupB_random_init:
        import torch.nn as nn, math
        for name, mod in model.named_modules():
            cls = mod.__class__.__name__
            if cls in ("TextProjection", "TextHiddenProjection"):
                for p in mod.parameters():
                    if p.dim() >= 2:
                        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                    else:
                        nn.init.zeros_(p)
            if cls == "GatedCrossAttention":
                if hasattr(mod, "gate"):
                    with torch.no_grad():
                        mod.gate.fill_(0.1)
                if hasattr(mod, "o_proj") and isinstance(mod.o_proj, nn.Linear):
                    nn.init.kaiming_uniform_(mod.o_proj.weight, a=math.sqrt(5))
    if is_main:
        print(f"[rank0] ckpt loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    if args.cfg_scale is not None:
        model.inference_sampler.cfg_scale = float(args.cfg_scale)
        if is_main:
            print(f"[rank0] CFG scale set to {args.cfg_scale}", flush=True)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    val_cfg = cfg.datasets.val[args.val_loader_name]
    if val_cfg is None:
        raise ValueError(f"val loader {args.val_loader_name} is null")
    if args.ood_csv is not None:
        from omegaconf import OmegaConf, open_dict
        OmegaConf.set_struct(val_cfg, False)
        # Swap the wrapper-level CSV (TextConditionedDatasetWrapper.csv_path)
        # and disable text_pool_npy (we don't have a precomputed pool for OOD).
        val_cfg.dataset.csv_path = args.ood_csv
        val_cfg.dataset.text_pool_npy = None
        # Also swap the base PandasDataset CSV so example_id/path/etc come from OOD.
        val_cfg.dataset.base_dataset.dataset.data = args.ood_csv
        OmegaConf.set_struct(val_cfg, True)
        if is_main:
            print(f"[rank0] OOD MODE: val csv -> {args.ood_csv}", flush=True)
    dataset = hydra.utils.instantiate(val_cfg.dataset)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=False, drop_last=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=2,
                        prefetch_factor=3, collate_fn=lambda x: x)
    if is_main:
        print(f"[rank0] dataset size {len(dataset)}, per-rank batches {len(loader)}", flush=True)

    rows = []
    t0 = time.time()
    n_done = n_skipped = n_failed = 0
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
            if n_skipped <= 3:
                print(f"[rank{rank}] data load failed batch {batch_idx}: "
                      f"{type(e).__name__}: {str(e)[:150]}", flush=True)
            continue

        try:
            example = batch[0]
            example_id = str(example["example_id"])
            f = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in example["feats"].items()}
            input_dict = {"f": f}
            if "function_text" in example:
                input_dict["function_text"] = example["function_text"]
            init_noise = example["coord_atom_lvl_to_be_noised"].to(device)
            d_target = args.diffusion_batch_size
            if init_noise.shape[0] != d_target:
                if init_noise.shape[0] >= d_target:
                    init_noise = init_noise[:d_target]
                else:
                    rep = (d_target + init_noise.shape[0] - 1) // init_noise.shape[0]
                    init_noise = init_noise.repeat(rep, 1, 1)[:d_target]
            if args.use_fixed_init:
                init_noise = torch.zeros_like(init_noise)
                if "is_motif_atom_with_fixed_coord" in f:
                    f["is_motif_atom_with_fixed_coord"] = torch.zeros_like(
                        f["is_motif_atom_with_fixed_coord"]).bool()

            # ============== RAD: motif scaffolding from text-retrieved neighbor ==============
            if args.rad_motif_csv is not None:
                try:
                    import pandas as _pd, gzip as _gz, numpy as _np
                    if not hasattr(main, "_rad_df"):
                        main._rad_df = _pd.read_csv(args.rad_motif_csv)
                        main._rad_df = main._rad_df.set_index('val_eid')
                    if example_id in main._rad_df.index:
                        nb_path = str(main._rad_df.loc[example_id, 'neighbor_path'])
                        # Read backbone N/CA/C/O atoms from neighbor PDB
                        # Group by (chain, resseq) so we get 4 atoms per residue when available.
                        opener = _gz.open if nb_path.endswith('.gz') else open
                        nb_residues = []  # list of dicts {N, CA, C, O}
                        cur_resseq = None
                        cur_atoms = {}
                        with opener(nb_path, 'rt') as nfh:
                            for line in nfh:
                                if not line.startswith('ATOM'):
                                    continue
                                resseq = line[22:27]
                                aname = line[12:16].strip()
                                if aname not in ('N','CA','C','O'):
                                    continue
                                if cur_resseq != resseq:
                                    if cur_atoms:
                                        nb_residues.append(cur_atoms)
                                    cur_atoms = {}
                                    cur_resseq = resseq
                                cur_atoms[aname] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                            if cur_atoms:
                                nb_residues.append(cur_atoms)
                        # Get GT shape
                        gt_atoms = example['ground_truth']['coord_atom_lvl']  # [L_atom, 3]
                        L_atom = gt_atoms.shape[0]
                        n_res_gt = L_atom // 14
                        n_use = min(n_res_gt, len(nb_residues))
                        new_init = torch.zeros(d_target, L_atom, 3, device=device)
                        _np.random.seed(args.rad_seed)
                        n_motif_res = max(1, int(n_use * args.rad_motif_fraction))
                        motif_res = _np.random.choice(n_use, size=n_motif_res, replace=False)
                        motif_res.sort()
                        is_motif = torch.zeros(L_atom, dtype=torch.bool, device=device)
                        # atom14 layout: 0=N, 1=CA, 2=C, 3=O
                        ATOM_IDX = {'N': 0, 'CA': 1, 'C': 2, 'O': 3}
                        atom_names_to_use = ['CA'] if args.rad_motif_atoms == 'ca' else ['N', 'CA', 'C', 'O']
                        n_set = 0
                        for r_idx in motif_res:
                            r_atoms = nb_residues[r_idx]
                            for an in atom_names_to_use:
                                if an not in r_atoms:
                                    continue
                                a14 = ATOM_IDX[an]
                                global_idx = r_idx * 14 + a14
                                if global_idx >= L_atom:
                                    continue
                                xyz = r_atoms[an]
                                for d in range(d_target):
                                    new_init[d, global_idx, 0] = xyz[0]
                                    new_init[d, global_idx, 1] = xyz[1]
                                    new_init[d, global_idx, 2] = xyz[2]
                                is_motif[global_idx] = True
                                n_set += 1
                        init_noise = new_init
                        f['is_motif_atom_with_fixed_coord'] = is_motif
                        if is_main and n_done < 3:
                            print(f'[rank{rank}] RAD ({args.rad_motif_atoms}): motif {n_motif_res}/{n_use} res, {n_set} atoms fixed', flush=True)
                except Exception as _e:
                    if is_main:
                        import traceback; traceback.print_exc()
                        print(f'[rank{rank}] RAD failed for {example_id}: {_e}', flush=True)
            # =====================================================================

            with torch.no_grad():
                if hasattr(model, "_maybe_encode_text"):
                    model._maybe_encode_text(input_dict)
                if hasattr(model, "_maybe_project_text_hidden"):
                    model._maybe_project_text_hidden(input_dict)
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
                if pred_m.shape[0] == 0 or gt_m.shape[0] == 0:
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
                    score = (
                        (diff < 0.5).mean()
                        + (diff < 1.0).mean()
                        + (diff < 2.0).mean()
                        + (diff < 4.0).mean()
                    ) / 4
                    per_rep_lddt.append(float(score))
                else:
                    per_rep_lddt.append(float("nan"))
                per_rep_rmsd.append(rmsd)

            if args.save_pdbs and X_pred_np is not None:
                best_idx = (
                    int(np.nanargmax(per_rep_lddt))
                    if any(not np.isnan(x) for x in per_rep_lddt)
                    else 0
                )
                fname = safe_filename(example_id) + ".pdb"
                pdb_path = out_dir / "pdb" / fname
                # atom14 layout: idx 0=N, 1=CA, 2=C, 3=O, 4=CB, 5-13=residue-specific or virtual
                # Write all 14 atoms per residue with correct names; element column matches.
                # Don't apply mask here - keep full coords so downstream tools see proper backbone.
                ATOM14_NAMES = ['N', 'CA', 'C', 'O', 'CB'] + [f'V{j}' for j in range(14 - 5)]
                ATOM14_ELEMENTS = ['N', 'C', 'C', 'O', 'C'] + ['X'] * 9
                coords = X_pred_np[best_idx]  # [L_atom, 3] = [n_res*14, 3]
                n_res = coords.shape[0] // 14
                # mask is per-atom; reshape to per-residue
                mask_per_atom = mask
                if mask_per_atom.shape[0] != coords.shape[0]:
                    # mask shape may differ; reduce to all-True
                    mask_per_atom = np.ones(coords.shape[0], dtype=bool)
                aid = 1
                with open(pdb_path, "w") as fh:
                    for ri in range(n_res):
                        for j in range(14):
                            atom_global_idx = ri * 14 + j
                            if atom_global_idx >= coords.shape[0]: break
                            # Skip atoms masked out (invalid) or virtual placeholders with zero coord
                            if not mask_per_atom[atom_global_idx]:
                                continue
                            c = coords[atom_global_idx]
                            name = ATOM14_NAMES[j]
                            elem = ATOM14_ELEMENTS[j]
                            # Skip virtual atoms (V0-V8) — they're padding when mask says invalid
                            # but if mask is all-True we still skip Vn to keep PDB clean
                            if name.startswith('V') and not mask_per_atom[atom_global_idx]:
                                continue
                            fh.write(
                                f"ATOM  {aid:5d}  {name:<3s} ALA A{ri + 1:4d}    "
                                f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00           {elem}\n"
                            )
                            aid += 1
                    fh.write("END\n")

            rows.append(dict(
                example_id=example_id,
                rmsd_aligned_mean=float(np.nanmean(per_rep_rmsd)),
                rmsd_aligned_min=float(np.nanmin(per_rep_rmsd)),
                lddt_mean=float(np.nanmean(per_rep_lddt)),
                lddt_max=float(np.nanmax(per_rep_lddt)),
                n_replicates=len(per_rep_rmsd),
                L_atom=int(mask.sum()),
            ))
            n_done += 1
            if n_done % 10 == 0 or n_done <= 5:
                dt = time.time() - t0
                print(f"[rank{rank}] {n_done} done  RMSD_min={rows[-1]['rmsd_aligned_min']:.1f}  "
                      f"lDDT_max={rows[-1]['lddt_max']:.3f}  elapsed={dt:.0f}s  "
                      f"rate={n_done / max(dt, 1):.2f}/s", flush=True)
        except Exception as e:
            n_failed += 1
            if n_failed <= 3:
                print(f"[rank{rank}] eval failed batch {batch_idx}: "
                      f"{type(e).__name__}: {str(e)[:200]}", flush=True)

    df = pd.DataFrame(rows)
    rank_csv = out_dir / f"results_rank{rank}.csv"
    df.to_csv(rank_csv, index=False)
    print(f"[rank{rank}] saved {len(df)} rows -> {rank_csv}  done={n_done} "
          f"skipped={n_skipped} failed={n_failed}", flush=True)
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
            print(f"  RMSD_aligned_min: mean={merged.rmsd_aligned_min.mean():.2f}  "
                  f"median={merged.rmsd_aligned_min.median():.2f}", flush=True)
            print(f"  lDDT_max:         mean={merged.lddt_max.mean():.3f}  "
                  f"median={merged.lddt_max.median():.3f}", flush=True)


if __name__ == "__main__":
    main()
