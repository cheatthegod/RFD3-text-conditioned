"""Full diffusion rollout evaluation: generate structures from text + noise.

For each test protein:
  1. Load function_text + length from test_full.csv
  2. Build f dict via atomworks pipeline (provides GT atom_array)
  3. Sample pure random noise [D, L_atom, 3]
  4. Run RFD3.forward → full diffusion rollout (with CFG if enabled)
  5. Save predicted coords as PDB
  6. Compute lDDT vs ground truth

Usage:
    /home/ubuntu/miniconda3/envs/foundry312/bin/torchrun --nproc_per_node=4 \
        scripts/test_rollout.py --ckpt ... --out_dir ... --limit 999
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
from torch.utils.data import DataLoader, DistributedSampler

SRC = Path(
    "/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/foundry/models/rfd3/src"
)
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out_dir", required=True, help="Directory to write PDB outputs + metrics CSV")
    ap.add_argument("--limit", type=int, default=999, help="Max samples per rank")
    ap.add_argument("--diffusion_batch_size", type=int, default=8,
                    help="Noise replicates per protein (parallel on GPU)")
    ap.add_argument("--cfg_scale", type=float, default=5.0,
                    help="Classifier-free guidance scale (overrides cfg)")
    ap.add_argument("--val_loader_name", default="prot2text_test")
    ap.add_argument("--save_pdbs", action="store_true",
                    help="Save predicted PDB files (slow on large runs)")
    ap.add_argument("--config_dir", default=str(
        Path("/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/foundry/models/rfd3/configs").resolve()
    ))
    ap.add_argument("--experiment", default="prot2text_text_cond_A",
                    help="Hydra experiment override (controls model/datasets composition)")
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

    # Compose config
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=args.config_dir):
        cfg = compose(config_name="train", overrides=[f"experiment={args.experiment}"])
    if is_main:
        print(f"[rank0] config composed", flush=True)

    # Build & load model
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

    # Patch CFG scale on the fly if requested
    if args.cfg_scale is not None:
        model.inference_sampler.cfg_scale = float(args.cfg_scale)
        if is_main:
            print(f"[rank0] CFG scale set to {args.cfg_scale}", flush=True)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False

    # Build dataset (uses val/prot2text_test config which has is_inference=False
    # but model.eval() ensures full rollout via inference_sampler).
    val_cfg = cfg.datasets.val[args.val_loader_name]
    if val_cfg is None:
        raise ValueError(f"val loader {args.val_loader_name} is null")
    dataset = hydra.utils.instantiate(val_cfg.dataset)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=False, drop_last=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=2,
                        prefetch_factor=3, collate_fn=lambda x: x)
    if is_main:
        print(f"[rank0] dataset size {len(dataset)}, per-rank batches {len(loader)}", flush=True)

    rows = []
    t0 = time.time()
    n_done = 0
    n_skipped = 0
    n_failed = 0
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
                print(f"[rank{rank}] data load failed batch {batch_idx}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            continue

        try:
            example = batch[0]
            example_id = str(example["example_id"])
            f = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in example["feats"].items()}
            input_dict = {"f": f}
            if "function_text" in example:
                input_dict["function_text"] = example["function_text"]

            # Use the dataset-provided coord_atom_lvl_to_be_noised as init noise.
            # This corresponds to the training-mode noise schedule starting point.
            # The inference_sampler will do full rollout from there.
            init_noise = example["coord_atom_lvl_to_be_noised"].to(device)
            # Resize to requested diffusion_batch_size
            if init_noise.shape[0] != args.diffusion_batch_size:
                d_target = args.diffusion_batch_size
                if init_noise.shape[0] >= d_target:
                    init_noise = init_noise[:d_target]
                else:
                    # Replicate to fill batch
                    rep = (d_target + init_noise.shape[0] - 1) // init_noise.shape[0]
                    init_noise = init_noise.repeat(rep, 1, 1)[:d_target]

            with torch.no_grad():
                if hasattr(model, "_maybe_encode_text"):
                    model._maybe_encode_text(input_dict)
                # Full diffusion rollout via RFD3.forward in eval mode
                output = model.forward(
                    input=input_dict,
                    coord_atom_lvl_to_be_noised=init_noise,
                )

            # output["X_L"] shape [D, L_atom, 3] is the predicted clean coordinates
            X_pred = output.get("X_L", output)  # [D, L_atom, 3]
            if torch.is_tensor(X_pred):
                X_pred_np = X_pred.detach().float().cpu().numpy()
            else:
                X_pred_np = None

            # Compute metrics vs GT (per replicate)
            gt_coord = example["ground_truth"]["coord_atom_lvl"].cpu().numpy()  # [L_atom, 3]
            mask = example["ground_truth"]["mask_atom_lvl"].cpu().numpy().astype(bool)
            if mask.ndim > 1:
                mask = mask[0]

            def kabsch_rmsd(P, Q, mask_arr=None):
                """Aligned (Kabsch) RMSD between predicted P and GT Q on valid atoms."""
                if mask_arr is not None and mask_arr.sum() > 0:
                    P = P[mask_arr]; Q = Q[mask_arr]
                if P.shape[0] < 3:
                    return float("nan")
                # Center
                Pc = P - P.mean(0); Qc = Q - Q.mean(0)
                # SVD
                H = Pc.T @ Qc
                U, S, Vt = np.linalg.svd(H)
                d = np.sign(np.linalg.det(Vt.T @ U.T))
                D_diag = np.diag([1.0, 1.0, d])
                R = Vt.T @ D_diag @ U.T
                P_aligned = Pc @ R.T
                return float(np.sqrt(((P_aligned - Qc) ** 2).sum(-1).mean()))

            def simple_lddt(P, Q, mask_arr=None, cutoff=15.0,
                            thresholds=(0.5, 1.0, 2.0, 4.0)):
                """Alignment-invariant lDDT-like score on Cα atoms.

                For each pair of valid atoms within `cutoff` Å in GT, count how
                many distance-pair changes between P and Q fall under each threshold.
                Returns mean fraction across thresholds, in [0, 1].
                """
                if mask_arr is not None and mask_arr.sum() > 0:
                    P = P[mask_arr]; Q = Q[mask_arr]
                if P.shape[0] < 4:
                    return float("nan")
                # Use a stride to limit O(L^2) cost on big proteins
                L = P.shape[0]
                step = max(1, L // 256)  # cap at ~256 atoms used
                Pi = P[::step]; Qi = Q[::step]
                # Pairwise dists
                Dq = np.linalg.norm(Qi[:, None] - Qi[None, :], axis=-1)
                Dp = np.linalg.norm(Pi[:, None] - Pi[None, :], axis=-1)
                # Mask valid contacts: GT distance under cutoff and not self
                valid = (Dq < cutoff) & (Dq > 1e-3)
                if valid.sum() == 0:
                    return float("nan")
                diff = np.abs(Dp - Dq)
                fracs = []
                for thr in thresholds:
                    fracs.append(((diff < thr) & valid).sum() / valid.sum())
                return float(np.mean(fracs))

            row = {"example_id": example_id, "L_atom": int(X_pred_np.shape[1])}
            if X_pred_np is not None:
                rmsds_raw, rmsds_aligned, lddts = [], [], []
                for d in range(X_pred_np.shape[0]):
                    valid = mask if mask.shape[0] == X_pred_np.shape[1] else None
                    diff = X_pred_np[d] - gt_coord
                    if valid is not None and valid.sum() > 0:
                        raw = float(np.sqrt(((diff[valid]) ** 2).sum(-1).mean()))
                    else:
                        raw = float(np.sqrt((diff ** 2).sum(-1).mean()))
                    rmsds_raw.append(raw)
                    rmsds_aligned.append(kabsch_rmsd(X_pred_np[d], gt_coord, valid))
                    lddts.append(simple_lddt(X_pred_np[d], gt_coord, valid))
                row["rmsd_raw_mean"] = float(np.mean(rmsds_raw))
                row["rmsd_aligned_mean"] = float(np.nanmean(rmsds_aligned))
                row["rmsd_aligned_min"] = float(np.nanmin(rmsds_aligned))
                row["lddt_mean"] = float(np.nanmean(lddts))
                row["lddt_max"] = float(np.nanmax(lddts))
                row["n_replicates"] = len(rmsds_aligned)
                # backward-compat key for prior runs
                row["rmsd_mean"] = row["rmsd_aligned_mean"]
                row["rmsd_min"] = row["rmsd_aligned_min"]
                rmsds = rmsds_aligned
            rows.append(row)

            # Save predicted PDB of best replicate (lowest RMSD vs GT).
            if args.save_pdbs and X_pred_np is not None and "atom_array" in example:
                best = int(np.argmin(rmsds))
                # accession-only filename to avoid weird chars
                acc = example_id
                # parse {['prot2text']}{ACCESSION}{1}{[]} -> ACCESSION
                if "}{" in acc:
                    parts = acc.split("}{")
                    if len(parts) >= 2:
                        acc = parts[1]
                pdb_path = out_dir / "pdb" / f"{acc}_rep{best}.pdb"
                try:
                    import biotite.structure.io.pdb as pdb_io
                    aa = example["atom_array"]
                    if hasattr(aa, "coord"):
                        L_pred = X_pred_np.shape[1]
                        L_aa = len(aa)
                        L = min(L_pred, L_aa)
                        aa_copy = aa[:L].copy()
                        aa_copy.coord = X_pred_np[best, :L].astype(np.float32)
                        # Coerce multi-char chain IDs (Protenix uses A0/B1/...)
                        # down to a single char so PDB writer doesn't refuse.
                        try:
                            cid = np.asarray(aa_copy.chain_id)
                            if cid.dtype.kind == "U" and (np.char.str_len(cid) > 1).any():
                                aa_copy.chain_id = np.array([str(c)[0] for c in cid])
                        except Exception:
                            pass
                        # Zero b_factor to avoid PDB column-width overflow
                        # when the source array carries large or NaN values.
                        try:
                            if "b_factor" in aa_copy.get_annotation_categories():
                                aa_copy.set_annotation("b_factor", np.zeros(len(aa_copy), dtype=np.float32))
                        except Exception:
                            pass
                        f_out = pdb_io.PDBFile()
                        f_out.set_structure(aa_copy)
                        f_out.write(str(pdb_path))
                        row["pdb_path"] = str(pdb_path)
                        row["best_replicate_idx"] = best
                except Exception as e:
                    print(f"[rank{rank}] pdb write failed for {acc}: {e}", flush=True)

            n_done += 1
            if is_main and n_done % 5 == 0:
                rate = n_done / max(time.time() - t0, 1e-3)
                eta = (min(args.limit, len(loader)) - n_done) / max(rate, 1e-3)
                print(f"[rank0] {n_done}/{min(args.limit, len(loader))} rate={rate:.2f}/s eta={eta:.0f}s "
                      f"last_rmsd_mean={row.get('rmsd_mean', float('nan')):.2f}", flush=True)
        except Exception as e:
            n_failed += 1
            print(f"[rank{rank}] forward failed batch {batch_idx} ({example_id if 'example_id' in locals() else '?'}): {type(e).__name__}: {str(e)[:300]}", flush=True)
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
        out_csv = out_dir / "rollout_metrics.csv"
        df_all.to_csv(out_csv, index=False)
        n = len(df_all)
        print(f"\n=== ROLLOUT SUMMARY ===")
        print(f"n proteins: {n}  (failed forward: {n_failed}, skipped data: {n_skipped})")
        if n > 0:
            print(f"rmsd_raw_mean       mean: {df_all['rmsd_raw_mean'].mean():.3f} A  (no alignment, expect 25-35 A)")
            print(f"rmsd_aligned_mean   mean: {df_all['rmsd_aligned_mean'].mean():.3f} A  (Kabsch-aligned)")
            print(f"rmsd_aligned_min    mean: {df_all['rmsd_aligned_min'].mean():.3f} A  (best replicate)")
            print(f"rmsd_aligned_min    p10 : {df_all['rmsd_aligned_min'].quantile(0.1):.3f} A")
            print(f"rmsd_aligned_min    p50 : {df_all['rmsd_aligned_min'].quantile(0.5):.3f} A")
            print(f"rmsd_aligned_min    p90 : {df_all['rmsd_aligned_min'].quantile(0.9):.3f} A")
            print(f"lddt_mean           mean: {df_all['lddt_mean'].mean():.3f}  (alignment-free, [0,1] higher better)")
            print(f"lddt_max            mean: {df_all['lddt_max'].mean():.3f}  (best replicate)")
        print(f"\nresults -> {out_csv}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
