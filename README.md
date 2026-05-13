# RFD3-text-conditioned

Text-conditioned fine-tuning of **RFdiffusion3 (RFD3)** for end-to-end **function-text → 3D protein structure** generation.

Adds a text-conditioning pathway (encoder → projection → cross-attention → AdaLN-Zero) to vanilla RFD3, fine-tunes on Swiss-Prot + AFDB-pLDDT + ProteinChat + RCSB-PDB description data with LoRA, and evaluates against open baselines (Pinal, ProDVa, CFP-Gen, DPLM-2) on the same n=20 / n=80 protein test sets.

---

## Repo layout

```
RFD3-text-conditioned/
├── foundry/                       # Fork of RFD3/RF3/MPNN model code
│   └── models/rfd3/
│       ├── src/rfd3/
│       │   ├── model/
│       │   │   ├── RFD3.py                          # Top-level model (text path wired in)
│       │   │   ├── RFD3_diffusion_module.py
│       │   │   ├── layers/
│       │   │   │   ├── blocks.py                    # LocalTokenTransformerBlock + AdaLN-Zero call sites
│       │   │   │   └── af3_diffusion_transformer.py
│       │   │   └── text_conditioning/
│       │   │       ├── text_encoder.py              # PubMedBERT / SapBERT / Snowflake-arctic
│       │   │       ├── text_projection.py
│       │   │       ├── cross_attn.py                # GatedCrossAttention
│       │   │       ├── ada_ln_zero.py               # V5 AdaLN-Zero modulation
│       │   │       └── lora.py                      # freeze_all_but_lora_and_modules helper
│       │   ├── inference/                           # rollout / sampler entry points
│       │   └── train.py
│       └── configs/                                 # Hydra configs
│           ├── experiment/
│           │   ├── combined_v2.yaml                 # baseline text-cond v2
│           │   ├── combined_v3.yaml                 # v3 (cross-attn frozen by bug)
│           │   ├── combined_v4.yaml                 # v4 (cross-attn live, PubMedBERT)
│           │   ├── combined_v5.yaml                 # v5 (arctic encoder + AdaLN-Zero)
│           │   └── vanilla_uncond.yaml              # vanilla RFD3 baseline
│           └── model/components/
│               ├── lora_v2.yaml                     # ← trainable_prefixes whitelist
│               └── text_conditioning_v5.yaml
├── scripts/                       # Data pipeline + training launchers (local)
│   ├── build_*.py                                   # Dataset builders
│   ├── cache_text_features_*.py                     # Pre-compute text encoder features
│   ├── launch_*.sh                                  # Training launchers
│   ├── sctm_eval.py / sctm_eval_v2.py               # scRMSD via ProteinMPNN→ESMFold
│   ├── v4_ckpt_diagnose.py                          # Verifies gate / o_proj / AdaLN-Zero norms
│   ├── eval/                                        # TM-score / GDT-TS / Foldseek runners
│   │   ├── eval_tmscore_gdtts_eight_group.py
│   │   ├── eval_foldseek_eight_group.py
│   │   └── build_eight_group_summary.py
│   └── lthpc_extras/                                # 4×A800 launchers + watchers
│       ├── launch_v4_full.sh
│       ├── test_rollout_v3.py / test_rollout_v3_fixed.py
│       ├── test_rollout_v4_ood.py
│       ├── v4_ckpt_watcher.sh / v5_ckpt_watcher.sh
│       └── cache_text_features_v5_arctic.py
└── .gitignore
```

---

## Quick start — full reproduction path

### 0. System

Tested on Ubuntu 22.04, CUDA 12.1, 4× NVIDIA A800 80GB. Single-node multi-GPU via `torchrun`.

### 1. Environment

```bash
conda create -n foundry312 python=3.12 -y
conda activate foundry312

# PyTorch (must match your CUDA)
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Install foundry + RFD3 + RF3 + MPNN
cd foundry
pip install -e ./src                       # base foundry package
pip install -e ./models/rfd3
pip install -e ./models/rf3
pip install -e ./models/mpnn

# Text-encoder / HF deps
pip install transformers==4.44 accelerate peft datasets sentence-transformers

# Eval-side deps
pip install biotite biopython pyyaml hydra-core omegaconf lightning
```

For text-feature caching with Snowflake arctic (V5 encoder):
```bash
pip install sentence-transformers>=2.7
```

For scRMSD eval (ProteinMPNN → ESMFold pipeline):
```bash
pip install fair-esm fair-esm[esmfold]
```

### 2. Vanilla RFD3 checkpoint

Download official RFD3 weights from the [Generate Biomedicines RFdiffusion3 release](https://github.com/Generate-Biomedicines/rfdiffusion3) and place at:
```
$DATA_ROOT/ckpts/rfd3_latest.ckpt
```
Reference it as `paths.ckpt_dir` in `configs/paths/default.yaml`.

### 3. Data — three layers

| Layer | Source | Size | Builder |
|---|---|---|---|
| **L1 SwissProt** | UniProt 2024-Q4 SwissProt 575K | ~5 GB | `scripts/parse_uniprot_sprot.py` → `scripts/filter_enzymes_uniprot.py` |
| **L2 AFDB-pLDDT filter** | AlphaFold DB v6 (CC-BY) | depends | `scripts/compute_afdb_plddt.py` (keep ≥70 mean pLDDT) |
| **L3 ProteinChat + RCSB** | ProteinChat (LLaVA-style captions) + RCSB-PDB descriptions | ~1.5 GB | `scripts/download_rcsb_pdb_files.py` → `scripts/build_rcsb_proteinchat_dataset.py` |

Combine into the training-ready unified set:
```bash
python scripts/build_combined_dataset.py \
    --l1 path/to/sprot_filtered.csv \
    --l2 path/to/afdb_filtered.csv \
    --l3 path/to/proteinchat_rcsb.csv \
    --out $DATA_ROOT/combined_v5_414K.parquet
```

For V5 dedup at 50% identity (recommended — drops 414K→75.9K, removes ribosomal/MPro redundancy):
```bash
mmseqs easy-cluster $DATA_ROOT/sequences.fasta /tmp/clu /tmp/mmseqs_tmp \
    --min-seq-id 0.5 -c 0.8 --cov-mode 0
python scripts/build_quality_subset.py --representatives /tmp/clu_rep_seq.fasta \
    --combined $DATA_ROOT/combined_v5_414K.parquet \
    --out $DATA_ROOT/combined_v5_dedup_75900.parquet
```

### 4. Pre-cache text features

Caching is critical: text encoder is frozen, so caching the per-token + pooled embeddings avoids re-encoding every batch.

V4 (PubMedBERT-large):
```bash
python scripts/cache_text_features_v2.py \
    --csv $DATA_ROOT/combined_v5_dedup_75900.parquet \
    --encoder microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract \
    --out $DATA_ROOT/text_cache/pubmedbert_large.h5
```

V5 (Snowflake `arctic-embed-l-v2.0` — recommended, cos-sim 0.34 vs PubMedBERT's 0.96 = much sharper signal):
```bash
python scripts/lthpc_extras/cache_text_features_v5_arctic.py \
    --csv $DATA_ROOT/combined_v5_dedup_75900.parquet \
    --out $DATA_ROOT/text_cache/arctic_l_v2.h5
```

### 5. Training

#### V4 (PubMedBERT, 414K full, no AdaLN-Zero)
```bash
torchrun --nproc_per_node=4 --master_port=29599 -m rfd3.train \
    experiment=combined_v4 \
    trainer.devices_per_node=4 \
    trainer.max_epochs=572 \
    trainer.checkpoint_every_n_epochs=1
```

#### V5 (arctic encoder + AdaLN-Zero + dedup 75.9K)
> **Important reproduction note (V5.1 finding).** Before training V5 you MUST verify that
> `configs/model/components/lora_v2.yaml` lists `ada_ln_zero_blocks` under
> `trainable_prefixes`. Our first V5 run trained 571 epochs with AdaLN-Zero frozen
> at zero because this prefix was missing — `freeze_all_but_lora_and_modules`
> silently dropped it from the trainable set. The fix is one line:
>
> ```yaml
> trainable_prefixes:
>   - token_initializer.text_projection
>   - token_initializer.text_hidden_projection
>   - diffusion_module.diffusion_transformer.text_cross_attn_blocks
>   - diffusion_module.diffusion_transformer.ada_ln_zero_blocks   # <-- required for V5
> ```

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --nproc_per_node=4 --master_port=29599 -m rfd3.train \
    experiment=combined_v5 \
    trainer.devices_per_node=4 \
    trainer.max_epochs=573 \
    trainer.n_examples_per_epoch=75900 \
    trainer.checkpoint_every_n_epochs=1
```

#### Vanilla baseline (no text)
```bash
torchrun --nproc_per_node=4 -m rfd3.train experiment=vanilla_uncond
```

#### Live ckpt diagnostic (gate / o_proj / AdaLN-Zero norms)
```bash
python scripts/v4_ckpt_diagnose.py path/to/epoch-NNNN.ckpt
```
PASS verdict requires: gate moved (≠ init), o_proj norm > 0, AdaLN-Zero modulation norm > 0.

### 6. Rollout (text → PDB)

```bash
python scripts/lthpc_extras/test_rollout_v3_fixed.py \
    --ckpt path/to/epoch-NNNN.ckpt \
    --config experiment=combined_v5 \
    --texts path/to/test_set_texts_v3.json \
    --cfg-scale 5.0 \
    --output-dir outputs/v5_rollout/
```

### 7. Evaluation

#### TM-score / GDT-TS vs ground-truth AFDB
```bash
python scripts/eval/eval_tmscore_gdtts_eight_group.py \
    --pred-dirs A_vanilla_RFD3 C_v3_FT_dead V4_v4_FT V5_arctic Pinal ProDVa CFP-Gen DPLM-2 \
    --gt-dir gt_pdbs_full/ \
    --out metrics/tm_gdt.json
```

#### Foldseek 3Di hit (function-agnostic structural homology)
```bash
python scripts/eval/eval_foldseek_eight_group.py \
    --pred-dirs <same-groups> \
    --foldseek-db pdb100 \
    --out metrics/foldseek.json
```

#### scRMSD (ProteinMPNN → ESMFold → Kabsch min over 8 seqs, RFD3 designability threshold <1.5 Å)
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/sctm_eval_v2.py \
    --pred-dir outputs/v5_rollout/ \
    --gt-dir gt_pdbs_full/ \
    --n-seqs-per-protein 8 \
    --out metrics/sctm.json
```

#### Final 8-group summary table
```bash
python scripts/eval/build_eight_group_summary.py \
    --tm metrics/tm_gdt.json \
    --foldseek metrics/foldseek.json \
    --sctm metrics/sctm.json \
    --out metrics/summary.md
```

---

## Architecture versions (summary)

| Version | Text encoder | Cond. path | LoRA | Notable behavior |
|---|---|---|---|---|
| V2 | PubMedBERT-base | per-token cross-attn | r=32 | early SwissProt-only |
| V3 | PubMedBERT-large | cross-attn (frozen by bug) | r=32 | gate stayed at init → dead |
| V4 | PubMedBERT-large | cross-attn (live) | r=128 | gate=0.05 frozen-ish, CFG disabled at inference |
| V5 | Snowflake arctic-embed-l-v2.0 | cross-attn + AdaLN-Zero (all 18 blocks) | r=128 | dedup 75.9K, CFG drop_prob=0.15 — **but** AdaLN-Zero was frozen by missing trainable_prefix until the fix above |

---

## Test sets

- **n=20**: 20 SwissProt entries held out from V4/V5 training (`A0M2K0..B0G143`), used to compare all 9 groups (incl. open baselines).
- **n=80 OOD**: UniProt entries dated **≥ 2025-04** (after Pinal / CFP-Gen training cutoffs), MMseqs2-deduped at 30% vs pre-2025 SwissProt. The "fair" comparison set.

Both sets ship with per-protein function texts assembled from UniProt comment-function, EC, Rhea, cofactor, activity_reg, domain, PTM, and disease fields (V5.2 "C2" recipe — keeps cos-sim ≈ baseline 0.34 without InterPro/GO family-boilerplate inflation).

---

## License

Code: Apache 2.0 (matches upstream RFD3).
Models: see Generate Biomedicines RFD3 license.
Data: AlphaFold DB (CC-BY-4.0), UniProt (CC-BY-4.0), RCSB-PDB (CC-0).
