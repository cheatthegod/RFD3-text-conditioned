#!/usr/bin/env bash
# Smoke-launch v2.0 RFD3 on lthpc: 1 train step + verification.
# Run on lthpc inside `foundry312` env, with the v2 dataset CSVs already built.

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate foundry312
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FOUNDRY_CKPT_V2=/data/workspace/caiqingran/protein_design_v2/ckpts/rfd3_latest.ckpt

cd /home/caiqingran/workspace/protein_design/foundry

# Verify ckpt + data CSVs in place
test -s "$FOUNDRY_CKPT_V2" || { echo "missing $FOUNDRY_CKPT_V2"; exit 1; }
test -s /data/workspace/caiqingran/protein_design_v2/data/train_v2_full.csv || { echo "missing train CSV"; exit 1; }

LOG_DIR=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_path_a_v2/smoke
mkdir -p "$LOG_DIR"

# 1-step smoke: max_epochs = ckpt_epoch (570) + 1 (auto) + 1 new = 572
torchrun --nproc_per_node=1 --master_port=29501 -m rfd3.train \
    experiment=prot2text_text_cond_A_v2 \
    trainer.devices_per_node=1 \
    trainer.max_epochs=572 \
    trainer.n_examples_per_epoch=4 \
    trainer.limit_val_batches=2 \
    trainer.checkpoint_every_n_epochs=1 \
    paths.log_dir="$LOG_DIR" \
    ckpt_path="$FOUNDRY_CKPT_V2" \
  2>&1 | tee "$LOG_DIR/smoke_$(date +%s).log"
