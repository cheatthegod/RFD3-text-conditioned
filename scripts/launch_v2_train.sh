#!/usr/bin/env bash
# Launch full v2.0 RFD3 training on lthpc (4×A800 80G, 8 epochs over ~414K train).

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate foundry312
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FOUNDRY_CKPT_V2=/data/workspace/caiqingran/protein_design_v2/ckpts/rfd3_latest.ckpt

cd /home/caiqingran/workspace/protein_design/foundry

# Sanity checks
test -s "$FOUNDRY_CKPT_V2" || { echo "missing $FOUNDRY_CKPT_V2"; exit 1; }
test -s /data/workspace/caiqingran/protein_design_v2/data/train_v2_full.csv \
    || { echo "missing train CSV"; exit 1; }
test -s /data/workspace/caiqingran/protein_design_v2/data/text_pool_train_v2_full.npy \
    || { echo "missing text_pool cache (run cache_text_features_v2.py first)"; exit 1; }

LOG_DIR=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_path_a_v2/train
mkdir -p "$LOG_DIR"

# Resume safety: if a job dir already exists, append timestamp.
RUN_TS=$(date +%Y%m%d_%H%M%S)
LAUNCH_LOG="$LOG_DIR/train_${RUN_TS}.log"

# RFD3 base ckpt is epoch=570; auto-incr +1 then 8 new epochs -> max_epochs = 579
torchrun --nproc_per_node=4 --master_port=29500 -m rfd3.train \
    experiment=prot2text_text_cond_A_v2 \
    trainer.devices_per_node=4 \
    trainer.max_epochs=579 \
    trainer.n_examples_per_epoch=414253 \
    paths.log_dir="$LOG_DIR" \
    ckpt_path="$FOUNDRY_CKPT_V2" \
  2>&1 | tee "$LAUNCH_LOG"
