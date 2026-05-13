#!/usr/bin/env bash
# v4 smoke: verify cross-attn gate moves during training (was stuck at 0 in v3).
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate foundry312
export PYTHONNOUSERSITE=1 HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/workspace/caiqingran/protein_design_v2/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HYDRA_FULL_ERROR=1
cd /data/workspace/caiqingran/protein_design/foundry
mkdir -p /data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4/smoke
torchrun --nproc_per_node=1 --master_port=29521 -m rfd3.train \
    experiment=combined_v4 \
    trainer.devices_per_node=1 \
    trainer.max_epochs=572 \
    trainer.n_examples_per_epoch=20 \
    trainer.limit_val_batches=2 \
    trainer.checkpoint_every_n_epochs=1 \
    paths.log_dir=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4/smoke \
  2>&1 | tee /tmp/v4_smoke.log
