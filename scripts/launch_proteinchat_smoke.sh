#!/usr/bin/env bash
# 1-step smoke test for the v2.0 model on RCSB-PDB ProteinChat-style data.
set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate foundry312
export PYTHONNOUSERSITE=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/workspace/caiqingran/protein_design_v2/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export FOUNDRY_CKPT_V2=/data/workspace/caiqingran/protein_design_v2/ckpts/rfd3_latest.ckpt
export HYDRA_FULL_ERROR=1

cd /data/workspace/caiqingran/protein_design/foundry
mkdir -p /data/workspace/caiqingran/protein_design_v2/logs/rfd3_proteinchat/smoke

torchrun --nproc_per_node=1 --master_port=29520 -m rfd3.train \
    experiment=rcsb_proteinchat_v2 \
    trainer.devices_per_node=1 \
    trainer.max_epochs=572 \
    trainer.n_examples_per_epoch=2 \
    trainer.limit_val_batches=2 \
    trainer.checkpoint_every_n_epochs=1 \
    paths.log_dir=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_proteinchat/smoke \
    ckpt_path="$FOUNDRY_CKPT_V2" \
  2>&1 | tee /tmp/proteinchat_smoke.log
