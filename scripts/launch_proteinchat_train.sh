#!/usr/bin/env bash
# Full v2.0 training on RCSB-PDB ProteinChat-style data.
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
mkdir -p /data/workspace/caiqingran/protein_design_v2/logs/rfd3_proteinchat/train

# 6 new epochs over ~142K real PDB structures.
# ckpt_epoch=570; max_epochs = 570 + 1 + 6 = 577
torchrun --nproc_per_node=4 --master_port=29521 -m rfd3.train \
    experiment=rcsb_proteinchat_v2 \
    trainer.devices_per_node=4 \
    trainer.max_epochs=577 \
    trainer.n_examples_per_epoch=142277 \
    paths.log_dir=/data/workspace/caiqingran/protein_design_v2/logs/rfd3_proteinchat/train \
    ckpt_path="$FOUNDRY_CKPT_V2" \
  2>&1 | tee /data/workspace/caiqingran/protein_design_v2/logs/rfd3_proteinchat/train/launch_$(date +%s).log
