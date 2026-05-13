#!/usr/bin/env bash
# v4 full training: bug-fixed cross-attn (gate moves), LoRA r=128, 5 epochs.
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate foundry312
export PYTHONNOUSERSITE=1 HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/data/workspace/caiqingran/protein_design_v2/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HYDRA_FULL_ERROR=1
cd /data/workspace/caiqingran/protein_design/foundry
mkdir -p /data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4
torchrun --nproc_per_node=4 --master_port=29522 -m rfd3.train \
    experiment=combined_v4 \
    trainer.devices_per_node=4 \
    trainer.max_epochs=575 \
    trainer.n_examples_per_epoch=130000 \
    trainer.checkpoint_every_n_epochs=1 \
  2>&1 | tee /data/workspace/caiqingran/protein_design_v2/logs/rfd3_combined_v4/launch_$(date +%s).log
