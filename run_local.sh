#!/bin/bash
set -e
LOGDIR="./logs"

# Baseline DDP (2 GPUs)
torchrun --nproc_per_node=2 train_mbv2_3par.py \
  --parallel data --epochs 5 --batch-size 128 --amp --sync-bn --channels-last \
  --samples-target 50000 --logdir $LOGDIR --run-name ddp_2gpu_quick

# Pipeline (2 GPUs, micro-batches=4)
python train_mbv2_3par.py --parallel pipeline --devices 0,1 \
  --pp-chunks 4 --epochs 5 --batch-size 256 --amp \
  --samples-target 50000 --logdir $LOGDIR --run-name pipe_2gpu_quick

# Model Parallel (2 GPUs, split at layer idx 14)
python train_mbv2_3par.py --parallel model --devices 0,1 \
  --mp-split 14 --epochs 5 --batch-size 256 --amp \
  --samples-target 50000 --logdir $LOGDIR --run-name model_2gpu_quick
