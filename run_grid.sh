#!/bin/bash
# Grid for Pipeline Parallel on 2 GPUs:
#   - balance ∈ {13,9 ; 12,10 ; 11,11}
#   - pp-chunks ∈ {2,4,8}
# Baseline (1GPU) will be run first if not present.
# Logs -> ./logs/<run_name>

set -euo pipefail

LOGDIR="./logs"
DATA="./data"
BASELINE_RUN="baseline_1gpu_bs256"

mkdir -p "$LOGDIR"

# --- sanity check for offline CIFAR-10 ---
if [ ! -d "$DATA/cifar-10-batches-py" ]; then
  echo "[ERROR] CIFAR-10 not found at $DATA/cifar-10-batches-py"
  echo "        请先把 cifar-10-python.tar.gz 解压到 $DATA （保持目录名为 cifar-10-batches-py）。"
  exit 2
fi

# --- run baseline 1GPU once ---
if [ ! -f "$LOGDIR/$BASELINE_RUN/summary.json" ]; then
  echo "[INFO] Running baseline (1 GPU) ..."
  CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 train_mbv2_3par.py     --parallel data --data "$DATA" --epochs 30 --batch-size 256 --amp --channels-last     --samples-target 50000 --logdir "$LOGDIR" --run-name "$BASELINE_RUN"
else
  echo "[INFO] Baseline exists: $LOGDIR/$BASELINE_RUN/summary.json"
fi

# --- pipeline grid ---
declare -a BALANCES=("13,9" "12,10" "11,11")
declare -a CHUNKS=("2" "4" "8")

for bal in "${BALANCES[@]}"; do
  for c in "${CHUNKS[@]}"; do
    name="pipeline_2gpu_b$(echo $bal | tr ',' '-')_c${c}_bs256"
    if [ -f "$LOGDIR/$name/summary.json" ]; then
      echo "[SKIP] $name already finished."
      continue
    fi
    echo "[RUN ] $name  (balance=$bal, chunks=$c)"
    CUDA_VISIBLE_DEVICES=0,1 python train_mbv2_3par.py       --parallel pipeline --devices 0,1       --pp-balance "$bal" --pp-chunks "$c"       --data "$DATA" --epochs 30 --batch-size 256 --amp       --samples-target 50000 --logdir "$LOGDIR" --run-name "$name"
  done
done

# --- aggregate table (SE/Goodput computed vs baseline) ---
python analyze_logs.py --logs "$LOGDIR" --baseline-run "$BASELINE_RUN"
echo "[DONE] Comparison written to $LOGDIR/comparison.csv"
