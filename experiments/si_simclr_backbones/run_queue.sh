#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="/home/can/miniconda3/envs/si-simclr/bin/python"
WAIT_PID="${1:-}"

mkdir -p logs

echo "[$(date)] Queue started in $REPO_ROOT"

if [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; then
  echo "[$(date)] Waiting for running LOBO LogReg process PID=$WAIT_PID to finish..."
  tail --pid="$WAIT_PID" -f /dev/null
  echo "[$(date)] PID=$WAIT_PID finished."
fi

# Wait for any stray batch_class.py processes just in case
while pgrep -f "batch_class.py" >/dev/null 2>&1; do
  PID_LEFT="$(pgrep -f "batch_class.py" | head -n 1)"
  echo "[$(date)] Waiting for batch_class.py PID=$PID_LEFT..."
  tail --pid="$PID_LEFT" -f /dev/null
done

# Safety net: if LogReg plots weren't generated yet and all 7 parts exist, merge + plot
LOGREG_DIR="results/analysis/batch_classification/logreg"
if [ ! -f "${LOGREG_DIR}/auc_lobo_boxplot.pdf" ] && [ "$(ls -1 ${LOGREG_DIR}/parts/results_*.csv 2>/dev/null | wc -l)" -eq 7 ]; then
  echo "[$(date)] Merging LogReg parts and generating plots..."
  "$PY" -c "
import glob, pandas as pd
files = sorted(glob.glob('${LOGREG_DIR}/parts/results_*.csv'))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df.to_csv('${LOGREG_DIR}/results_lobo_logreg.csv', index=False)
"
  "$PY" experiments/resnet50/batch_classification/batch_viz.py \
    --results "${LOGREG_DIR}/results_lobo_logreg.csv"
fi

echo "[$(date)] === Starting Run 1: convnext_pico_scratch (200 epochs) ==="
"$PY" experiments/si_simclr_backbones/train_si_simclr.py \
  --exp-name convnext_pico_scratch \
  --backbone convnext_pico \
  --small-stem \
  --img-size 112 \
  --batch-size 128 \
  --epochs 200 \
  --lr 1e-3 \
  --warmup-epochs 15 \
  --num-workers 4

echo "[$(date)] === Starting Run 2: vits_p8_scratch (200 epochs) ==="
"$PY" experiments/si_simclr_backbones/train_si_simclr.py \
  --exp-name vits_p8_scratch \
  --backbone vit_small_patch8_224 \
  --freeze-patch-proj \
  --img-size 112 \
  --batch-size 64 \
  --epochs 200 \
  --lr 3e-4 \
  --warmup-epochs 30 \
  --num-workers 4

echo "[$(date)] === ALL QUEUED TRAINING & EMBEDDING EXTRACTION COMPLETE ==="
