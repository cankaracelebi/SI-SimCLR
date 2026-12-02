#!/usr/bin/env bash
# Controlled SI-SimCLR temperature sweep (Section A: RankMe temperature selection).
# Holds backbone, optimizer, batch size, epochs, and seed strictly identical across all tau.
#
# Usage (from repo root on any Linux GPU machine):
#   # Default: exact paper backbone (resnet18_cifar), Adam lr=1e-3, bs=64, 200 epochs
#   ./experiments/temperature_rankme/run_tau_sweep.sh
#
#   # Run headless in screen:
#   screen -dmS tau_sweep bash -c "./experiments/temperature_rankme/run_tau_sweep.sh 2>&1 | tee logs/tau_sweep.log"
#
#   # Custom overrides (e.g., faster standard resnet18 or custom tau list / python binary):
#   PY=/path/to/si-simclr/bin/python TAUS="0.05 0.1 0.2 0.5 1.0" BACKBONE=resnet18_cifar EPOCHS=200 \
#     ./experiments/temperature_rankme/run_tau_sweep.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-$(which python)}"
BACKBONE="${BACKBONE:-resnet18_cifar}"   # exact paper backbone; set to resnet18 for 14x faster standard stem
TAUS="${TAUS:-0.05 0.1 0.2 0.5 1.0}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-1e-3}"
OPTIMIZER="${OPTIMIZER:-adam}"           # paper uses Adam (wd=0, no warmup) for resnet18_cifar
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-0}"
SEED="${SEED:-42}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p logs

echo "============================================================"
echo "[$(date)] SI-SimCLR Temperature Sweep"
echo "  Python:     $PY"
echo "  Backbone:   $BACKBONE"
echo "  Taus:       $TAUS"
echo "  Epochs:     $EPOCHS | Batch size: $BATCH_SIZE | Seed: $SEED"
echo "  Optimizer:  $OPTIMIZER (lr=$LR, wd=$WEIGHT_DECAY, warmup=$WARMUP_EPOCHS)"
echo "============================================================"

# Verify Zenodo crops + annotations exist before starting
if [ ! -f "data/annotations_processed_crops.csv" ] || [ ! -d "data/processed_crops/images" ]; then
  echo "ERROR: Missing data/annotations_processed_crops.csv or data/processed_crops/images/"
  echo "Download from Zenodo record 19553134 (processed_crops.zip + annotations_processed_crops.csv) first."
  exit 1
fi

for TAU in $TAUS; do
  TAU_SLUG="${TAU//./p}"
  EXP_NAME="tau_sweep_${BACKBONE}_tau${TAU_SLUG}_s${SEED}"
  OUT_CSV="embeddings/SI_SimCLR_${EXP_NAME}.csv"

  if [ -f "$OUT_CSV" ]; then
    echo "[$(date)] Skipping tau=$TAU ($OUT_CSV already exists)"
    continue
  fi

  echo ""
  echo "[$(date)] === Training tau=$TAU -> $EXP_NAME ==="
  "$PY" experiments/si_simclr_backbones/train_si_simclr.py \
    --exp-name "$EXP_NAME" \
    --backbone "$BACKBONE" \
    --pairing adjacent_neighbors \
    --img-size 112 \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --optimizer "$OPTIMIZER" \
    --lr "$LR" \
    --weight-decay "$WEIGHT_DECAY" \
    --warmup-epochs "$WARMUP_EPOCHS" \
    --temperature "$TAU" \
    --seed "$SEED" \
    --num-workers "$NUM_WORKERS" \
    --resume
done

echo ""
echo "[$(date)] === Updating training loss plots ==="
"$PY" experiments/si_simclr_backbones/plot_training.py
echo "[$(date)] === TEMPERATURE SWEEP COMPLETE ==="
ls -lh embeddings/SI_SimCLR_tau_sweep_${BACKBONE}_*.csv
