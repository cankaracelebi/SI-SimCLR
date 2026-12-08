#!/usr/bin/env bash
# Controlled ConvNeXt-Pico SI-SimCLR temperature sweep (exact match to convnext_pico_scratch).
# Reuses existing tau=0.1 run via symlink and runs RankMe selection automatically at the end.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-/home/can/miniconda3/envs/si-simclr/bin/python}"
TAUS="${TAUS:-0.05 0.2 0.5 1.0}"
SEED="${SEED:-42}"

mkdir -p logs

# Reuse already-trained tau=0.1 ConvNeXt-Pico embeddings
if [ -f "embeddings/SI_SimCLR_convnext_pico_scratch.csv" ] && [ ! -e "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s${SEED}.csv" ]; then
  ln -s SI_SimCLR_convnext_pico_scratch.csv "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s${SEED}.csv"
fi

for TAU in $TAUS; do
  SLUG="${TAU//./p}"
  EXP="tau_sweep_convnext_pico_tau${SLUG}_s${SEED}"
  OUT="embeddings/SI_SimCLR_${EXP}.csv"

  if [ -f "$OUT" ]; then
    echo "[$(date)] Skipping tau=$TAU ($OUT already exists)"
    continue
  fi

  echo "[$(date)] === Training ConvNeXt-Pico tau=$TAU ($EXP) ==="
  "$PY" experiments/si_simclr_backbones/train_si_simclr.py \
    --exp-name "$EXP" \
    --backbone convnext_pico \
    --small-stem \
    --pairing adjacent_neighbors \
    --img-size 112 \
    --batch-size 128 \
    --epochs 200 \
    --optimizer adamw \
    --lr 1e-3 \
    --weight-decay 0.05 \
    --warmup-epochs 15 \
    --temperature "$TAU" \
    --seed "$SEED" \
    --num-workers 4 \
    --resume
done

echo "[$(date)] === Running RankMe selection for ConvNeXt-Pico ==="
"$PY" experiments/temperature_sweep/select_tau_rankme.py \
  --pattern "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau*.csv" \
  --out-dir results/temperature_rankme/convnext_pico

echo "[$(date)] === DONE ==="
