#!/usr/bin/env bash
# Controlled ConvNeXt-Pico SI-SimCLR temperature sweep (exact match to convnext_pico_scratch).
# Runs up to MAX_PARALLEL temperatures concurrently on the same GPU, then runs RankMe selection.
#
# Usage:
#   # Default (4 parallel jobs — ideal for 96GB RTX 6000 Pro):
#   nohup ./experiments/temperature_sweep/run_convnext_tau_sweep.sh > logs/tau_sweep_convnext.log 2>&1 &
#
#   # Custom parallelism / workers / python:
#   MAX_PARALLEL=4 NUM_WORKERS=4 PY=$(which python) \
#     nohup ./experiments/temperature_sweep/run_convnext_tau_sweep.sh > logs/tau_sweep_convnext.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${PY:-}" ]; then
  if [ -x "/home/can/miniconda3/envs/si-simclr/bin/python" ]; then
    PY="/home/can/miniconda3/envs/si-simclr/bin/python"
  else
    PY="$(command -v python3 || command -v python)"
  fi
fi

TAUS="${TAUS:-0.05 0.2 0.5 1.0}"
SEED="${SEED:-42}"
MAX_PARALLEL="${MAX_PARALLEL:-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"

mkdir -p logs

# Reuse already-trained tau=0.1 ConvNeXt-Pico embeddings if present
if [ -f "embeddings/SI_SimCLR_convnext_pico_scratch.csv" ] && [ ! -e "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s${SEED}.csv" ]; then
  ln -s SI_SimCLR_convnext_pico_scratch.csv "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau0p1_s${SEED}.csv"
fi

echo "[$(date)] Starting ConvNeXt-Pico tau sweep (TAUS='$TAUS', MAX_PARALLEL=$MAX_PARALLEL, NUM_WORKERS=$NUM_WORKERS, PY=$PY)"

pids=()
for TAU in $TAUS; do
  SLUG="${TAU//./p}"
  EXP="tau_sweep_convnext_pico_tau${SLUG}_s${SEED}"
  OUT="embeddings/SI_SimCLR_${EXP}.csv"
  LOG="logs/${EXP}.log"

  if [ -f "$OUT" ]; then
    echo "[$(date)] Skipping tau=$TAU ($OUT already exists)"
    continue
  fi

  # Throttle to MAX_PARALLEL concurrent jobs
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
    sleep 5
  done

  echo "[$(date)] Launching tau=$TAU -> $EXP (log: $LOG)"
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
    --num-workers "$NUM_WORKERS" \
    --resume > "$LOG" 2>&1 &
  pids+=($!)
done

# Wait for all launched jobs and fail if any failed
fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done
if [ "$fail" -ne 0 ]; then
  echo "[$(date)] ERROR: One or more tau runs failed. Check logs/tau_sweep_convnext_pico_*.log"
  exit 1
fi

echo "[$(date)] === Running RankMe selection for ConvNeXt-Pico ==="
"$PY" experiments/temperature_sweep/select_tau_rankme.py \
  --pattern "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau*.csv" \
  --out-dir results/temperature_rankme/convnext_pico

echo "[$(date)] === ALL DONE ==="
