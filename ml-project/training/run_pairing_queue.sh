#!/usr/bin/env bash
set -euo pipefail

# Queue for ConvNeXt-Pico (tau=0.1) pairing/negative strategies + extra seeds.
# Run from repo root on GPU server:
#   bash ml-project/training/run_pairing_queue.sh
# Optional: run 2 jobs concurrently on RTX 6000 Pro (96 GB):
#   MAX_PARALLEL=2 bash ml-project/training/run_pairing_queue.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_DIR="logs/pairing_queue"
mkdir -p "$LOG_DIR"

# Fast path (same as the ConvNeXt tau sweep): crops cached in GPU VRAM + GPU augmentations, bf16 AMP,
# channels_last, torch.compile. Set FAST_ARGS="" to fall back to the DataLoader path.
FAST_ARGS="${FAST_ARGS---gpu-cache --channels-last --compile default --amp-dtype bf16 --skip-plot}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_sisimclr_cache}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

COMMON_ARGS="--backbone convnext_pico --small-stem --img-size 112 --batch-size ${BATCH_SIZE} --epochs ${EPOCHS} --lr 1e-3 --warmup-epochs 15 --temperature 0.1 --num-workers ${NUM_WORKERS} ${FAST_ARGS}"

# Format: "exp_name|extra_flags"
JOBS=(
  "convnext_pico_same_plate_tau0p1_s42|--pairing adjacent_neighbors --negatives same_plate --nnclr none --seed 42"
  "convnext_pico_nnclr_cross_plate_tau0p1_s42|--pairing adjacent_neighbors --negatives global --nnclr cross_plate --nnclr-weight 0.5 --nnclr-warmup 20 --seed 42"
  "convnext_pico_nnclr_cross_donor_tau0p1_s42|--pairing adjacent_neighbors --negatives global --nnclr cross_donor --nnclr-weight 0.5 --nnclr-warmup 20 --seed 42"
  "convnext_pico_same_well_tau0p1_s42|--pairing same_well --negatives global --nnclr none --seed 42"
  "convnext_pico_tau0p1_s43|--pairing adjacent_neighbors --negatives global --nnclr none --seed 43"
  "convnext_pico_tau0p1_s44|--pairing adjacent_neighbors --negatives global --nnclr none --seed 44"
)

run_one() {
  local exp_name="$1"
  local extra_flags="$2"
  local out_csv="embeddings/SI_SimCLR_${exp_name}.csv"
  local log_file="${LOG_DIR}/${exp_name}.log"

  if [ -f "$out_csv" ]; then
    echo "[$(date '+%H:%M:%S')] SKIP ${exp_name} (already exists: ${out_csv})"
    return 0
  fi

  echo "[$(date '+%H:%M:%S')] START ${exp_name} -> ${log_file}"
  # shellcheck disable=SC2086
  "$PYTHON" ml-project/training/train_si_simclr.py \
    --exp-name "$exp_name" \
    $COMMON_ARGS \
    $extra_flags \
    > "$log_file" 2>&1
  echo "[$(date '+%H:%M:%S')] DONE  ${exp_name}"
}

echo "=== Pairing & Multi-Seed Queue (${#JOBS[@]} jobs, MAX_PARALLEL=${MAX_PARALLEL}) ==="
running=0
pids=()
for entry in "${JOBS[@]}"; do
  exp_name="${entry%%|*}"
  extra_flags="${entry#*|}"
  run_one "$exp_name" "$extra_flags" &
  pids+=($!)
  running=$((running + 1))
  if [ "$running" -ge "$MAX_PARALLEL" ]; then
    wait -n
    running=$((running - 1))
  fi
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

echo "=== ALL DONE ==="
