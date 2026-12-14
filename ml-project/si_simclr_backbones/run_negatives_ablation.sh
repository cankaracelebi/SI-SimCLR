#!/usr/bin/env bash
# ConvNeXt-Pico SI-SimCLR: same-plate negatives vs. global negatives (tau fixed at 0.1, no sweep).
# Same settings as convnext_pico_scratch (seed 42, global negatives), which is reused as the first baseline seed.
# Runs the three jobs in parallel on one GPU. Usage, from the repo root:
#   nohup ./ml-project/si_simclr_backbones/run_negatives_ablation.sh > logs/negatives_ablation.log 2>&1 &
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
PY="${PY:-$(command -v python)}"
mkdir -p logs

COMMON=(--backbone convnext_pico --small-stem --img-size 112 --batch-size 128 --epochs 200
        --lr 1e-3 --warmup-epochs 15 --temperature 0.1 --resume)

run() {  # exp_name negatives seed
  "$PY" ml-project/si_simclr_backbones/train_si_simclr.py --exp-name "$1" --negatives "$2" --seed "$3" \
    "${COMMON[@]}" > "logs/$1.log" 2>&1
}

run convnext_pico_sameplate_s42 same_plate 42 &
run convnext_pico_sameplate_s43 same_plate 43 &
run convnext_pico_scratch_s43   global     43 &
wait
echo "done: embeddings/SI_SimCLR_convnext_pico_{sameplate_s42,sameplate_s43,scratch_s43}.csv"
