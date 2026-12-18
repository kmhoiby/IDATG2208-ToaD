#!/bin/bash

# Run the experiments using five reproducible random seeds.
# Usage: ./run_seeds.sh <lightgbm_binary> <dataset> [start] [step]
# Example: ./run_seeds.sh ./lightgbm covtype -4 2

set -e

LGBM="$1"
DATASET="$2"
START="${3:--4}"
STEP="${4:-2}"

for SEED in 42 43 44 45 46; do
    echo "========================================"
    echo "Running $DATASET with seed $SEED"
    echo "========================================"

    bash ./run_task.sh "$LGBM" "$DATASET" "$START" "$STEP" "$SEED"
done

echo "All five seeds completed successfully."