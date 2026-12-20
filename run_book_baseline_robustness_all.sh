#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of robustness experiments across scenarios and
# seeds.
# See the AI declaration in the report appendix.


set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LGBM="${1:-./Release/lightgbm.exe}"

cd "$ROOT"

# Verify that the LightGBM executable exists.
if [[ ! -f "$LGBM" ]]; then
    echo "LightGBM executable not found: $LGBM"
    exit 1
fi

# Locate the existing Python virtual environment.
VENV="$ROOT/.venv-run"

if [[ -f "$VENV/bin/python" ]]; then
    PY="$VENV/bin/python"

elif [[ -f "$VENV/Scripts/python.exe" ]]; then
    PY="$VENV/Scripts/python.exe"

else
    echo "Python virtual environment not found: $VENV"
    exit 1
fi

DATASET="california_housing"

SEEDS=(42 43 44 45 46)

SCENARIOS=(
    noise_features_4
    noise_features_8
    noise_features_16
    label_noise_10
    label_noise_20
    training_subset_10
    training_subset_25
    training_subset_50
    distribution_shift_control
    distribution_shift_shift
)

TOTAL_RUNS=$((${#SEEDS[@]} * ${#SCENARIOS[@]}))
COMPLETED_RUNS=0

START_TIME=$SECONDS

# Train and evaluate both model depths for every scenario and seed.
for seed in "${SEEDS[@]}"; do

    for scenario in "${SCENARIOS[@]}"; do

        echo
        echo "=================================================="
        echo "Scenario: $scenario"
        echo "Seed: $seed"
        echo "Run: $((COMPLETED_RUNS + 1))/$TOTAL_RUNS"
        echo "=================================================="

        # Train validation and final models.
        bash "$ROOT/run_book_baseline_robustness.sh" \
            "$LGBM" \
            "$DATASET" \
            "$scenario" \
            "$seed"

        # Evaluate both final model configurations.
        "$PY" experiments/python/book_baseline/evaluate_book_baseline_robustness.py \
            --scenario "$scenario" \
            --seed "$seed"

        COMPLETED_RUNS=$((COMPLETED_RUNS + 1))

        echo
        echo "Completed runs: $COMPLETED_RUNS/$TOTAL_RUNS"
        echo "Elapsed time: $((SECONDS - START_TIME)) seconds"

    done
done

echo
echo "=================================================="
echo "All book-based robustness experiments completed"
echo "Completed runs: $COMPLETED_RUNS/$TOTAL_RUNS"
echo "Evaluated configurations: $((COMPLETED_RUNS * 2))"
echo "Total elapsed time: $((SECONDS - START_TIME)) seconds"
echo "=================================================="
