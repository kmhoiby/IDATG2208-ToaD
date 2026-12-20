#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of feature ranking and selection for robustness
# experiments.
# See the AI declaration in the report appendix.


set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BINARY="${1:-./Release/lightgbm.exe}"

# Resolve the LightGBM executable.
if [[ "$BINARY" != /* ]]; then
    BINARY="$ROOT/$BINARY"
fi

if [[ ! -f "$BINARY" ]]; then
    echo "LightGBM executable not found: $BINARY"
    exit 1
fi

# Locate the existing Python environment.
if [[ -x "$ROOT/.venv-run/bin/python" ]]; then
    PY="$ROOT/.venv-run/bin/python"
elif [[ -f "$ROOT/.venv-run/Scripts/python.exe" ]]; then
    PY="$ROOT/.venv-run/Scripts/python.exe"
else
    echo "Python environment not found"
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

cd "$ROOT/experiments"

for seed in "${SEEDS[@]}"; do

    for scenario in "${SCENARIOS[@]}"; do

        echo
        echo "Processing $scenario, seed $seed"

        data_dir="data/book_baseline/robustness/$scenario/seed_$seed"
        model_dir="models/book_baseline/robustness/$scenario/seed_$seed/feature_ranking"

        model_path="$model_dir/reference.txt"
        log_path="$model_dir/reference.out"

        mkdir -p "$model_dir"

        # Verify that the prepared training dataset exists.
        if [[ ! -s "$data_dir/$DATASET.train" ]]; then
            echo "Training dataset not found"
            exit 1
        fi

        # Reuse completed reference models.
        if [[ -s "$model_path" && -s "$log_path" ]] &&
            grep -Fq "Finished training" "$log_path"
        then
            echo "Skipping completed reference training"
        else

            rm -f "$model_path"

            echo "Training reference model"

            "$BINARY" \
                config=train.conf \
                objective=regression \
                metric=rmse \
                train_data="$data_dir/$DATASET.train" \
                valid_data="" \
                num_iterations=128 \
                max_depth=4 \
                learning_rate=0.1 \
                early_stopping_round=0 \
                saved_feature_importance_type=1 \
                tinygbdt_penalty_feature=0 \
                tinygbdt_penalty_split=0 \
                tinygbdt_forestsize=0 \
                seed="$seed" \
                num_threads=8 \
                output_model="$model_path" \
                > "$log_path" 2>&1

            if [[ ! -s "$model_path" ]] ||
                ! grep -Fq "Finished training" "$log_path"
            then
                echo "Reference training failed: $log_path"
                exit 1
            fi
        fi

        # Select the six highest-ranked features.
        "$PY" python/book_baseline/select_book_baseline_robustness_features.py \
            --scenario "$scenario" \
            --seed "$seed"

        # Independently validate the selected datasets.
        "$PY" validation/book_baseline/verify_book_baseline_robustness_features.py \
            --scenario "$scenario" \
            --seed "$seed"

    done
done

echo
echo "All 50 reference models and feature subsets validated"
