
#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of feature ranking and selection across
# robustness scenarios.
# See the AI declaration in the report appendix.


set -e

# Project directories.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Locate the LightGBM executable unless explicitly provided.
if [[ -z "${LGBM:-}" ]]; then
    for candidate in \
        "$ROOT/Release/lightgbm.exe" \
        "$ROOT/lightgbm" \
        "$ROOT/lightgbm.exe"; do
        if [[ -x "$candidate" ]]; then
            LGBM="$candidate"
            break
        fi
    done
fi

# Locate Python in the existing project virtual environment.
if [[ -z "${PY:-}" ]]; then
    for candidate in \
        "$ROOT/.venv-run/Scripts/python.exe" \
        "$ROOT/.venv-run/bin/python"; do
        if [[ -x "$candidate" ]]; then
            PY="$candidate"
            break
        fi
    done
fi

# Validate and resolve executable paths before changing directories.
if [[ ! -x "${LGBM:-}" || ! -x "${PY:-}" ]]; then
    echo "LightGBM or Python executable not found."
    exit 1
fi

LGBM="$(cd "$(dirname "$LGBM")" && pwd)/$(basename "$LGBM")"
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"

DATASET="covtype"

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

# Allow testing one scenario and seed before running everything.
if [[ $# -eq 2 ]]; then
    SCENARIOS=("$1")
    SEEDS=("$2")
elif [[ $# -ne 0 ]]; then
    echo "Usage: bash $0 [scenario seed]"
    exit 1
fi

if [[ ! -x "$LGBM" || ! -x "$PY" ]]; then
    echo "LightGBM or Python executable not found."
    exit 1
fi

cd "$ROOT/experiments"

for scenario in "${SCENARIOS[@]}"; do
    for seed in "${SEEDS[@]}"; do

        echo
        echo "========================================"
        echo "Scenario: $scenario | Seed: $seed"
        echo "========================================"

        data_dir="data/book_baseline/covtype/robustness/$scenario/seed_$seed"
        model_dir="models/book_baseline/covtype/robustness/$scenario/seed_$seed/feature_ranking"

        model_path="$model_dir/reference.txt"
        log_path="$model_dir/reference.out"

        if [[ ! -s "$data_dir/$DATASET.train" ]]; then
            echo "Training dataset not found."
            exit 1
        fi

        mkdir -p "$model_dir"

        # Reuse a completed reference model.
        if [[ -s "$model_path" && -s "$log_path" ]] &&
           grep -Fq "Finished training" "$log_path"; then
            echo "Using existing reference model."
        else
            echo "Training reference model..."

            "$LGBM" \
                config=train.conf \
                objective=binary \
                metric=binary_logloss \
                train_data="$data_dir/$DATASET.train" \
                valid_data= \
                num_iterations=128 \
                max_depth=4 \
                learning_rate=0.1 \
                saved_feature_importance_type=1 \
                tinygbdt_penalty_feature=0 \
                tinygbdt_penalty_split=0 \
                tinygbdt_forestsize=0 \
                seed="$seed" \
                num_threads=8 \
                output_model="$model_path" \
                > "$log_path" 2>&1

            if [[ ! -s "$model_path" ]] ||
               ! grep -Fq "Finished training" "$log_path"; then
                echo "Reference model training failed: $log_path"
                exit 1
            fi
        fi

        # Select the top 8 and 32 features.
        "$PY" python/book_baseline/select_covertype_book_baseline_robustness_features.py \
            --scenario "$scenario" \
            --seed "$seed"

        echo "Completed: $scenario, seed $seed"

    done
done

echo
echo "Reference training and feature selection completed."
