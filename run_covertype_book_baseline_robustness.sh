#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of textbook-based baseline training and
# evaluation under robustness scenarios.
# See the AI declaration in the report appendix.


set -euo pipefail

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
MAX_TREES=256
PATIENCE=20
LEARNING_RATE=0.1

# Two representative book baseline configurations.
FEATURE_COUNTS=(8 32)
DEPTHS=(2 4)

# Accept one robustness scenario and seed.
if [[ $# -ne 2 ]]; then
    echo "Usage: bash $0 <scenario> <seed>"
    exit 1
fi

SCENARIO="$1"
SEED="$2"

# Verify executables.
if [[ ! -x "$LGBM" || ! -x "$PY" ]]; then
    echo "LightGBM or Python executable not found."
    exit 1
fi

# Keep all robustness models separate.
DATA_DIR="data/book_baseline/covtype/robustness/$SCENARIO/seed_$SEED"
MODEL_DIR="models/book_baseline/covtype/robustness/$SCENARIO/seed_$SEED"

cd "$ROOT/experiments"


# Parameters shared by all Book baseline models.
COMMON=(
    config=train.conf
    objective=binary
    metric=binary_logloss
    metric_freq=1
    tinygbdt_penalty_feature=0
    tinygbdt_penalty_split=0
    tinygbdt_forestsize=0
    seed="$SEED"
    num_threads=8
)

train_if_needed() {
    local model_path="$1"
    local log_path="$2"
    shift 2

    mkdir -p "$(dirname "$model_path")"

    # Reuse completed models.
    if [[ -s "$model_path" && -s "$log_path" ]] &&
       grep -Fq "Finished training" "$log_path"; then
        echo "Using existing model: $model_path"
        return 0
    fi

    echo "Training: $model_path"

    "$LGBM" \
        "${COMMON[@]}" \
        "$@" \
        output_model="$model_path" \
        > "$log_path" 2>&1

    # Verify successful training.
    if [[ ! -s "$model_path" ]] ||
       ! grep -Fq "Finished training" "$log_path"; then
        echo "Training failed: $log_path"
        exit 1
    fi

    echo "Training completed: $model_path"
}


# Train the two selected configurations.
for i in "${!FEATURE_COUNTS[@]}"; do

    n_features="${FEATURE_COUNTS[$i]}"
    depth="${DEPTHS[$i]}"

    subset_dir="$DATA_DIR/features_$n_features"
    validation_dir="$MODEL_DIR/validation"
    final_dir="$MODEL_DIR/final"

    mkdir -p "$validation_dir" "$final_dir"

    train_path="$subset_dir/$DATASET.train"
    valid_path="$subset_dir/$DATASET.valid"
    full_train_path="$subset_dir/$DATASET.full_train"

    name="lr-${LEARNING_RATE}-depth-${depth}-features-${n_features}"

    validation_model="$validation_dir/$name.txt"
    validation_log="$validation_dir/$name.out"
    validation_metadata="$validation_dir/$name.json"

    final_model="$final_dir/$name.txt"
    final_log="$final_dir/$name.out"

    # Verify that the datasets exist.
    for path in "$train_path" "$valid_path" "$full_train_path"; do
        if [[ ! -s "$path" ]]; then
            echo "Missing dataset: $path"
            exit 1
        fi
    done

    echo
    echo "Training $name | Scenario: $SCENARIO | Seed: $SEED"

    # Stage 1: train with early stopping.
    train_if_needed \
        "$validation_model" \
        "$validation_log" \
        train_data="$train_path" \
        valid_data="$valid_path" \
        num_iterations="$MAX_TREES" \
        max_depth="$depth" \
        learning_rate="$LEARNING_RATE" \
        early_stopping_round="$PATIENCE" \
        early_stopping_min_delta=0

    # Select the best iteration using validation log loss.
    "$PY" python/book_baseline/select_covertype_best_iteration.py \
        --model "$validation_model" \
        --log "$validation_log" \
        --valid "$valid_path" \
        --output "$validation_metadata"

    best_iteration="$(
        "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_iteration"])' \
        "$validation_metadata"
    )"

    if [[ ! "$best_iteration" =~ ^[0-9]+$ ]] ||
       (( best_iteration < 1 || best_iteration > MAX_TREES )); then
        echo "Invalid best iteration: $best_iteration"
        exit 1
    fi

    echo "Selected number of trees: $best_iteration"

    # Reuse a final model only when its tree count matches.
    if [[ -s "$final_model" ]] &&
       ! grep -Fxq "[num_iterations: $best_iteration]" "$final_model"; then
        echo "Existing final model has different parameters."
        exit 1
    fi

    # Stage 2: retrain on the full scenario-specific training data.
    train_if_needed \
        "$final_model" \
        "$final_log" \
        train_data="$full_train_path" \
        valid_data= \
        num_iterations="$best_iteration" \
        max_depth="$depth" \
        learning_rate="$LEARNING_RATE" \
        early_stopping_round=0

    echo "Completed: $name"

done

echo
echo "Book baseline robustness training completed."
