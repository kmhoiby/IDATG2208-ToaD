#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of feature selection, validation-based early
# stopping and final model training.
# See the AI declaration in the report appendix.


set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

LGBM="${1:-}"
DATASET="${2:-covtype}"
SEED="${3:-42}"

MAX_TREES=256
PATIENCE=20

# Validate command-line arguments.
if [[ -z "$LGBM" ]]; then
    echo "Usage: bash run_covertype_book_baseline.sh <lightgbm> <dataset> <seed> [learning_rate depth features]"
    exit 1
fi

if [[ "$DATASET" != "covtype" ]]; then
    echo "Unsupported dataset: $DATASET"
    exit 1
fi

case "$SEED" in
    42|43|44|45|46) ;;
    *)
        echo "Unsupported seed: $SEED"
        exit 1
        ;;
esac

# Define the default parameter grid.
LEARNING_RATES=(0.01 0.05 0.1)
DEPTHS=(2 4)
FEATURE_COUNTS=(8 16 32)

# Optionally restrict training to a single configuration.
if [[ $# -eq 6 ]]; then

    case "$4" in
        0.01|0.05|0.1) ;;
        *)
            echo "Unsupported learning rate: $4"
            exit 1
            ;;
    esac

    case "$5" in
        2|4) ;;
        *)
            echo "Unsupported maximum depth: $5"
            exit 1
            ;;
    esac

    case "$6" in
        8|16|32) ;;
        *)
            echo "Unsupported feature count: $6"
            exit 1
            ;;
    esac

    LEARNING_RATES=("$4")
    DEPTHS=("$5")
    FEATURE_COUNTS=("$6")

elif [[ $# -ne 3 ]]; then
    echo "Expected either three or six arguments"
    exit 1
fi

# Resolve the LightGBM executable before changing directories.
if [[ -f "$LGBM" ]]; then
    LGBM="$(cd "$(dirname "$LGBM")" && pwd)/$(basename "$LGBM")"

elif [[ -f "$ROOT/experiments/$LGBM" ]]; then
    LGBM="$(cd "$(dirname "$ROOT/experiments/$LGBM")" && pwd)/$(basename "$LGBM")"

else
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
    echo "Set up the project environment before running this script"
    exit 1
fi

cd "$ROOT/experiments"

DATA_DIR="data/book_baseline/covtype/seed_${SEED}"
MODEL_DIR="models/book_baseline/covtype/seed_${SEED}"

VALIDATION_DIR="$MODEL_DIR/validation"
FINAL_DIR="$MODEL_DIR/final"

mkdir -p "$VALIDATION_DIR" "$FINAL_DIR"

# Define parameters shared by all baseline models.
COMMON=(
    config=train.conf
    objective=binary
    metric=binary_logloss
    tinygbdt_penalty_feature=0
    tinygbdt_penalty_split=0
    tinygbdt_forestsize=0
    metric_freq=1
    seed="$SEED"
    num_threads=8
)

train_if_needed() {
    local model_path="$1"
    local log_path="$2"

    shift 2

    # Reuse successfully completed training runs.
    if [[ -s "$model_path" && -f "$log_path" ]] \
        && grep -Fq "Finished training" "$log_path"; then

        echo "Skipping completed model: $model_path"
        return 0
    fi

    # Remove incomplete model files before retraining.
    rm -f "$model_path"

    echo "Training: $model_path"

    "$LGBM" \
        "${COMMON[@]}" \
        "$@" \
        output_model="$model_path" \
        > "$log_path" 2>&1

    # Verify that training produced a complete model.
    if [[ ! -s "$model_path" ]] \
        || ! grep -Fq "Finished training" "$log_path"; then

        echo "Training failed: $model_path"
        echo "Inspect log: $log_path"
        exit 1
    fi

    echo "Training completed: $model_path"
}

# Train every requested configuration.
for n_features in "${FEATURE_COUNTS[@]}"; do

    SUBSET_DIR="$DATA_DIR/features_${n_features}"

    TRAIN_PATH="$SUBSET_DIR/$DATASET.train"
    VALID_PATH="$SUBSET_DIR/$DATASET.valid"
    FULL_TRAIN_PATH="$SUBSET_DIR/$DATASET.full_train"
    METADATA_PATH="$SUBSET_DIR/selected_features.json"

    # Verify that feature selection has been completed.
    for path in \
        "$TRAIN_PATH" \
        "$VALID_PATH" \
        "$FULL_TRAIN_PATH" \
        "$METADATA_PATH"
    do
        if [[ ! -s "$path" ]]; then
            echo "Required file not found: $path"
            exit 1
        fi
    done

    for depth in "${DEPTHS[@]}"; do
        for lr in "${LEARNING_RATES[@]}"; do

            NAME="lr-${lr}-depth-${depth}-features-${n_features}"

            VALIDATION_MODEL="$VALIDATION_DIR/$NAME.txt"
            VALIDATION_LOG="$VALIDATION_DIR/$NAME.out"
            VALIDATION_METADATA="$VALIDATION_DIR/$NAME.json"

            FINAL_MODEL="$FINAL_DIR/$NAME.txt"
            FINAL_LOG="$FINAL_DIR/$NAME.out"

            echo
            echo "Processing seed $SEED: $NAME"

            # Stage 1: train using the inner training and validation sets.
            train_if_needed \
                "$VALIDATION_MODEL" \
                "$VALIDATION_LOG" \
                train_data="$TRAIN_PATH" \
                valid_data="$VALID_PATH" \
                num_iterations="$MAX_TREES" \
                max_depth="$depth" \
                learning_rate="$lr" \
                early_stopping_round="$PATIENCE" \
                early_stopping_min_delta=0

            # Select the best retained validation iteration.
            "$PY" python/book_baseline/select_covertype_best_iteration.py \
                --model "$VALIDATION_MODEL" \
                --log "$VALIDATION_LOG" \
                --valid "$VALID_PATH" \
                --output "$VALIDATION_METADATA"

            # Read the selected number of trees from the metadata.
            BEST_ITERATION="$(
                "$PY" -c \
                    'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["best_iteration"])' \
                    "$VALIDATION_METADATA"
            )"

            # Validate the selected iteration.
            if [[ ! "$BEST_ITERATION" =~ ^[0-9]+$ ]] \
                || (( BEST_ITERATION < 1 || BEST_ITERATION > MAX_TREES )); then

                echo "Invalid best iteration: $BEST_ITERATION"
                exit 1
            fi

            echo "Selected number of trees: $BEST_ITERATION"

            # Invalidate a cached final model if its tree budget changed.
            if [[ -f "$FINAL_MODEL" ]] \
                && ! grep -Fxq "[num_iterations: $BEST_ITERATION]" "$FINAL_MODEL"; then

                echo "Final model tree budget changed; retraining"
                rm -f "$FINAL_MODEL" "$FINAL_LOG"
            fi

            # Stage 2: retrain on the complete training pool.
            train_if_needed \
                "$FINAL_MODEL" \
                "$FINAL_LOG" \
                train_data="$FULL_TRAIN_PATH" \
                valid_data="" \
                num_iterations="$BEST_ITERATION" \
                max_depth="$depth" \
                learning_rate="$lr" \
                early_stopping_round=0

            echo "Configuration completed: $NAME"

        done
    done
done

echo
echo "Book-based baseline training completed for seed $SEED"
