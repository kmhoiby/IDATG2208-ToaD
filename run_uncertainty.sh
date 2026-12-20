#!/usr/bin/env bash
# AI assistance (ChatGPT):
# Assisted with automation of quantile model training across experimental
# configurations.
# See the AI declaration in the report appendix.


set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Validate command-line arguments.
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: bash run_uncertainty.sh <lightgbm> <dataset> [seed]"
    exit 1
fi

LGBM="$1"
dataset="$2"
seed="${3:-42}"

if [ "$dataset" != "california_housing" ]; then
    echo "Error: Only California Housing is supported."
    exit 1
fi

case "$seed" in
    42|43|44|45|46) ;;
    *)
        echo "Error: Seed must be between 42 and 46."
        exit 1
        ;;
esac

# Resolve the LightGBM executable before changing directories.
if [ -f "$LGBM" ]; then
    LGBM="$(cd "$(dirname "$LGBM")" && pwd)/$(basename "$LGBM")"
elif [ -f "$ROOT/$LGBM" ]; then
    LGBM="$ROOT/$LGBM"
else
    echo "Error: LightGBM executable not found."
    exit 1
fi

cd "$ROOT/experiments"

# Define dataset and output directories.
data_dir="data/seed_${seed}"
model_dir="models/uncertainty/seed_${seed}"

train_data="$data_dir/${dataset}.train"
test_data="$data_dir/${dataset}.test"

# Reuse the original training and test splits.
if [ ! -s "$train_data" ] || [ ! -s "$test_data" ]; then
    echo "Error: Original dataset files are missing."
    echo "Run the original reproduction experiments first."
    exit 1
fi

mkdir -p "$model_dir/$dataset"
mkdir -p "$model_dir/${dataset}-baseline"

# Define shared training parameters.
COMMON=(
    config=train.conf
    objective=quantile
    metric=quantile
    train_data="$train_data"
    valid_data="$test_data"
    seed="$seed"
    num_threads=8
)

train_if_needed() {
    local model_path="$1"
    local log_path="$2"

    shift 2

    # Skip completed training runs.
    if [ -s "$model_path" ] &&
       [ -f "$log_path" ] &&
       grep -Fq "Finished training" "$log_path"; then
        echo "Skipping completed model: $model_path"
        return 0
    fi

    # Remove incomplete model files before retraining.
    rm -f "$model_path"

    echo "Training: $model_path"

    if ! "$LGBM" "${COMMON[@]}" "$@" \
        output_model="$model_path" > "$log_path" 2>&1; then
        echo "Error: Training failed."
        echo "See log: $log_path"
        return 1
    fi

    # Verify that training completed successfully.
    if [ ! -s "$model_path" ] ||
       ! grep -Fq "Finished training" "$log_path"; then
        echo "Error: Incomplete training run."
        echo "See log: $log_path"
        return 1
    fi
}

# Train all model sizes and quantiles.
for configuration in "32 2" "128 4" "256 8"; do
    read -r tree depth <<< "$configuration"

    for quantile in "0.05 q05" "0.50 q50" "0.95 q95"; do
        read -r alpha suffix <<< "$quantile"

        # Train the uncompressed baseline.
        output="$model_dir/${dataset}-baseline"
        output="$output/data-${dataset}-baseline"
        output="$output-tree-${tree}-depth-${depth}-${suffix}"

        train_if_needed "${output}.txt" "${output}.out" \
            alpha="$alpha" \
            num_iterations="$tree" \
            max_depth="$depth" \
            tinygbdt_forestsize=0 \
            tinygbdt_penalty_feature=0 \
            tinygbdt_penalty_split=0

        # Train all four ToaD penalty configurations.
        for penalties in "0 0" "16 0" "0 0.25" "16 0.25"; do
            read -r fp tp <<< "$penalties"

            ms=6400000

            output="$model_dir/$dataset"
            output="$output/data-${dataset}ms-${ms}"
            output="$output-fp-${fp}-tp-${tp}"
            output="$output-tree-${tree}-depth-${depth}-${suffix}"

            train_if_needed "${output}.txt" "${output}.out" \
                alpha="$alpha" \
                num_iterations="$tree" \
                max_depth="$depth" \
                tinygbdt_forestsize="$ms" \
                tinygbdt_penalty_feature="$fp" \
                tinygbdt_penalty_split="$tp"
        done
    done
done

echo "Uncertainty training completed for seed $seed."
