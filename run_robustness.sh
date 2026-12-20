
#!/bin/bash
# AI assistance (ChatGPT):
# Assisted with automation of robustness scenarios, model training and
# evaluation.
# See the AI declaration in the report appendix.


# Run from the repository root.
# Usage:
# bash run_robustness.sh <lightgbm_binary> <dataset> <experiment> <level> [seed]

set -e

ROOT="$(pwd)"
dataset="$2"
experiment="$3"
level="$4"
seed="${5:-42}"


# Validate the number of command-line arguments.
if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    echo "Usage: bash run_robustness.sh <lightgbm_binary> <dataset> <experiment> <level> [seed]"
    echo ""
    echo "Supported experiments and levels:"
    echo "  noise_features:  4, 8, 16"
    echo "  label_noise:     10, 20"
    echo "  training_subset: 10, 25, 50"
    echo ""
    echo "Supported seeds: 42, 43, 44, 45, 46"
    echo "  distribution_shift: control, shift"
    exit 1
fi


# Support both regression and binary classification datasets.
if [ "$dataset" != "california_housing" ] && [ "$dataset" != "covtype" ]; then
    echo "Unsupported dataset: $dataset"
    exit 1
fi



# Validate the experiment type and its supported levels.
case "$experiment" in

    noise_features)
        # Supported numbers of irrelevant features.
        if [[ "$level" != "4" && "$level" != "8" && "$level" != "16" ]]; then
            echo "Invalid noise feature level. Use 4, 8, or 16."
            exit 1
        fi
        ;;

    label_noise)
        # Supported percentages of corrupted training labels.
        if [[ "$level" != "10" && "$level" != "20" ]]; then
            echo "Invalid label noise level. Use 10 or 20."
            exit 1
        fi
        ;;

    training_subset)
        # Supported percentages of retained training samples.
        if [[ "$level" != "10" && "$level" != "25" && "$level" != "50" ]]; then
            echo "Invalid training subset level. Use 10, 25, or 50."
            exit 1
        fi
        ;;

    distribution_shift)
        if [[ "$level" != "control" && "$level" != "shift" ]]; then
            echo "Invalid distribution shift mode. Use control or shift."
            exit 1
        fi
        ;;

    *)
        # Reject unsupported robustness experiments.
        echo "Unsupported experiment: $experiment"
        exit 1
        ;;

esac



case "$seed" in
    42|43|44|45|46) ;;
    *)
        echo "Invalid seed: $seed"
        exit 1
        ;;
esac

scenario="${experiment}_${level}"

# Find the LightGBM binary.
LGBM=""
for cand in "$1" "$ROOT/$1" "$ROOT/experiments/$1"; do
    if [ -f "$cand" ]; then
        LGBM="$(cd "$(dirname "$cand")" && pwd)/$(basename "$cand")"
        break
    fi
done

if [ -z "$LGBM" ] && command -v "$1" >/dev/null 2>&1; then
    LGBM="$1"
fi

if [ -z "$LGBM" ]; then
    echo "Could not find the LightGBM binary: $1"
    exit 1
fi

# Find a working Python.
BASE_PY=""
for c in python3 python py; do
    if command -v "$c" >/dev/null 2>&1 &&
       "$c" -c "import sys" >/dev/null 2>&1; then
        BASE_PY="$c"
        break
    fi
done

if [ -z "$BASE_PY" ]; then
    echo "No working Python found."
    exit 1
fi

# Reuse the existing experiment environment.
VENV="$ROOT/.venv-run"

if [ ! -d "$VENV" ]; then
    "$BASE_PY" -m venv "$VENV"
fi

if [ -x "$VENV/bin/python" ]; then
    PY="$VENV/bin/python"
elif [ -x "$VENV/Scripts/python.exe" ]; then
    PY="$VENV/Scripts/python.exe"
else
    echo "No valid python executable in $VENV"
    exit 1
fi

"$PY" -m pip install -r experiments/python/requirements.txt

cd "$ROOT/experiments"



# Select the dataset generation argument for the experiment.
case "$experiment" in

    noise_features)
        # Interpret the level as the number of irrelevant features.
        level_arg="--n_noise"
        ;;

    label_noise)
        # Interpret the level as the percentage of corrupted labels.
        level_arg="--noise_pct"
        ;;

    training_subset)
        # Interpret the level as the percentage of retained samples.
        level_arg="--train_pct"
        ;;

    distribution_shift)
        level_arg="--shift_mode"
        ;;

esac


# Generate the robustness dataset using the selected experiment.
# The original seed-specific dataset remains unchanged.
"$PY" python/robustness/get_robustness_dataset.py \
    --directory "$ROOT/experiments/data" \
    --dataset "$dataset" \
    --experiment "$experiment" \
    "$level_arg" "$level" \
    --seed "$seed" || {
        echo "Robustness dataset preparation failed."
        exit 1
    }


# Separate directories for each scenario and seed.
data_dir="data/robustness/$scenario/seed_${seed}"
model_dir="models/robustness/$scenario/seed_${seed}"
result_dir="results/robustness/$scenario/seed_${seed}"

mkdir -p "$model_dir/${dataset}"
mkdir -p "$model_dir/${dataset}-baseline"

ms=6400000

# Select the training objective and metric for each dataset.
if [ "$dataset" = "covtype" ]; then
    objective=binary
    metric=binary_logloss
else
    objective=regression
    metric=rmse
fi


COMMON="config=train.conf objective=$objective metric=$metric train_data=$data_dir/${dataset}.train valid_data=$data_dir/${dataset}.test seed=$seed num_threads=8"

# Train only if the model has not already completed.
train_if_needed() {
    local model_file="$1"
    local log_file="$2"
    shift 2

    if [ -s "$model_file" ] &&
       [ -f "$log_file" ] &&
       grep -Fq "Finished training" "$log_file"; then
        echo "Skipping completed model: $model_file"
        return 0
    fi

    rm -f -- "$model_file"

    if "$LGBM" "$@" > "$log_file" 2>&1 &&
       [ -s "$model_file" ] &&
       grep -Fq "Finished training" "$log_file"; then
        echo "Training completed: $model_file"
        return 0
    fi

    echo "ERROR: Training failed: $model_file"
    echo "Check log: $log_file"
    return 1
}

echo "Dataset: $dataset"
echo "Scenario: $scenario"
echo "Seed: $seed"

# Selected model sizes: trees and depth.
for configuration in "32 2" "128 4" "256 8"; do

    read -r tree depth <<< "$configuration"

    # Plain LightGBM baseline.
    baseline_file="$model_dir/${dataset}-baseline/data-${dataset}-baseline-tree-${tree}-depth-${depth}.txt"
    baseline_log="${baseline_file%.txt}.out"

    train_if_needed "$baseline_file" "$baseline_log" \
        $COMMON \
        max_depth=$depth \
        num_trees=$tree \
        tinygbdt_forestsize=0 \
        tinygbdt_penalty_feature=0 \
        tinygbdt_penalty_split=0 \
        output_model="$baseline_file" || exit 1

    # ToaD configurations:
    # No penalties, feature only, threshold only, both.
    for penalties in "0 0" "16 0" "0 0.25" "16 0.25"; do

        read -r fp tp <<< "$penalties"

        toad_file="$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt"
        toad_log="${toad_file%.txt}.out"

        train_if_needed "$toad_file" "$toad_log" \
            $COMMON \
            max_depth=$depth \
            num_trees=$tree \
            tinygbdt_forestsize=$ms \
            tinygbdt_penalty_feature=$fp \
            tinygbdt_penalty_split=$tp \
            output_model="$toad_file" || exit 1

    done
done

echo "Training done! Starting evaluation"

cd "$ROOT"

"$PY" experiments/python/evaluate_models.py "$dataset" \
    --model_dir "$model_dir" \
    --result_dir "$result_dir" \
    || { echo "Evaluation failed"; exit 1; }

echo "Evaluation completed: $scenario, seed $seed"
