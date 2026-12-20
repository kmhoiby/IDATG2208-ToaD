#!/bin/bash
# AI assistance (ChatGPT):
# Assisted with cross-platform experiment execution, training automation and
# resuming completed runs.
# See the AI declaration in the report appendix.


# Usage: bash run_task.sh <lightgbm_binary> <dataset> [start] [step] [seed]
# Supported datasets: california_housing and covtype.
# Run from the repository root.

ROOT="$(pwd)"
dataset="$2"
seed="${5:-42}"

# ---------------------------------------------------------------------------
# Find the LightGBM binary (as given, relative to repo root, or relative to experiments/)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Find a working Python (python3 on Windows can be a Microsoft Store stub, so test it)
# ---------------------------------------------------------------------------
BASE_PY=""
for c in python3 python py; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c "import sys" >/dev/null 2>&1; then
        BASE_PY="$c"
        break
    fi
done
if [ -z "$BASE_PY" ]; then
    echo "No working Python found. Install Python 3 first."
    exit 1
fi
VENV="$ROOT/.venv-run"
if [ ! -d "$VENV" ]; then
    echo "Creating virtual environment (.venv-run)..."
    "$BASE_PY" -m venv "$VENV" || {
        echo "Could not create venv. On Ubuntu/WSL run: sudo apt install -y python3-venv python3-pip"
        exit 1
    }
fi

# Linux/Mac: bin/python, Windows: Scripts/python.exe
if [ -x "$VENV/bin/python" ]; then
    PY="$VENV/bin/python"
elif [ -x "$VENV/Scripts/python.exe" ]; then
    PY="$VENV/Scripts/python.exe"
else
    echo "No valid python executable in $VENV"
    exit 1
fi

"$PY" -m pip install -r experiments/python/requirements.txt || { echo "pip install failed"; exit 1; }
cd "$ROOT/experiments" || exit 1

# Local folders for Windows/local
model_dir="models/seed_${seed}"
mkdir -p "$model_dir"

data_dir="data/seed_${seed}"
# Prepare the selected dataset before training
"$PY" python/get_dataset.py \
    --directory "$ROOT/experiments/data" \
    --dataset "$dataset" \
    --seed "$seed" \
    || { echo "Dataset preparation failed"; exit 1; }

if [ -z "$3" ]; then
    start=-4
else
    start="$3"
fi

if [ -z "$4" ]; then
    step=2
else
    step="$4"
fi

# Use the same ToaD forest-size setting across all compressed configurations.
# A value of zero disables this setting for the plain LightGBM baseline.
ms=6400000
fp=0
tp=0

if [ "$dataset" = "california_housing" ]; then
    objective=regression
    metric=rmse
elif [ "$dataset" = "covtype" ]; then
    objective=binary
    metric=auc
else
    echo "Unknown dataset: $dataset"
    exit 1
fi

# Arguments shared by every training run
COMMON="config=train.conf objective=$objective metric=$metric train_data=$data_dir/${dataset}.train valid_data=$data_dir/${dataset}.test seed=$seed num_threads=8"


# Train a model only if it has not already completed successfully.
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

    # Remove incomplete output before retrying.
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


echo "$dataset"
mkdir -p $model_dir/${dataset}
# Plain LightGBM baseline goes in its own folder so evaluate_models.py does not mix it with the ToaD runs
mkdir -p $model_dir/${dataset}-baseline

for tree in 16 32 64 128 256; do
    for depth in 2 4 8; do
        tp=0
        fp=0
        # Plain LightGBM (no ToaD penalties/forest size)
        baseline_file="$model_dir/${dataset}-baseline/data-${dataset}-baseline-tree-${tree}-depth-${depth}.txt"
        baseline_log="${baseline_file%.txt}.out"

        if train_if_needed "$baseline_file" "$baseline_log" \
            $COMMON max_depth=$depth num_trees=$tree tinygbdt_forestsize=0 tinygbdt_penalty_feature=0 tinygbdt_penalty_split=0 output_model="$baseline_file"; then
            echo "Training baseline trees $tree depth $depth complete"
        else
            echo "Training baseline trees $tree depth $depth failed / not complete"
            exit 1
        fi


        # ToaD without penalties
        toad_file="$model_dir/${dataset}/data-${dataset}ms-$ms-fp-0-tp-0-tree-${tree}-depth-${depth}.txt"
        toad_log="$model_dir/${dataset}/data-${dataset}-ms-$ms-fp-0-tp-0-tree-${tree}-depth-${depth}.out"

        if train_if_needed "$toad_file" "$toad_log" \
            $COMMON tinygbdt_forestsize=$ms max_depth=$depth num_trees=$tree \
            tinygbdt_penalty_feature=0 tinygbdt_penalty_split=0 \
            output_model="$toad_file"; then
            echo "Training ToaD trees $tree depth $depth complete"
        else
            echo "Training ToaD trees $tree depth $depth failed"
            exit 1
        fi

        # Generate positive penalty values on a logarithmic scale.
        # The default exponents produce 0.0625, 0.25, 1, 4 and 16.
        # Zero-penalty configurations are trained separately.
        for i in $(seq $start $step 4); do
            for j in $(seq $start $step 4); do
                fp=$("$BASE_PY" -c "print(float(2**$i))" ) || exit 1
                tp=$("$BASE_PY" -c "print(float(2**$j))" ) || exit 1

                # ToaD with feature and split penalties
                toad_file="$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt"
                toad_log="$model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out"

                if train_if_needed "$toad_file" "$toad_log" \
                    $COMMON max_depth=$depth num_trees=$tree \
                    tinygbdt_forestsize=$ms \
                    tinygbdt_penalty_split=$tp \
                    tinygbdt_penalty_feature=$fp \
                    output_model="$toad_file"; then
                    echo "Training model fp $fp tp $tp trees $tree depth $depth complete"
                else
                    echo "Training model fp $fp tp $tp failed"
                    exit 1
                fi

                # Include threshold-only penalties once for each positive threshold penalty.
                if [ "$i" -eq "$start" ]; then
                    fp=0

                    toad_file="$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt"
                    toad_log="$model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out"

                    train_if_needed "$toad_file" "$toad_log" \
                        $COMMON max_depth=$depth num_trees=$tree \
                        tinygbdt_forestsize=$ms \
                        tinygbdt_penalty_split=$tp \
                        tinygbdt_penalty_feature=$fp \
                        output_model="$toad_file" || exit 1
                fi

                # Include feature-only penalties once for each positive feature penalty.
                # Restore fp because the preceding branch may have set it to zero.
              if [ "$j" -eq "$start" ]; then
                fp=$("$BASE_PY" -c "print(float(2**$i))") || exit 1
                tp=0

                    toad_file="$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt"
                    toad_log="$model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out"

                    train_if_needed "$toad_file" "$toad_log" \
                        $COMMON max_depth=$depth num_trees=$tree \
                        tinygbdt_forestsize=$ms \
                        tinygbdt_penalty_split=$tp \
                        tinygbdt_penalty_feature=$fp \
                        output_model="$toad_file" || exit 1
                fi

            done
        done
    done
done

echo "Training done! Starting evaluation"

# ---------------------------------------------------------------------------
# Evaluation: own venv inside the repo (.venv-run, add it to .gitignore)
# ---------------------------------------------------------------------------
cd "$ROOT" || exit 1



# Run from the repo root: evaluate_models.py defaults to --project_dir experiments
# Evaluate both ToaD and plain LightGBM models
"$PY" experiments/python/evaluate_models.py "$dataset" \
    --model_dir "models/seed_${seed}" \
    --result_dir "results/seed_${seed}" \
    || { echo "Evaluation failed"; exit 1; }

echo "Evaluation completed for seed $seed"
