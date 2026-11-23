#!/bin/bash

# Use ./run_task.sh "../Release/lightgbm.exe" [california_housing|covtype] [start] [step]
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
COMMON="config=train.conf objective=$objective metric=$metric train_data=$data_dir/${dataset}.train valid_data=$data_dir/${dataset}.test seed=$seed"

echo "$dataset"
mkdir -p $model_dir/${dataset}
# Plain LightGBM baseline goes in its own folder so evaluate_models.py does not mix it with the ToaD runs
mkdir -p $model_dir/${dataset}-baseline

for tree in 16 32 64 128 256; do
    for depth in 2 4 8; do
        tp=0
        fp=0
        # Plain LightGBM (no ToaD penalties/forest size)
        if "$LGBM" $COMMON max_depth=$depth num_trees=$tree tinygbdt_forestsize=0 output_model=$model_dir/${dataset}-baseline/data-${dataset}-baseline-tree-${tree}-depth-${depth}.txt > $model_dir/${dataset}-baseline/data-${dataset}-baseline-tree-${tree}-depth-${depth}.out; then
            echo "Training baseline trees $tree depth $depth complete"
        else
            echo "Training baseline trees $tree depth $depth failed / not complete"
        fi
        # ToaD without penalties
        if "$LGBM" $COMMON tinygbdt_forestsize=$ms max_depth=$depth num_trees=$tree output_model=$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt > $model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out; then
            echo "Training model fp $fp tp $tp trees $tree depth $depth complete"
        else
            echo "Training model fp $fp tp $tp failed / not complete"
        fi
        for i in $(seq $start $step 4); do
            for j in $(seq $start $step 4); do
                fp=$("$BASE_PY" -c "print(float(2**$i))" )
                tp=$("$BASE_PY" -c "print(float(2**$j))" )
                if "$LGBM" $COMMON max_depth=$depth num_trees=$tree tinygbdt_forestsize=$ms tinygbdt_penalty_split=$tp tinygbdt_penalty_feature=$fp output_model=$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt > $model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out; then
                    echo "Training model fp $fp tp $tp trees $tree depth $depth complete"
                else
                    echo "Training model fp $fp tp $tp failed / not complete"
                fi
                if [ $i -eq $start ]; then
                    fp=0
                    "$LGBM" $COMMON max_depth=$depth num_trees=$tree tinygbdt_forestsize=$ms tinygbdt_penalty_split=$tp tinygbdt_penalty_feature=$fp output_model=$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt > $model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out;
                fi
                if [ $j -eq $start ]; then
                    tp=0
                    "$LGBM" $COMMON max_depth=$depth num_trees=$tree tinygbdt_forestsize=$ms tinygbdt_penalty_split=$tp tinygbdt_penalty_feature=$fp output_model=$model_dir/${dataset}/data-${dataset}ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.txt > $model_dir/${dataset}/data-${dataset}-ms-$ms-fp-$fp-tp-$tp-tree-${tree}-depth-${depth}.out;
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
"$PY" experiments/python/evaluate_models.py "$dataset" \
    --model_dir "models/seed_${seed}" \
    --result_dir "results/seed_${seed}" \
    || { echo "Evaluation failed"; exit 1; }

echo "Done! Check results in experiments/results/$dataset"