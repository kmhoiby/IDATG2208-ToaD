#!/usr/bin/env bash

# Reproduce the IDATG2208 ToaD portfolio experiments.
# Run from any working directory.

# AI assistance:
# ChatGPT assisted with the design, implementation, and
# validation of the unified experiment reproduction pipeline.
# See the report appendix for details.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SEEDS=(42 43 44 45 46)
DATASETS=(california_housing covtype)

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

DRY_RUN=0

export MPLBACKEND=Agg

# ---------------------------------------------------------------------------
# Environment setup
# ---------------------------------------------------------------------------

setup_python() {
    local base_python=""
    local venv="$ROOT/.venv-run"

    echo "Setting up the Python environment..."

    if [[ ! -d "$venv" ]]; then
        for candidate in python3 python py; do
            if command -v "$candidate" >/dev/null 2>&1 &&
                "$candidate" -c "import sys" >/dev/null 2>&1
            then
                base_python="$candidate"
                break
            fi
        done

        if [[ -z "$base_python" ]]; then
            echo "ERROR: No working Python installation found." >&2
            exit 1
        fi

        "$base_python" -m venv "$venv"
    fi

    if [[ -x "$venv/bin/python" ]]; then
        PY="$venv/bin/python"
    elif [[ -x "$venv/Scripts/python.exe" ]]; then
        PY="$venv/Scripts/python.exe"
    else
        echo "ERROR: No valid Python executable in $venv" >&2
        exit 1
    fi

    "$PY" --version

    "$PY" -m pip install \
        -r "$ROOT/experiments/python/requirements.txt"

    "$PY" -m pip check

    export PY

    echo "Python environment ready."
}

# ---------------------------------------------------------------------------
# LightGBM build
# ---------------------------------------------------------------------------

find_lightgbm() {
    local candidate

    for candidate in \
        "$ROOT/Release/lightgbm.exe" \
        "$ROOT/lightgbm" \
        "$ROOT/lightgbm.exe"
    do
        if [[ -f "$candidate" && -x "$candidate" ]]; then
            LGBM="$candidate"
            return 0
        fi
    done

    return 1
}

setup_lightgbm() {
    echo "Setting up LightGBM..."

    if find_lightgbm; then
        echo "Reusing existing LightGBM binary: $LGBM"
    else
        if ! command -v cmake >/dev/null 2>&1; then
            echo "ERROR: CMake is required to build LightGBM." >&2
            exit 1
        fi

        echo "Building the ToaD LightGBM fork..."

        case "$(uname -s)" in
            MINGW*|MSYS*|CYGWIN*)
                cmake -S "$ROOT" -B "$ROOT/build" \
                    -A x64 \
                    -DUSE_CUDA=OFF \
                    -DUSE_GPU=OFF \
                    -DUSE_DEBUG=OFF
                ;;
            *)
                cmake -S "$ROOT" -B "$ROOT/build" \
                    -DCMAKE_BUILD_TYPE=Release \
                    -DUSE_CUDA=OFF \
                    -DUSE_GPU=OFF \
                    -DUSE_DEBUG=OFF
                ;;
        esac

        cmake --build "$ROOT/build" \
            --config Release \
            --parallel 4

        if ! find_lightgbm; then
            echo "ERROR: LightGBM binary not found after building." >&2
            exit 1
        fi
    fi

    export LGBM

    echo "LightGBM ready: $LGBM"
}

# ---------------------------------------------------------------------------
# Experiment execution helpers
# ---------------------------------------------------------------------------

run_step() {
    printf '\n>>>'
    printf ' %q' "$@"
    printf '\n'

    if [[ "$DRY_RUN" -eq 0 ]]; then
        local started="$SECONDS"

        "$@"

        local elapsed=$((SECONDS - started))

        printf 'Step completed in %d seconds.\n' "$elapsed"
    fi
}

run_python() {
    run_step "$PY" "$@"
}

run_shell() {
    run_step bash "$@"
}

print_section() {
    printf '\n========================================\n'
    printf '%s\n' "$1"
    printf '========================================\n'
}

# ---------------------------------------------------------------------------
# Task E/D - Baseline reproduction
# ---------------------------------------------------------------------------

run_baseline_experiments() {
    print_section "Task E/D - Baseline reproduction"

    local dataset
    local seed

    for dataset in "${DATASETS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_shell run_task.sh \
                "$LGBM" "$dataset" -4 2 "$seed"
        done
    done
}

run_baseline_analysis() {
    print_section "Task E/D - Baseline analysis"

    local dataset

    for dataset in "${DATASETS[@]}"; do
        run_python \
            experiments/analysis/baseline/combine_results.py \
            "$dataset"
    done

    # California Housing
    run_python experiments/analysis/baseline/compare_penalties.py \
        california_housing

    run_python experiments/analysis/baseline/plot_rmse_memory.py
    run_python experiments/analysis/baseline/plot_compression_rmse.py
    run_python experiments/analysis/baseline/plot_housing_compact_representation.py

    # Covertype
    run_python experiments/analysis/baseline/compare_covertype_penalties.py
    run_python experiments/analysis/baseline/plot_accuracy_memory.py
    run_python experiments/analysis/baseline/plot_covertype_compact_representation.py
}

# ---------------------------------------------------------------------------
# Task D - Robustness experiments
# ---------------------------------------------------------------------------

run_robustness_experiments() {
    print_section "Task D - Robustness experiments"

    local dataset
    local seed
    local scenario
    local experiment
    local level

    for dataset in "${DATASETS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for scenario in "${SCENARIOS[@]}"; do

                # Split the scenario into experiment and level.
                experiment="${scenario%_*}"
                level="${scenario##*_}"

                run_shell run_robustness.sh \
                    "$LGBM" \
                    "$dataset" \
                    "$experiment" \
                    "$level" \
                    "$seed"
            done
        done
    done
}

# ---------------------------------------------------------------------------
# Task D - Robustness analysis
# ---------------------------------------------------------------------------

run_robustness_analysis() {
    print_section "Task D - Robustness analysis"

    # California Housing
    run_python experiments/analysis/robustness/combine_robustness_results.py
    run_python experiments/analysis/robustness/plot_robustness.py

    # Covertype
    run_python experiments/analysis/robustness/combine_covertype_robustness_results.py
    run_python experiments/analysis/robustness/plot_covertype_robustness.py
}

# ---------------------------------------------------------------------------
# Task C - Uncertainty and calibration
# ---------------------------------------------------------------------------

run_uncertainty_experiments() {
    print_section "Task C - Uncertainty and calibration"

    local seed

    for seed in "${SEEDS[@]}"; do
        run_shell run_uncertainty.sh \
            "$LGBM" california_housing "$seed"

        run_python \
            experiments/python/uncertainty/evaluate_uncertainty.py \
            --seed "$seed"
    done

    run_python \
        experiments/python/uncertainty/evaluate_calibration_covtype.py
}

# ---------------------------------------------------------------------------
# Task C - Uncertainty analysis
# ---------------------------------------------------------------------------

run_uncertainty_analysis() {
    print_section "Task C - Uncertainty analysis"

    run_python experiments/analysis/uncertainty/combine_uncertainty_results.py
    run_python experiments/analysis/uncertainty/plot_uncertainty.py
    run_python experiments/analysis/uncertainty/plot_covertype_calibration.py
}

# ---------------------------------------------------------------------------
# Task C - Failure diagnosis
# ---------------------------------------------------------------------------

run_failure_diagnosis() {
    print_section "Task C - Failure diagnosis"

    # California Housing
    run_python experiments/analysis/failure_diagnosis/analyze_feature_concentration.py
    run_python experiments/analysis/failure_diagnosis/evaluate_feature_perturbation.py
    run_python experiments/analysis/failure_diagnosis/plot_failure_diagnosis.py

    # Covertype
    run_python experiments/analysis/failure_diagnosis/analyze_covertype_feature_concentration.py
    run_python experiments/analysis/failure_diagnosis/evaluate_covertype_feature_perturbation.py
    run_python experiments/analysis/failure_diagnosis/plot_covertype_failure_diagnosis.py
}

# ---------------------------------------------------------------------------
# Task B - Feature-ranking reference models
# ---------------------------------------------------------------------------

train_feature_reference() {
    local dataset="$1"
    local seed="$2"
    local data_dir
    local model_dir
    local objective
    local metric

    case "$dataset" in
        california_housing)
            data_dir="data/book_baseline/seed_$seed"
            model_dir="models/book_baseline/seed_$seed/feature_ranking"
            objective="regression"
            metric="rmse"
            ;;
        covtype)
            data_dir="data/book_baseline/covtype/seed_$seed"
            model_dir="models/book_baseline/covtype/seed_$seed/feature_ranking"
            objective="binary"
            metric="binary_logloss"
            ;;
        *)
            echo "ERROR: Unsupported dataset: $dataset" >&2
            return 1
            ;;
    esac

    (
        cd "$ROOT/experiments"

        if [[ "$DRY_RUN" -eq 0 ]]; then
            mkdir -p "$model_dir"

            if [[ -s "$model_dir/reference.txt" ]] &&
                grep -Fq "Finished training" "$model_dir/reference.out"
            then
                echo "Skipping completed reference model: $dataset, seed $seed"
                exit 0
            fi

            rm -f "$model_dir/reference.txt"
        fi

        local args=(
            config=train.conf
            objective="$objective"
            metric="$metric"
            train_data="$data_dir/$dataset.train"
            valid_data=""
            num_iterations=128
            max_depth=4
            learning_rate=0.1
            early_stopping_round=0
            saved_feature_importance_type=1
            tinygbdt_penalty_feature=0
            tinygbdt_penalty_split=0
            tinygbdt_forestsize=0
            seed="$seed"
            num_threads=8
            output_model="$model_dir/reference.txt"
        )

        if [[ "$DRY_RUN" -eq 1 ]]; then
            run_step "$LGBM" "${args[@]}"
        else
            echo "Training reference model: $dataset, seed $seed"

            "$LGBM" "${args[@]}" \
                > "$model_dir/reference.out" 2>&1

            test -s "$model_dir/reference.txt"
            grep -Fq "Finished training" "$model_dir/reference.out"
        fi
    )
}

run_housing_book_baseline() {
    print_section "Task B - California Housing book baseline"

    local seed

    for seed in "${SEEDS[@]}"; do
        run_python \
            experiments/python/book_baseline/get_book_baseline_dataset.py \
            --dataset california_housing --seed "$seed"

        run_python \
            experiments/validation/book_baseline/verify_book_baseline_dataset.py \
            --seed "$seed"

        train_feature_reference california_housing "$seed"

        run_python \
            experiments/python/book_baseline/select_book_baseline_features.py \
            --seed "$seed"

        run_python \
            experiments/validation/book_baseline/verify_book_baseline_features.py \
            --seed "$seed"

        run_shell run_book_baseline.sh \
            "$LGBM" california_housing "$seed"

        run_python \
            experiments/python/book_baseline/evaluate_book_baseline.py \
            --seed "$seed"
    done
}

run_covertype_book_baseline() {
    print_section "Task B - Covertype book baseline"

    local seed

    for seed in "${SEEDS[@]}"; do
        run_python \
            experiments/python/book_baseline/get_covertype_book_baseline_dataset.py \
            --dataset covtype --seed "$seed"

        train_feature_reference covtype "$seed"

        run_python \
            experiments/python/book_baseline/select_covertype_book_baseline_features.py \
            --seed "$seed"

        run_shell run_covertype_book_baseline.sh \
            "$LGBM" covtype "$seed"

        run_python \
            experiments/python/book_baseline/evaluate_covertype_book_baseline.py \
            --seed "$seed"
    done
}

# ---------------------------------------------------------------------------
# Task B - California Housing book baseline robustness
# ---------------------------------------------------------------------------

run_housing_book_robustness() {
    print_section "Task B - California Housing book baseline robustness"

    local seed
    local scenario

    for seed in "${SEEDS[@]}"; do
        for scenario in "${SCENARIOS[@]}"; do
            run_python \
                experiments/python/book_baseline/get_book_baseline_robustness_dataset.py \
                --dataset california_housing \
                --scenario "$scenario" \
                --seed "$seed"

            run_python \
                experiments/validation/book_baseline/verify_book_baseline_robustness_dataset.py \
                --scenario "$scenario" \
                --seed "$seed"
        done
    done

    run_shell run_book_baseline_robustness_features.sh "$LGBM"

    run_shell run_book_baseline_robustness_all.sh "$LGBM"
}

# ---------------------------------------------------------------------------
# Task B - Covertype book baseline robustness
# ---------------------------------------------------------------------------

run_covertype_book_robustness() {
    print_section "Task B - Covertype book baseline robustness"

    local seed
    local scenario

    for seed in "${SEEDS[@]}"; do
        for scenario in "${SCENARIOS[@]}"; do
            run_python \
                experiments/python/book_baseline/get_covertype_book_baseline_robustness_dataset.py \
                --scenario "$scenario" \
                --seed "$seed"
        done
    done

    run_shell run_covertype_book_baseline_robustness_features.sh

    for seed in "${SEEDS[@]}"; do
        for scenario in "${SCENARIOS[@]}"; do
            run_shell run_covertype_book_baseline_robustness.sh \
                "$scenario" "$seed"
        done
    done

    run_python \
        experiments/python/book_baseline/evaluate_covertype_book_baseline_robustness.py
}

# ---------------------------------------------------------------------------
# Task B - Book baseline analysis
# ---------------------------------------------------------------------------

run_book_baseline_analysis() {
    print_section "Task B - Book baseline analysis"

    # California Housing
    run_python experiments/analysis/book_baseline/combine_book_baseline_results.py
    run_python experiments/analysis/book_baseline/compare_book_baseline.py
    run_python experiments/analysis/book_baseline/plot_book_baseline.py

    # Covertype
    run_python experiments/analysis/book_baseline/combine_covertype_book_baseline_results.py
    run_python experiments/analysis/book_baseline/plot_covertype_book_comparison.py
}

run_book_robustness_analysis() {
    print_section "Task B - Book baseline robustness analysis"

    # California Housing
    run_python experiments/analysis/book_baseline/analyze_book_baseline_robustness_features.py
    run_python experiments/analysis/book_baseline/combine_book_baseline_robustness_results.py
    run_python experiments/analysis/book_baseline/compare_book_baseline_robustness.py
    run_python experiments/analysis/book_baseline/plot_book_baseline_robustness.py

    # Covertype
    run_python experiments/python/book_baseline/compare_covertype_book_robustness.py
}

# ---------------------------------------------------------------------------
# Task A - Probability calibration
# ---------------------------------------------------------------------------

run_task_a_calibration() {
    print_section "Task A - Covertype probability calibration"

    run_python \
        experiments/python/uncertainty/calibrate_covertype_task_a.py
}

run_task_a_calibration_analysis() {
    print_section "Task A - Calibration analysis"

    run_python experiments/analysis/uncertainty/plot_task_a_calibration.py
}

# ---------------------------------------------------------------------------
# Task A - Pareto fronts and penalty ablation
# ---------------------------------------------------------------------------

run_pareto_ablation_analysis() {
    print_section "Task A - Pareto fronts and penalty ablation"

    local dataset

    for dataset in "${DATASETS[@]}"; do
        run_python \
            experiments/analysis/pareto_ablation/analyze_pareto.py \
            "$dataset"

        run_python \
            experiments/analysis/pareto_ablation/plot_pareto.py \
            "$dataset"

        run_python \
            experiments/analysis/pareto_ablation/analyze_ablation.py \
            "$dataset"

        run_python \
            experiments/analysis/pareto_ablation/plot_ablation.py \
            "$dataset"
    done
}

# ---------------------------------------------------------------------------
# Analysis-only pipeline
# ---------------------------------------------------------------------------

run_analysis_pipeline() {
    print_section "Analysis-only pipeline"

    # Task E/D
    run_baseline_analysis

    # Task D
    run_robustness_analysis

    # Task C
    run_uncertainty_analysis
    run_failure_diagnosis

    # Task B
    run_book_baseline_analysis
    run_book_robustness_analysis

    # Task A
    run_task_a_calibration_analysis
    run_pareto_ablation_analysis
}

# ---------------------------------------------------------------------------
# Isolated smoke test
# ---------------------------------------------------------------------------

train_smoke_model() {
    local dataset="$1"
    local objective="$2"
    local metric="$3"
    local model_file="$4"
    local log_file="$5"
    local forest_size="$6"
    local feature_penalty="$7"
    local threshold_penalty="$8"

    echo "Training smoke model: $model_file"

    if "$LGBM" \
        config=train.conf \
        objective="$objective" \
        metric="$metric" \
        train_data="data/seed_42/$dataset.train" \
        valid_data="data/seed_42/$dataset.test" \
        num_trees=16 \
        max_depth=2 \
        learning_rate=0.1 \
        seed=42 \
        num_threads=8 \
        tinygbdt_forestsize="$forest_size" \
        tinygbdt_penalty_feature="$feature_penalty" \
        tinygbdt_penalty_split="$threshold_penalty" \
        output_model="$model_file" \
        > "$log_file" 2>&1 &&
        [[ -s "$model_file" ]] &&
        grep -Fq "Finished training" "$log_file"
    then
        echo "PASS: Model training completed."
    else
        echo "ERROR: Smoke model training failed." >&2
        echo "Check log: $log_file" >&2
        return 1
    fi
}

prepare_smoke_dataset() {
    local dataset="$1"
    local source_dir="$ROOT/experiments/data/seed_42"
    local target_dir="data/seed_42"

    mkdir -p "$target_dir"

    if [[ -s "$source_dir/$dataset.train" ]] &&
       [[ -s "$source_dir/$dataset.test" ]]; then

        echo "Copying existing dataset: $dataset"

        cp "$source_dir/$dataset.train" "$target_dir/"
        cp "$source_dir/$dataset.test" "$target_dir/"

    else
        echo "Generating smoke dataset: $dataset"

        run_python "$ROOT/experiments/python/get_dataset.py" \
            --directory data \
            --dataset "$dataset" \
            --seed 42
    fi

    test -s "$target_dir/$dataset.train"
    test -s "$target_dir/$dataset.test"

    echo "PASS: Smoke dataset is available."
}

validate_smoke_results() {
    local dataset="$1"

    "$PY" - "$dataset" <<'PYTHON'
import sys
from pathlib import Path

import numpy as np
import pandas as pd

dataset = sys.argv[1]
path = Path("results") / dataset / "results.csv"

df = pd.read_csv(path)

assert len(df) == 2, "Expected exactly two models"
assert df["model"].nunique() == 2, "Expected two model types"
assert df["seed"].eq(42).all(), "Unexpected seed"
assert df["max_trees"].eq(16).all(), "Unexpected tree limit"
assert df["max_depth"].eq(2).all(), "Unexpected depth"

assert np.isfinite(df["memory_bits"]).all()
assert df["memory_bits"].gt(0).all()

baseline = df[df["tinygbdt_forestsize"] == 0]
toad = df[df["tinygbdt_forestsize"] == 6400000]

assert len(baseline) == 1
assert len(toad) == 1

assert baseline["tinygbdt_penalty_feature"].eq(0).all()
assert baseline["tinygbdt_penalty_split"].eq(0).all()

assert toad["tinygbdt_penalty_feature"].eq(16).all()
assert toad["tinygbdt_penalty_split"].eq(0.25).all()

if dataset == "california_housing":
    assert np.isfinite(df["rmse"]).all()
    assert df["rmse"].ge(0).all()

    metrics = ["rmse", "r2"]

elif dataset == "covtype":
    for metric in ["accuracy", "roc_auc"]:
        assert np.isfinite(df[metric]).all()
        assert df[metric].between(0, 1).all()

    metrics = ["accuracy", "roc_auc"]

else:
    raise ValueError(f"Unsupported dataset: {dataset}")

print(df[["model", "memory_bits", *metrics]].to_string(index=False))
print(f"PASS: All smoke result checks for {dataset}.")
PYTHON
}

run_smoke_test() {
    print_section "Isolated smoke test"

    local smoke_dir
    smoke_dir="$(mktemp -d)"

    echo "Smoke test directory: $smoke_dir"

    (
        cd "$smoke_dir"

        cp "$ROOT/experiments/train.conf" .

        local dataset
        local objective
        local metric
        local baseline_file
        local toad_file

        for dataset in "${DATASETS[@]}"; do

            print_section "Smoke test - $dataset"

            prepare_smoke_dataset "$dataset"

            case "$dataset" in
                california_housing)
                    objective="regression"
                    metric="rmse"
                    ;;
                covtype)
                    objective="binary"
                    metric="auc"
                    ;;
            esac

            mkdir -p "models/$dataset"
            mkdir -p "models/$dataset-baseline"

            baseline_file="models/$dataset-baseline/data-$dataset-baseline-tree-16-depth-2.txt"

            toad_file="models/$dataset/data-${dataset}ms-6400000-fp-16.0-tp-0.25-tree-16-depth-2.txt"

            train_smoke_model \
                "$dataset" "$objective" "$metric" \
                "$baseline_file" "${baseline_file%.txt}.out" \
                0 0 0

            train_smoke_model \
                "$dataset" "$objective" "$metric" \
                "$toad_file" "${toad_file%.txt}.out" \
                6400000 16 0.25

            run_python \
                "$ROOT/experiments/python/evaluate_models.py" \
                "$dataset" \
                --project_dir . \
                --model_dir models \
                --result_dir results

            validate_smoke_results "$dataset"

        done
    )

    echo
    echo "PASS: Smoke test completed for both datasets."
    echo "Smoke artifacts retained in: $smoke_dir"
}

# ---------------------------------------------------------------------------
# Command-line help
# ---------------------------------------------------------------------------

print_usage() {
    cat <<'EOF'
Usage: bash run_all.sh [OPTION]

Reproduce the IDATG2208 Boosted Trees on a Diet experiments.

Options:
  --setup-only     Set up Python and build LightGBM.
  --dry-run        Print the full experiment pipeline without executing it.
  --smoke          Run a small isolated functional test.
  --analysis-only  Regenerate analyses from existing experiment artifacts.
  --help, -h       Show this help message.

Without options, the script runs the full experiment pipeline.

Datasets:
  California Housing
  Covertype

Fixed seeds:
  42, 43, 44, 45, 46

Notes:
  Full reproduction is computationally expensive.
  Analysis-only mode requires existing datasets, models and results.
  Completed model files may be reused by the experiment scripts.
EOF
}

# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

main() {
    local mode="${1:---full}"

    if [[ $# -gt 1 ]]; then
        print_usage >&2
        exit 1
    fi

    case "$mode" in
        --help|-h)
            print_usage
            return 0
            ;;
        --full|--setup-only|--dry-run|--smoke|--analysis-only)
            ;;
        *)
            echo "ERROR: Unknown execution mode: $mode" >&2
            print_usage >&2
            exit 1
            ;;
    esac

    print_section "IDATG2208 - Boosted Trees on a Diet"

    echo "Repository: $ROOT"
    echo "Datasets: ${DATASETS[*]}"
    echo "Seeds: ${SEEDS[*]}"
    echo "Execution mode: $mode"

    case "$mode" in
        --dry-run)
            DRY_RUN=1

            # Use placeholders without installing or building anything.
            PY="python"
            LGBM="lightgbm"

            run_full_pipeline

            echo "Dry run completed. No experiments were executed."
            ;;

        --setup-only)
            setup_python
            setup_lightgbm

            echo "Environment setup completed successfully."
            ;;

        --analysis-only)
            setup_python
            run_analysis_pipeline

            echo "Analysis pipeline completed successfully."
            ;;

        --smoke)
            setup_python
            setup_lightgbm
            run_smoke_test
            ;;

        --full)
            setup_python
            setup_lightgbm
            run_full_pipeline

            echo "Full experiment pipeline completed successfully."
            ;;
    esac
}

# ---------------------------------------------------------------------------
# Full experiment pipeline
# ---------------------------------------------------------------------------

run_full_pipeline() {
    # Task E/D
    run_baseline_experiments
    run_baseline_analysis

    # Task D
    run_robustness_experiments
    run_robustness_analysis

    # Task C
    run_uncertainty_experiments
    run_uncertainty_analysis
    run_failure_diagnosis

    # Task B
    run_housing_book_baseline
    run_covertype_book_baseline
    run_book_baseline_analysis

    run_housing_book_robustness
    run_covertype_book_robustness
    run_book_robustness_analysis

    # Task A
    run_task_a_calibration
    run_task_a_calibration_analysis
    run_pareto_ablation_analysis
}

# ---------------------------------------------------------------------------
# Execution logging
# ---------------------------------------------------------------------------

print_run_summary() {
    local status="$1"
    local elapsed=$((SECONDS - RUN_STARTED))

    echo
    print_section "Execution summary"

    echo "Finished: $(date -Iseconds)"
    echo "Exit code: $status"

    printf 'Elapsed time: %02d:%02d:%02d\n' \
        "$((elapsed / 3600))" \
        "$(((elapsed % 3600) / 60))" \
        "$((elapsed % 60))"

    echo "Elapsed seconds: $elapsed"

    if [[ "$status" -eq 0 ]]; then
        echo "Execution status: SUCCESS"
    else
        echo "Execution status: FAILED"
    fi

    echo "Log file: $RUN_LOG"
}


run_with_logging() {
    local mode="${1:---full}"
    local log_dir="$ROOT/experiments/results/run_logs"
    local timestamp

    timestamp="$(date +%Y%m%d_%H%M%S)"

    mkdir -p "$log_dir"

    RUN_LOG="$log_dir/${timestamp}_${mode#--}_$$.log"

    (
        RUN_STARTED="$SECONDS"

        trap 'print_run_summary "$?"' EXIT

        print_section "Execution metadata"

        echo "Started: $(date -Iseconds)"
        echo "Git commit: $(git rev-parse HEAD)"
        if [[ -z "$(git status --porcelain)" ]]; then
            echo "Git working tree: clean"
        else
            echo "Git working tree: dirty"
        fi
        echo "Execution mode: $mode"
        echo "Seeds: ${SEEDS[*]}"
        echo "Operating system: $(uname -s)"
        echo "Training device: CPU"
        echo "Configured training threads: 8"

        main "$@"

    ) 2>&1 | tee "$RUN_LOG"
}

# Keep informational commands free of logging side effects.
case "${1:---full}" in
    --help|-h|--dry-run)
        main "$@"
        ;;
    --full|--setup-only|--smoke|--analysis-only)
        run_with_logging "$@"
        ;;
    *)
        main "$@"
        ;;
esac
