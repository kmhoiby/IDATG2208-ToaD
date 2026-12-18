# Instructions & explanations

## Implementation

To implement Boosted Trees on a Diet (ToaD), the authors made adaptations to the LightGBM framework. They included a new penalizer in the serial tree learner; see the `mrf_` pointer-enabled functions in `src/treelearner/serial_tree_learner.cpp` for details.

Moreover, they added various helper functionalities implemented in `src/treelearner/memory_restricted_forest.hpp`.

## Experiments

The `experiments` folder contains the scripts required to prepare datasets, train models, evaluate performance and analyse the memory-performance trade-off.

The experiments support two datasets:

- California Housing (regression)
- Covertype (binary classification)

Prerequisites for building the project can be found in the [LightGBM documentation](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html).

Depending on the system, training and evaluating all model configurations may take several hours or days.

### Unified reproduction entry point

From the repository root, with Bash, Git, Python, CMake and a supported C++ compiler installed:

```bash
bash run_all.sh
```

The default mode builds or reuses the CPU executable, creates or reuses `.venv-run`, installs the pinned direct dependencies in `experiments/python/requirements.txt`, and runs both datasets across seeds 42–46 through Tasks E–A.

| Mode | Purpose |
|---|---|
| `--full` | Full reproduction (default) |
| `--setup-only` | Prepare Python and the C++ executable |
| `--dry-run` | Print the planned experiment commands without executing them |
| `--smoke` | Train and evaluate two small models per dataset in a temporary directory |
| `--analysis-only` | Regenerate analyses using existing experiment artifacts |
| `--help` | Display usage |

The current dry run lists 427 commands. Analysis-only mode requires the relevant local datasets, models, logs and raw results; the retained aggregate CSVs alone are not sufficient for every analysis.

For individual commands below, use the project Python environment. On Windows Git Bash:

```bash
export PY="$PWD/.venv-run/Scripts/python.exe"
export LGBM="$PWD/Release/lightgbm.exe"
export MPLBACKEND=Agg
```

On Linux, use `.venv-run/bin/python` and the actual compiled executable path instead. Commands using `python` assume the environment is activated. All commands start at the repository root unless otherwise indicated.

Run logs and elapsed wall-clock times are recorded under `experiments/results/run_logs/`. See [COMPUTE_REPORT.md](../COMPUTE_REPORT.md) for hardware, software, compute usage and reproduction validation.

### Getting datasets

The `experiments/python/get_dataset.py` script downloads and prepares the datasets using an 80/20 training-test split.

Each seed uses a separate dataset directory. Dataset preparation is handled automatically by `run_task.sh`.

### Running experiments with a single seed

The unified automation script `run_task.sh` is located at the repository root. It handles virtual environment creation, dependency installation, dataset preparation, training and evaluation.

Run the following command from the repository root:

```bash
bash run_task.sh ./lightgbm california_housing
```

For Windows, using a Bash environment and a compiled Windows executable:

```bash
bash run_task.sh ./Release/lightgbm.exe california_housing
```

Adjust the binary path according to your build location.

The script accepts the following arguments:

```bash
bash run_task.sh <lightgbm_binary> <dataset> [start] [step] [seed]
```

The default values are:

| Parameter | Default |
|---|---|
| Start exponent | -4 |
| Exponent step | 2 |
| Random seed | 42 |
| Number of threads | 8 |

### Experimental grid

The default experimental grid contains the following configurations:

| Parameter | Values |
|---|---|
| Number of trees | 16, 32, 64, 128, 256 |
| Maximum depth | 2, 4, 8 |
| Feature penalty | 0, 0.0625, 0.25, 1, 4, 16 |
| Threshold penalty | 0, 0.0625, 0.25, 1, 4, 16 |

For each seed, the default grid contains:

- 15 standard LightGBM baseline configurations.
- 540 ToaD configurations, including configurations without penalties.
- 555 model configurations in total.

### Running experiments with five seeds

The `run_seeds.sh` script runs the experiments using seeds 42, 43, 44, 45 and 46.

For California Housing:

```bash
bash run_seeds.sh ./lightgbm california_housing
```

For Covertype:

```bash
bash run_seeds.sh ./lightgbm covtype
```

The default grid contains 2,775 model configurations per dataset across five seeds.

### Reuse of existing California Housing models

The existing California Housing models for seed 42 were reused from the initial Task E experiments. SHA-256 checks confirmed that the original and newly generated training and test datasets were identical.

The original models were trained with `num_threads=0` (automatic thread selection), whereas the integrated experiment pipeline uses `num_threads=8`.

Four configurations, covering both small and large LightGBM and ToaD models, were retrained with eight threads. All four produced identical test predictions, RMSE values, and estimated model memory consumption.

These checks support the reuse of the existing seed 42 models, although equivalence across all 555 configurations has not been established through retraining.

The original dataset files are retained because the reused model files reference their original paths.

### Resuming interrupted experiments

The training script checks whether a non-empty model file and a corresponding log containing the training completion message already exist.

Completed models are skipped, while incomplete models are retrained.

Existing models should only be reused when the dataset split, training configuration and implementation remain unchanged.

### Directory structure

Datasets, trained models and individual evaluation results are stored in separate seed-specific directories. Additional experiments use dedicated subdirectories.

The Python, validation and analysis scripts are organised by experiment type, while combined results and figures are organised by dataset and experiment type.

```text
experiments/
    data/
        seed_42/
            california_housing.train
            california_housing.test
        robustness/
        book_baseline/
    models/
        seed_42/
            california_housing/
            california_housing-baseline/
        robustness/
        uncertainty/
        book_baseline/
    results/
        seed_42/
            california_housing/
                results.csv
        robustness/
        uncertainty/
        book_baseline/
    python/
        get_dataset.py
        evaluate_models.py
        robustness/
        uncertainty/
        book_baseline/
    validation/
        robustness/
        uncertainty/
        book_baseline/
    analysis/
        baseline/
        robustness/
        uncertainty/
        failure_diagnosis/
        book_baseline/
        results/
            california_housing/
                baseline/
                robustness/
                uncertainty/
                failure_diagnosis/
                book_baseline/
        figures/
            california_housing/
                baseline/
                robustness/
                uncertainty/
                failure_diagnosis/
                book_baseline/
```

The directory tree illustrates the California Housing experiments and omits individual scripts and files for readability.

The original reproduction experiments use the same seed-specific structure for Covertype. Combined results are stored in the corresponding dataset-specific analysis directory.

### Evaluating existing models

Evaluation can also be performed independently of training.

```bash
python experiments/python/evaluate_models.py california_housing \
    --model_dir models/seed_42 \
    --result_dir results/seed_42
```

The evaluation script combines LightGBM and ToaD results into a single `results.csv` file for each dataset and seed.

It checks for incomplete training logs, invalid memory measurements and duplicate model configurations. Results are written to a temporary file before replacing the final CSV file.

### Evaluation metrics

The following performance metrics are used:

| Dataset | Metrics |
|---|---|
| California Housing | RMSE, MSE, R² |
| Covertype | Accuracy, ROC AUC |

Model memory is reported in bits.

The `lgb_bits` column contains the conventional model-size estimate, while `our_bits` contains the compact ToaD model-size estimate.

The `memory_bits` column contains the relevant memory estimate for each model type and is used when comparing the memory-performance trade-off.

These measurements represent estimated model storage requirements rather than measured runtime memory consumption.

### Combining results across seeds

After completing the default experimental grid for all five seeds, combine the results using:

```bash
python experiments/analysis/baseline/combine_results.py california_housing
```

For Covertype:

```bash
python experiments/analysis/baseline/combine_results.py covtype
```

The script verifies the expected seeds, model counts and parameter combinations before combining the results.

The combined CSV files are stored in
`experiments/analysis/results/<dataset>/baseline/`,
where `<dataset>` is either `california_housing` or `covtype`.

### Comparing penalties

To analyse the effect of feature and threshold penalties, run:

```bash
python experiments/analysis/baseline/compare_penalties.py california_housing
```

For Covertype:

```bash
python experiments/analysis/baseline/compare_covertype_penalties.py
```

ToaD models are compared with LightGBM baseline models using the same seed, number of trees and maximum depth.

The analysis reports:

- Compact model-size reduction.
- Conventional model-size reduction.
- Differences in dataset-specific performance metrics.
- Mean and standard deviation across five seeds.

Results are stored in dataset-specific penalty comparison CSV files. The legacy Covertype penalty comparison's `size_reduction_pct` uses conventional `lgb_bits` for both model families, rather than the compact ToaD estimate. Use `memory_bits` for cross-family compact-memory comparisons, including the Task A analysis.

The common combiner prefers integrated `results.csv` files and supports the older Covertype `last.csv` layout as a fallback.

### Plotting results

To generate a memory-performance scatter plot for California Housing:

```bash
python experiments/python/plot_results.py california_housing --seed 42
```

For Covertype:

```bash
python experiments/python/plot_results.py covtype --seed 42
```

The plots show RMSE or accuracy against estimated model memory in KiB using a logarithmic memory axis.

The generated figures are saved in the corresponding dataset and seed result directories.

## Robustness experiments

The California Housing robustness experiments investigate how standard LightGBM and ToaD respond to changes in data quality, training sample availability and geographical distribution.

All robustness experiments use five random seeds: 42, 43, 44, 45 and 46.

### Model configurations

Three model configurations are selected to represent different levels of model complexity.

| Configuration | Number of trees | Maximum depth |
|---|---:|---:|
| Small | 32 | 2 |
| Medium | 128 | 4 |
| Large | 256 | 8 |

Each configuration is evaluated using five model variants.

| Model variant | Feature penalty | Threshold penalty |
|---|---:|---:|
| LightGBM | 0 | 0 |
| ToaD (no penalties) | 0 | 0 |
| ToaD (FP only) | 16 | 0 |
| ToaD (TP only) | 0 | 0.25 |
| ToaD (FP + TP) | 16 | 0.25 |

The standard LightGBM baseline disables the memory-restricted forest. All ToaD configurations use a forest size parameter of 6,400,000.

The selected penalty values are informed by the initial reproduction experiments. They are not independently optimised for each robustness scenario.

### Robustness scenarios

| Experiment | Levels | Model configurations across five seeds |
|---|---|---:|
| Irrelevant noise features | 4, 8, 16 additional features | 225 |
| Label noise | 10%, 20% corrupted training targets | 150 |
| Reduced training data | 10%, 25%, 50% retained training samples | 225 |
| Geographical distribution shift | Matched control, geographical shift | 150 |
| **Total** | **10 scenarios** | **750** |

Each scenario contains 15 model configurations per seed.

#### Irrelevant noise features

Independent Gaussian noise features are appended to the original training and test features.

The additional features are sampled from a standard normal distribution with mean zero and standard deviation one.

Separate deterministic random number generators are used for the training and test sets. Noise feature sets are nested across the three levels.

The original features and target values remain unchanged.

This experiment investigates whether feature penalties reduce sensitivity to irrelevant input features.

#### Label noise

A randomly selected proportion of the training targets is corrupted by adding Gaussian noise.

The noise distribution has mean zero and a standard deviation equal to the population standard deviation of the original training targets.

The corrupted observations are selected without replacement. The 10% corruption set is contained within the 20% corruption set, with identical noise values for overlapping observations.

The original input features and test targets remain unchanged. Corrupted training targets are not clipped.

This experiment investigates sensitivity to noisy supervision.

#### Reduced training data

Random subsets containing 10%, 25% or 50% of the original training observations are generated.

Sampling is performed without replacement using a deterministic random permutation. The subsets are nested across the three levels, and the original relative observation order is preserved.

The original test set remains unchanged.

This experiment investigates model performance and estimated memory requirements when fewer training observations are available.

#### Geographical distribution shift

A latitude threshold of 36 degrees is used to separate northern and southern California Housing observations.

Two matched scenarios are constructed for each seed:

- **Matched control:** 7,000 observations sampled from the complete original training set.
- **Geographical shift:** 7,000 observations sampled exclusively from the northern part of the original training set (latitude greater than or equal to 36 degrees).

Both scenarios are evaluated on the same southern subset of the original test set (latitude below 36 degrees).

The training sample count is identical between the two scenarios. Sampling is performed without replacement, and the original training-test separation is preserved.

This design controls for differences in training sample count and test set composition when comparing the two scenarios.

Only one geographical shift direction is investigated.

### Running individual robustness experiments

The `run_robustness.sh` script is located at the repository root.

It handles dataset generation, model training and evaluation for a selected robustness scenario and seed.

The script accepts the following arguments:

```bash
bash run_robustness.sh <lightgbm_binary> <dataset> <experiment> <level> [seed]
```

The following examples use a compiled Windows executable and Git Bash. Adjust the binary path according to your build location.

**Irrelevant noise features:**

```bash
bash run_robustness.sh ./Release/lightgbm.exe california_housing noise_features 8 42
```

**Label noise:**

```bash
bash run_robustness.sh ./Release/lightgbm.exe california_housing label_noise 10 42
```

**Reduced training data:**

```bash
bash run_robustness.sh ./Release/lightgbm.exe california_housing training_subset 25 42
```

**Geographical matched control:**

```bash
bash run_robustness.sh ./Release/lightgbm.exe california_housing distribution_shift control 42
```

**Geographical distribution shift:**

```bash
bash run_robustness.sh ./Release/lightgbm.exe california_housing distribution_shift shift 42
```

### Running all robustness experiments

Run the following commands from the repository root to reproduce all 750 California Housing robustness model configurations.

```bash
# Stop execution if an experiment fails.
(
    set -e

    LGBM="./Release/lightgbm.exe"
    DATASET="california_housing"

    # Run irrelevant noise feature experiments.
    for level in 4 8 16; do
        for seed in 42 43 44 45 46; do
            bash run_robustness.sh "$LGBM" "$DATASET" \
                noise_features "$level" "$seed"
        done
    done

    # Run label noise experiments.
    for level in 10 20; do
        for seed in 42 43 44 45 46; do
            bash run_robustness.sh "$LGBM" "$DATASET" \
                label_noise "$level" "$seed"
        done
    done

    # Run reduced training data experiments.
    for level in 10 25 50; do
        for seed in 42 43 44 45 46; do
            bash run_robustness.sh "$LGBM" "$DATASET" \
                training_subset "$level" "$seed"
        done
    done

    # Run geographical distribution shift experiments.
    for mode in control shift; do
        for seed in 42 43 44 45 46; do
            bash run_robustness.sh "$LGBM" "$DATASET" \
                distribution_shift "$mode" "$seed"
        done
    done
)
```

Completed model training runs are skipped when valid model files and corresponding completed training logs already exist.

Existing models should only be reused when the dataset, training parameters and implementation remain unchanged.

### Robustness directory structure

Robustness datasets, trained models and evaluation results are stored separately from the original reproduction experiments.

```text
experiments/
    data/
        robustness/
            noise_features_8/
                seed_42/
                    california_housing.train
                    california_housing.test
    models/
        robustness/
            noise_features_8/
                seed_42/
                    california_housing/
                    california_housing-baseline/
    results/
        robustness/
            noise_features_8/
                seed_42/
                    california_housing/
                        results.csv
```

The same structure is used for the remaining scenarios and seeds.

### Combining robustness results

The original five-seed reproduction results must be combined before generating the combined robustness results.

```bash
# Combine the original reproduction results.
python experiments/analysis/baseline/combine_results.py california_housing

# Combine the robustness results.
python experiments/analysis/robustness/combine_robustness_results.py
```

The robustness analysis verifies the expected model configurations, seeds, result counts and numerical values.

The combined results are saved to:

`experiments/analysis/results/california_housing/robustness/california_housing_robustness_combined.csv`

The complete file contains 750 model results.

### Covertype robustness (Task D)

Covertype uses the same three model sizes, five variants, ten scenarios and five seeds (750 models). Label noise flips binary training labels rather than adding continuous target noise. Distribution shift uses wilderness areas: the shifted training set is drawn from area 1, and both matched models are evaluated on area 3, with 7,000 training observations in each condition. The other perturbations follow the shared robustness design.

To reproduce all scenarios, use the preceding loop with `DATASET="covtype"`. The dataset-specific files coexist in the same scenario and seed directories.

```bash
python experiments/analysis/baseline/combine_results.py covtype
python experiments/analysis/baseline/compare_covertype_penalties.py
python experiments/analysis/baseline/plot_accuracy_memory.py
python experiments/analysis/baseline/plot_covertype_compact_representation.py
python experiments/analysis/robustness/combine_covertype_robustness_results.py
python experiments/analysis/robustness/plot_covertype_robustness.py
```

The combined robustness results contain 750 rows and are stored in `experiments/analysis/results/covtype/robustness/covertype_robustness_combined.csv`. Classification comparisons use accuracy and ROC AUC.

### Robustness reference models

The irrelevant feature, label noise and reduced training data experiments are compared with their corresponding original clean models.

The geographical distribution shift experiment instead uses matched geographical control models.

Reference models are matched using the random seed, model type, number of trees, maximum depth, feature penalty, threshold penalty and forest size parameter.

The `reference_type` column distinguishes between:

- `original_clean`
- `matched_control`

The combined results contain absolute performance and memory measurements, together with absolute and relative differences from the corresponding reference models.

Relative changes are calculated separately for each matched model configuration and seed before aggregation.

### Generating California Housing figures

The following scripts generate figures from the combined experimental results.

```bash
# Plot the five-seed reproduction results.
python experiments/analysis/baseline/plot_rmse_memory.py

# Plot the penalty compression-performance trade-off.
python experiments/analysis/baseline/plot_compression_rmse.py

# Isolate the effect of the compact model representation.
python experiments/analysis/baseline/plot_housing_compact_representation.py

# Plot all robustness experiments.
python experiments/analysis/robustness/plot_robustness.py
```

The figures are saved in:

- `experiments/analysis/figures/california_housing/baseline/`
- `experiments/analysis/figures/california_housing/robustness/`

Both PNG and PDF versions are generated.

For each robustness experiment, three figures are produced:

- Relative RMSE change.
- Relative estimated model memory change.
- Absolute RMSE-memory trade-off.

The first three robustness experiments use line plots to illustrate changes across perturbation levels. The geographical distribution shift experiment uses grouped bar charts for the relative changes.

The memory-performance scatter plots use a logarithmic memory axis.

Error bars represent one standard deviation across five random seeds.

### Retained experimental results

The following combined California Housing result files are retained in the repository:

| File | Number of rows |
|---|---:|
| `california_housing_combined.csv` | 2,775 |
| `california_housing_penalty_comparison.csv` | 36 |
| `california_housing_robustness_combined.csv` | 750 |

These files allow the analysis and visualisation scripts to be executed without retraining the models.

The California Housing experiments contain 3,525 model configurations in total, including the original reproduction and robustness experiments.

### Validation and reproducibility

The generated robustness datasets were validated with respect to their expected dimensions, numerical values, sampling procedures and experiment-specific constraints.

Additional checks included:

- Preservation of original features and targets where required.
- Nested noise feature sets and training subsets.
- Deterministic label corruption.
- Sampling without replacement.
- Identical test sets for matched geographical scenarios.
- Identical training sample counts for matched geographical scenarios.
- SHA-256 checksum comparisons after dataset regeneration.
- Validation of expected model configurations and result counts.
- Verification of matched reference models.
- Verification of absolute and relative performance and memory differences.

The combined results were also checked to ensure that previously completed experimental results remained unchanged when additional robustness scenarios were included.

#### Running dataset validation

The dataset inspection and validation scripts are located in
`experiments/validation/robustness/`.

The scripts require the corresponding original and robustness datasets
to have been generated beforehand.

Run the following commands from the repository root using a Python
environment with the required dependencies installed.

```bash
# Inspect the geographical distribution across five seeds.
python experiments/validation/robustness/inspect_geographical_distribution.py

# Validate irrelevant noise features for seed 42.
python experiments/validation/robustness/verify_robustness.py

# Validate label noise for seed 42.
python experiments/validation/robustness/verify_label_noise.py

# Validate reduced training datasets for seed 42.
python experiments/validation/robustness/verify_training_subsets.py

# Validate geographical distribution shift across all five seeds.
for seed in 42 43 44 45 46; do
    python experiments/validation/robustness/verify_distribution_shift.py "$seed" || break
done
```

All validation scripts were successfully executed after being relocated
to the dedicated validation directory.

The noise feature, label noise and training subset validation scripts
currently use seed 42. The geographical distribution shift validation
supports all five experimental seeds.

### Methodological limitations

The robustness experiments evaluate three selected model configurations rather than the complete reproduction grid.

The feature and threshold penalty values were informed by the initial reproduction results, which limits the independence of subsequent comparisons.

The number of trees and maximum depth vary simultaneously between the selected model configurations. Their individual effects cannot therefore be isolated.

The geographical distribution shift experiment evaluates only one geographical separation and one shift direction.

The results are descriptive and based on five random seeds. Standard deviations describe observed variability rather than statistical significance.

Model memory measurements represent estimated model storage requirements, not measured runtime RAM consumption.

Selected experiments have been reproduced from a fresh local clone, but the complete pipeline has not been executed end to end in that clone. See the final reproduction validation section.

## Uncertainty Analysis – California Housing

### Experimental design

Predictive uncertainty is evaluated using quantile regression with three independently trained models:

- Lower quantile: alpha = 0.05.
- Median quantile: alpha = 0.50.
- Upper quantile: alpha = 0.95.

The lower and upper quantiles define a nominal 90% prediction interval.

The experiments reuse the original 80/20 training and test splits, five random seeds (42–46), three model configurations and five model variants defined in the robustness experiments.

All quantile models use the quantile objective and quantile evaluation metric.

The experimental grid consists of:

- 5 random seeds.
- 3 model configurations.
- 5 model variants.
- 3 quantiles.

This produces 225 trained quantile models and 75 evaluated prediction interval configurations.

### Running the uncertainty experiments

The original reproduction datasets and Python environment must be available before running these experiments.

Run the following commands from the repository root.

For a single seed:

```bash
bash run_uncertainty.sh ./Release/lightgbm.exe california_housing 42
"$PY" experiments/python/uncertainty/evaluate_uncertainty.py --seed 42
```

To train and evaluate all five seeds on Windows using Git Bash:

```bash
(
    set -e

    PY=".venv-run/Scripts/python.exe"
    LGBM="./Release/lightgbm.exe"

    for seed in 42 43 44 45 46; do
        bash run_uncertainty.sh "$LGBM" california_housing "$seed"

        "$PY" experiments/python/uncertainty/evaluate_uncertainty.py \
            --seed "$seed"
    done
)
```

On Linux, adjust the executable path and use
`.venv-run/bin/python` as the Python executable.

The remaining Python commands assume that the project virtual environment is activated. Alternatively, invoke its Python executable directly.

Completed training runs are skipped when the corresponding model files and completed training logs already exist. Existing models should only be reused when the datasets, parameters and implementation remain unchanged.

### Evaluation metrics

Prediction interval quality is evaluated using:

- Empirical coverage and absolute coverage error.
- Mean and median prediction interval width.
- Lower-tail and upper-tail probabilities.
- Pinball loss for each quantile.
- Median prediction RMSE and MAE.
- Bound crossing and quantile crossing rates.
- Estimated interval and total model memory.

Coverage is calculated as the proportion of test observations contained within the predicted lower and upper bounds.

Crossed interval bounds are counted as uncovered observations. Interval widths are calculated using non-crossed bounds. Quantile predictions are not reordered or corrected after prediction.

Interval memory is calculated as the sum of the lower and upper quantile model memory estimates. Total memory additionally includes the median quantile model.

### Combining and visualising uncertainty results

```bash
python experiments/analysis/uncertainty/combine_uncertainty_results.py
python experiments/analysis/uncertainty/plot_uncertainty.py
```

The combined results are saved to:

`experiments/analysis/results/california_housing/uncertainty/california_housing_uncertainty_combined.csv`

The file contains 75 evaluated prediction interval configurations.

The following figures are generated in PNG and PDF formats:

- `coverage_vs_model_size`
- `coverage_vs_interval_width`
- `coverage_vs_memory`
- `quantile_crossing`

Figures are stored in:

`experiments/analysis/figures/california_housing/uncertainty/`

Results are summarised using the mean and standard deviation across five seeds.

### Validation

The evaluation scripts verify model parameters, prediction dimensions, finite predictions, quantile losses, memory estimates and the completeness of the experimental grid.

Quantile leaf memory accounting can be checked using:

```bash
python experiments/validation/uncertainty/verify_quantile_leaf_memory.py
```

This diagnostic compares the logged leaf memory component against 32 bits per distinct saved leaf value.

All 180 ToaD quantile models matched the logged leaf memory component exactly.

The diagnostic results are saved to:

`experiments/analysis/results/california_housing/uncertainty/quantile_leaf_memory_diagnostic.csv`

Additional smoke test validation scripts are available in
`experiments/validation/uncertainty/`.
These require the separately generated smoke test models.

### Limitations

- Prediction intervals are estimated using independently trained quantile models, which can produce quantile crossings.
- Nominal 90% coverage does not guarantee empirical 90% coverage on unseen data.
- No post-hoc interval calibration or crossing correction is applied.
- Some penalised models terminate before reaching the requested maximum number of trees because no further valid splits are available.
- Memory values are representation estimates rather than measured runtime memory consumption.
- Leaf memory validation verifies one component of the ToaD memory estimate, not the complete compressed representation.
- The selected penalty configurations were partly informed by previous experimental results.

## Uncertainty Analysis – Covertype (Task C)

The classification uncertainty analysis evaluates the predicted probabilities of 75 existing clean models (five seeds, three sizes and five variants). Brier score, expected calibration error (ECE) and reliability diagrams assess probability quality without fitting a post-hoc calibrator. This is distinct from the Task A calibration experiment.

```bash
python experiments/python/uncertainty/evaluate_calibration_covtype.py
python experiments/analysis/uncertainty/plot_covertype_calibration.py
```

The retained outputs are `covtype_calibration_combined.csv` (75 model evaluations) and `covtype_reliability_bins.csv` (750 bin records) in `experiments/analysis/results/covtype/uncertainty/`. The evaluation requires the original test datasets and selected trained models.

## Failure Diagnosis – California Housing

### Experimental design

The failure diagnosis investigates whether feature and threshold penalisation increase structural concentration and sensitivity to feature noise.

The experiments reuse 75 existing regression models from the original five-seed reproduction experiments.

The same three model configurations and five model variants as in the robustness experiments are used.

No additional model training is required.

### Feature and threshold concentration

The saved tree structures are inspected to quantify feature usage and threshold reuse.

The analysis includes:

- Number of used features.
- Feature split frequencies and gain importance.
- Concentration of feature usage measured using the Herfindahl–Hirschman Index (HHI).
- Number of unique feature-threshold pairs.
- Threshold reuse rate.

HHI is calculated as the sum of squared feature split proportions. Higher values indicate that splits are concentrated among fewer features.

Threshold reuse is calculated as:

`1 - (number of unique feature-threshold pairs / total number of splits)`

Run the structural analysis from the repository root:

```bash
python experiments/analysis/failure_diagnosis/analyze_feature_concentration.py
```

The analysis generates:

| Output file | Rows |
|---|---:|
| `california_housing_feature_concentration.csv` | 75 |
| `california_housing_feature_importance.csv` | 600 |

Both files are stored in
`experiments/analysis/results/california_housing/failure_diagnosis/`.

### Controlled feature perturbation

For each seed and model configuration, the features with the highest and lowest gain importance are selected using the corresponding standard LightGBM model.

The unused LIBSVM feature column is excluded from feature selection. Features with zero gain importance remain eligible for selection as the least important feature.

Gaussian noise is added to one selected test feature at a time, using three noise levels:

- 0.1 times the training feature standard deviation.
- 0.5 times the training feature standard deviation.
- 1.0 times the training feature standard deviation.

The same random noise direction is reused across noise levels. All five model variants within each seed and model configuration receive identical perturbed test data.

The training data, target values and remaining test features are unchanged.

Each of the 75 regression models is evaluated under six perturbation conditions, producing 450 perturbation evaluations.

Sensitivity is measured using the relative RMSE change compared with the original clean test data:

`RMSE change (%) = 100 * (perturbed RMSE - clean RMSE) / clean RMSE`

Run the experiment using:

```bash
python experiments/analysis/failure_diagnosis/evaluate_feature_perturbation.py
```

The results are saved to:

`experiments/analysis/results/california_housing/failure_diagnosis/california_housing_feature_perturbation.csv`

### Visualising failure diagnosis results

```bash
python experiments/analysis/failure_diagnosis/plot_failure_diagnosis.py
```

The following figures are generated in PNG and PDF formats:

- `feature_concentration`
- `threshold_concentration`
- `feature_perturbation`

Figures are stored in:

`experiments/analysis/figures/california_housing/failure_diagnosis/`

Error bars represent the standard deviation across five seeds.

### Limitations

- Structural concentration does not necessarily imply increased prediction sensitivity.
- Only two selected features are perturbed per seed and model configuration.
- Feature importance is based on the standard LightGBM reference model.
- Synthetic Gaussian noise may produce unrealistic feature values.
- Perturbations are applied to individual features rather than combinations of correlated features.
- The number of trees and maximum depth vary jointly across model configurations.
- The experiments do not isolate sensitivity to individual split thresholds.
- The reported standard deviations are descriptive and do not establish statistical significance.

## Failure Diagnosis – Covertype (Task C)

The corresponding classification analysis inspects feature concentration, threshold reuse and controlled perturbations of high- and low-importance features using 75 existing models. The perturbation experiment produces 450 evaluations without additional training.

```bash
python experiments/analysis/failure_diagnosis/analyze_covertype_feature_concentration.py
python experiments/analysis/failure_diagnosis/evaluate_covertype_feature_perturbation.py
python experiments/analysis/failure_diagnosis/plot_covertype_failure_diagnosis.py
```

Results and figures are stored under the `covtype/failure_diagnosis/` analysis directories. The same general limitations concerning synthetic perturbations, feature importance and descriptive comparisons apply.

## Book-based compression baseline (Task B)

The California Housing book-based baseline investigates conventional gradient boosting techniques for reducing model complexity without using the ToaD-specific penalties or compact model representation.

The experiments use the same LightGBM fork, original dataset splits and five random seeds as the reproduction experiments.

The investigated techniques are:

- Shrinkage through reduced learning rates.
- Shallower decision trees.
- Gain-based feature selection.
- Validation-based early stopping and iteration selection.

### Training and validation split

The original training dataset is divided into an inner training set and a validation set using an 80/20 split.

| Dataset partition | Samples |
|---|---:|
| Inner training set | 13,209 |
| Validation set | 3,303 |
| Full original training set | 16,512 |
| Original test set | 4,128 |

The original test set remains unchanged and is not used for feature ranking or iteration selection.

The split is deterministic for each seed. Training and validation indices are saved to support independent verification.

### Feature selection

A separate standard LightGBM reference model is trained for each seed using only the inner training set.

| Parameter | Value |
|---|---|
| Number of trees | 128 |
| Maximum depth | 4 |
| Learning rate | 0.1 |
| Importance measure | Gain |
| Feature penalty | 0 |
| Threshold penalty | 0 |
| Forest memory constraint | Disabled |

Features are ranked by total split gain. The unused LIBSVM feature column is excluded from the ranking.

The four, six or eight highest-ranked features are retained. The selected feature subsets are applied consistently to the inner training, validation, full training and test datasets.

Feature rankings, selected feature indices, feature names and retained gain are saved as JSON metadata.

### Experimental grid

| Parameter | Values |
|---|---|
| Learning rate | 0.01, 0.05, 0.1 |
| Maximum depth | 2, 4 |
| Number of selected features | 4, 6, 8 |
| Maximum number of trees | 256 |
| Early stopping patience | 20 |
| Early stopping minimum delta | 0 |
| Random seeds | 42, 43, 44, 45, 46 |
| Number of threads | 8 |

The grid contains 18 configurations per seed and 90 configurations across five seeds.

All ToaD penalties and the forest memory constraint are disabled.

### Two-stage training procedure

Each configuration is trained in two stages:

1. Train on the inner training set using the validation set for early stopping and iteration selection.
2. Retrain on the full original training set using the selected feature subset and best validation iteration.

The best validation iteration is selected even when the early stopping patience is not exhausted before reaching the maximum number of trees.

The final model is evaluated on the original test set. Early stopping is disabled during final model refitting.

The complete clean book baseline experiment requires five feature-ranking models, 90 validation models and 90 final models, corresponding to 185 training runs.

### Evaluation and memory estimation

Final models are evaluated using RMSE, MSE and R².

Model memory is estimated using the same conventional LightGBM memory accounting as in the original reproduction experiments:

`128 * (number of leaves - 1) + 32 * number of leaves`

The memory estimates are summed across all trees in the final model.

Feature-ranking and validation models are not included in the final model memory estimate because they are not required for prediction after training.

The evaluation also records the selected validation iteration, actual number of trees, selected features, retained gain and whether early stopping was triggered.

### Running the clean book baseline experiments

The original California Housing datasets must first be generated for all five seeds. The Python environment and required dependencies must also be available.

The following commands are intended for Windows using Git Bash and should be executed from the repository root. On Linux, adjust the executable and Python environment paths accordingly.

#### Step 1 – Prepare training and validation datasets

```bash
(
    set -e

    PY=".venv-run/Scripts/python.exe"

    for seed in 42 43 44 45 46; do
        "$PY" experiments/python/book_baseline/get_book_baseline_dataset.py \
            --dataset california_housing \
            --seed "$seed"

        "$PY" experiments/validation/book_baseline/verify_book_baseline_dataset.py \
            --seed "$seed"
    done
)
```

The prepared datasets are stored in:

`experiments/data/book_baseline/seed_<seed>/`

#### Step 2 – Train feature-ranking reference models

```bash
(
    set -e

    cd experiments

    LGBM="../Release/lightgbm.exe"

    for seed in 42 43 44 45 46; do
        data_dir="data/book_baseline/seed_$seed"
        model_dir="models/book_baseline/seed_$seed/feature_ranking"

        mkdir -p "$model_dir"

        # Reuse completed reference models.
        if [[ -s "$model_dir/reference.txt" ]] &&
            grep -Fq "Finished training" "$model_dir/reference.out"
        then
            echo "Skipping completed reference model for seed $seed"
            continue
        fi

        # Train using only the inner training dataset.
        "$LGBM" \
            config=train.conf \
            objective=regression \
            metric=rmse \
            train_data="$data_dir/california_housing.train" \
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
            output_model="$model_dir/reference.txt" \
            > "$model_dir/reference.out" 2>&1

        # Verify successful training.
        test -s "$model_dir/reference.txt"
        grep -Fq "Finished training" "$model_dir/reference.out"
    done
)
```

#### Step 3 – Generate and validate feature subsets

```bash
(
    set -e

    PY=".venv-run/Scripts/python.exe"

    for seed in 42 43 44 45 46; do
        "$PY" experiments/python/book_baseline/select_book_baseline_features.py \
            --seed "$seed"

        "$PY" experiments/validation/book_baseline/verify_book_baseline_features.py \
            --seed "$seed"
    done
)
```

The feature subsets are stored in `features_4/`, `features_6/` and `features_8/` within each seed-specific book baseline dataset directory.

#### Step 4 – Train and evaluate the experimental grid

```bash
(
    set -e

    LGBM="./Release/lightgbm.exe"
    PY=".venv-run/Scripts/python.exe"

    for seed in 42 43 44 45 46; do
        bash run_book_baseline.sh \
            "$LGBM" california_housing "$seed"

        "$PY" experiments/python/book_baseline/evaluate_book_baseline.py \
            --seed "$seed"
    done
)
```

The training script supports resuming completed validation and final models.

Validation models, iteration-selection metadata, final models and training logs are stored in:

`experiments/models/book_baseline/seed_<seed>/`

Individual evaluation results are stored in:

`experiments/results/book_baseline/seed_<seed>/california_housing/results.csv`

### Combining and comparing book baseline results

The original five-seed reproduction results must be combined before comparing the book baseline against LightGBM and ToaD.

```bash
python experiments/analysis/baseline/combine_results.py california_housing

python experiments/analysis/book_baseline/combine_book_baseline_results.py

python experiments/analysis/book_baseline/compare_book_baseline.py
```

The analysis generates the following CSV files:

| Output file | Rows |
|---|---:|
| `california_housing_book_baseline_combined.csv` | 90 |
| `california_housing_book_baseline_comparison.csv` | 573 |

Both files are stored in:

`experiments/analysis/results/california_housing/book_baseline/`

The comparison includes the mean and standard deviation of performance and estimated model memory across five seeds.

Models are also compared under mean memory budgets of 16, 32, 64, 128, 256 and 512 KiB.

### Visualising book baseline results

```bash
python experiments/analysis/book_baseline/plot_book_baseline.py
```

The following figures are generated in PNG and PDF formats:

- `book_baseline_rmse_memory`
- `book_baseline_shrinkage`
- `book_baseline_feature_selection`

Figures are stored in:

`experiments/analysis/figures/california_housing/book_baseline/`

### Limitations

- The maximum number of trees is limited to 256. Smaller learning rates may require more boosting iterations.
- None of the 90 clean validation runs triggered early stopping, although the best validation iteration was below 256 for some configurations.
- Gain-based feature importance does not directly measure the predictive value of individual features.
- The original ToaD grid contains more configurations than the book baseline grid.
- Memory-budget comparisons use mean model memory across seeds and do not guarantee that every individual model satisfies the budget.
- The memory-performance comparison is retrospective and uses observed test performance rather than an independent validation-based model selection procedure.
- Model memory estimates exclude runtime overhead and feature preprocessing costs.
- Standard deviations across five seeds are descriptive and do not establish statistical significance.

## Book-based baseline robustness (Task B)

The robustness experiments investigate whether conventional gradient boosting techniques improve robustness while maintaining competitive model memory and predictive performance.

The experiments reuse the previously generated California Housing robustness datasets and the same five random seeds.

### Selected model configurations

Two book baseline configurations are selected using the mean validation RMSE from the clean book baseline experiments, choosing the best configuration within each investigated maximum depth.

| Parameter | Values |
|---|---|
| Learning rate | 0.1 |
| Maximum depth | 2, 4 |
| Number of selected features | 6 |
| Maximum number of trees | 256 |
| Early stopping patience | 20 |
| Early stopping minimum delta | 0 |
| Random seeds | 42, 43, 44, 45, 46 |

All ToaD penalties and the forest memory constraint are disabled.

### Robustness scenarios

| Experiment | Conditions |
|---|---|
| Irrelevant noise features | 4, 8, 16 additional features |
| Training label noise | 10%, 20% |
| Reduced training datasets | 10%, 25%, 50% |
| Geographical distribution shift | Matched control and shifted training distribution |

The ten scenarios, five seeds and two model configurations produce 100 final model configurations.

### Adaptive training procedure

For each scenario and seed:

1. Divide the corresponding robustness training dataset into an inner training set and validation set using an 80/20 split.
2. Train a feature-ranking reference model using only the inner training set.
3. Rank all available features by gain, including additional noise features where applicable.
4. Retain the six highest-ranked features.
5. Train both model configurations and select their best validation iterations.
6. Retrain on the full scenario-specific training dataset.
7. Evaluate the final models on the corresponding robustness test dataset.

Feature ranking and iteration selection are repeated for each scenario rather than reusing the clean model selections.

The original robustness test datasets and evaluation targets remain unchanged.

For the label-noise experiments, both the inner training and validation sets are derived from the corrupted training dataset.

The complete experiment requires 50 feature-ranking models, 100 validation models and 100 final models, corresponding to 250 training runs.

### Running the book baseline robustness experiments

The original robustness datasets and clean book baseline results must be available before running these experiments.

#### Step 1 – Prepare and validate robustness datasets

Run the following commands from the repository root:

```bash
(
    set -e

    PY=".venv-run/Scripts/python.exe"

    scenarios=(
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

    for seed in 42 43 44 45 46; do
        for scenario in "${scenarios[@]}"; do
            "$PY" experiments/python/book_baseline/get_book_baseline_robustness_dataset.py \
                --dataset california_housing \
                --scenario "$scenario" \
                --seed "$seed"

            "$PY" experiments/validation/book_baseline/verify_book_baseline_robustness_dataset.py \
                --scenario "$scenario" \
                --seed "$seed"
        done
    done
)
```

The prepared datasets are stored in:

`experiments/data/book_baseline/robustness/<scenario>/seed_<seed>/`

#### Step 2 – Train feature-ranking models and select features

```bash
bash run_book_baseline_robustness_features.sh ./Release/lightgbm.exe
```

The script trains or reuses the 50 reference models, generates the six-feature datasets and independently validates the selected feature subsets.

#### Step 3 – Train and evaluate robustness models

```bash
bash run_book_baseline_robustness_all.sh ./Release/lightgbm.exe
```

The script runs both model configurations across all ten scenarios and five seeds.

Models, training logs and iteration-selection metadata are stored in:

`experiments/models/book_baseline/robustness/<scenario>/seed_<seed>/`

Individual evaluation results are stored in:

`experiments/results/book_baseline/robustness/<scenario>/seed_<seed>/california_housing/results.csv`

### Reference models and evaluation

For the noise-feature, label-noise and reduced-training-data experiments, each robustness model is compared with its corresponding clean book baseline configuration.

For geographical distribution shift, each shifted model is compared with its corresponding matched control model.

Relative RMSE change is calculated as:

`RMSE change (%) = 100 * (robustness RMSE - reference RMSE) / reference RMSE`

The analysis also compares absolute RMSE, R², estimated model memory, selected features and actual tree counts.

### Combining and analysing robustness results

The combined original reproduction, original robustness and clean book baseline results must be available.

```bash
# Analyse feature selection across robustness scenarios.
python experiments/analysis/book_baseline/analyze_book_baseline_robustness_features.py

# Combine individual robustness results.
python experiments/analysis/book_baseline/combine_book_baseline_robustness_results.py

# Compare the book baseline against LightGBM and ToaD.
python experiments/analysis/book_baseline/compare_book_baseline_robustness.py
```

The analysis generates the following CSV files:

| Output file | Contents |
|---|---|
| `california_housing_book_baseline_robustness_features.csv` | Feature selection results for 50 scenario-seed combinations |
| `california_housing_book_baseline_robustness_features_summary.csv` | Feature selection summaries across five seeds |
| `california_housing_book_baseline_robustness_combined.csv` | 100 final model results |
| `california_housing_book_baseline_robustness_summary.csv` | 20 aggregated model configurations |
| `california_housing_book_baseline_robustness_comparison.csv` | Comparison with the original robustness models |
| `california_housing_book_baseline_robustness_comparison_summary.csv` | Aggregated robustness comparisons |
| `california_housing_book_baseline_robustness_memory_budgets.csv` | Memory-constrained performance comparisons |

All files are stored in:

`experiments/analysis/results/california_housing/book_baseline/`

### Visualising robustness results

```bash
python experiments/analysis/book_baseline/plot_book_baseline_robustness.py
```

The following figures are generated in PNG and PDF formats:

- `book_baseline_early_stopping`
- `book_baseline_robustness_relative`
- `book_baseline_robustness_tradeoff`

Figures are stored in:

`experiments/analysis/figures/california_housing/book_baseline/`

Results are summarised using the mean and standard deviation across five seeds.

### Limitations

- The experiments evaluate an adaptive training pipeline rather than the robustness of a fixed pretrained model.
- Feature selection and iteration selection are repeated for each robustness scenario.
- Validation targets are also affected by training label corruption in the label-noise experiments.
- The book baseline and original robustness models use different tree-count and depth configurations. Comparisons therefore do not isolate the effect of individual compression techniques.
- Only two book baseline configurations are investigated.
- The geographical distribution shift experiment evaluates one geographical split and shift direction.
- Synthetic noise does not necessarily represent realistic measurement errors.
- The reported standard deviations are descriptive and do not establish statistical significance.

## Book-based compression and robustness – Covertype (Task B)

The classification baseline follows the two-stage training design described for California Housing, using binary log loss for validation and 8, 16 or 32 selected features instead of 4, 6 or 8. The inner training, validation and original test sets contain 371,847, 92,962 and 116,203 observations respectively. The learning rates, depths, maximum tree count, patience and seeds follow the clean Housing grid. There are 90 final clean configurations.

### Clean experiments

After generating the original Covertype datasets and setting `PY` and `LGBM` as absolute paths as described above:

```bash
(
    set -e
    for seed in 42 43 44 45 46; do
        "$PY" experiments/python/book_baseline/get_covertype_book_baseline_dataset.py \
            --dataset covtype --seed "$seed"

        (
            cd experiments
            data_dir="data/book_baseline/covtype/seed_$seed"
            model_dir="models/book_baseline/covtype/seed_$seed/feature_ranking"
            mkdir -p "$model_dir"
            if [[ ! -s "$model_dir/reference.txt" ]] ||
                ! grep -Fq "Finished training" "$model_dir/reference.out"; then
                "$LGBM" config=train.conf objective=binary metric=binary_logloss \
                    train_data="$data_dir/covtype.train" valid_data="" \
                    num_iterations=128 max_depth=4 learning_rate=0.1 \
                    early_stopping_round=0 saved_feature_importance_type=1 \
                    tinygbdt_penalty_feature=0 tinygbdt_penalty_split=0 \
                    tinygbdt_forestsize=0 seed="$seed" num_threads=8 \
                    output_model="$model_dir/reference.txt" \
                    > "$model_dir/reference.out" 2>&1
            fi
            test -s "$model_dir/reference.txt"
            grep -Fq "Finished training" "$model_dir/reference.out"
        )

        "$PY" experiments/python/book_baseline/select_covertype_book_baseline_features.py --seed "$seed"
        bash run_covertype_book_baseline.sh "$LGBM" covtype "$seed"
        "$PY" experiments/python/book_baseline/evaluate_covertype_book_baseline.py --seed "$seed"
    done
)
python experiments/analysis/book_baseline/combine_covertype_book_baseline_results.py
python experiments/analysis/book_baseline/plot_covertype_book_comparison.py
```

Prepared data and models use `experiments/data/book_baseline/covtype/seed_<seed>/` and `experiments/models/book_baseline/covtype/seed_<seed>/`. Individual results use `experiments/results/book_baseline/seed_<seed>/covtype/results.csv`.

### Robustness experiments

Two configurations are evaluated: depth 2 with 8 selected features, and depth 4 with 32 selected features. Both use learning rate 0.1, a maximum of 256 trees and patience 20. Feature ranking and validation iteration selection are repeated for each scenario and seed.

After generating the original Covertype robustness datasets:

```bash
(
    set -e
    scenarios=(
        noise_features_4 noise_features_8 noise_features_16
        label_noise_10 label_noise_20
        training_subset_10 training_subset_25 training_subset_50
        distribution_shift_control distribution_shift_shift
    )
    for seed in 42 43 44 45 46; do
        for scenario in "${scenarios[@]}"; do
            "$PY" experiments/python/book_baseline/get_covertype_book_baseline_robustness_dataset.py \
                --scenario "$scenario" --seed "$seed"
        done
    done
    bash run_covertype_book_baseline_robustness_features.sh
    for seed in 42 43 44 45 46; do
        for scenario in "${scenarios[@]}"; do
            bash run_covertype_book_baseline_robustness.sh "$scenario" "$seed"
        done
    done
    "$PY" experiments/python/book_baseline/evaluate_covertype_book_baseline_robustness.py
    "$PY" experiments/python/book_baseline/compare_covertype_book_robustness.py
)
```

The wrappers use the exported `PY` and `LGBM` paths. Robustness data and models are namespaced under `book_baseline/covtype/robustness/`. The full evaluator produces 100 final model results. The comparison uses the medium original robustness configuration for LightGBM and penalised ToaD; it does not isolate individual compression techniques.

Retained CSVs in `experiments/analysis/results/covtype/book_baseline/` include:

| File | Rows |
|---|---:|
| `covtype_book_baseline_combined.csv` | 90 |
| `covtype_book_robustness.csv` | 100 |
| `covtype_book_robustness_comparison.csv` | 200 |
| `covtype_book_robustness_summary.csv` | 40 |

## Task A – Pareto fronts and penalty ablation

### Pareto analysis

The Pareto analysis reuses the existing reproduction and book-based baseline results. No additional model training is required.

For each dataset, the analysis includes 573 configurations evaluated across five seeds (42–46):

- 15 LightGBM configurations.
- 540 ToaD configurations.
- 18 book-based baseline configurations.

Mean predictive performance and estimated model memory are calculated for each configuration. Pointwise 95% confidence intervals are estimated using Student's t-distribution with four degrees of freedom.

Both model-family and global Pareto fronts are identified using mean performance and memory. RMSE is minimized for California Housing, while accuracy is maximized for Covertype.

### Penalty ablation

The ablation study uses matched configurations with 16, 32, 64, 128 and 256 trees, maximum depths of 2, 4 and 8, and five seeds.

| Variant | Feature penalty | Threshold penalty |
|---|---:|---:|
| LightGBM | 0 | 0 |
| ToaD (no penalties) | 0 | 0 |
| ToaD (FP only) | 16 | 0 |
| ToaD (TP only) | 0 | 0.25 |
| ToaD (FP + TP) | 16 | 0.25 |

The analysis includes 375 existing models per dataset. Paired comparisons isolate the effects of compact representation, individual penalties and their combination.

Configuration-level differences are averaged within each seed before calculating confidence intervals across the five seeds. Memory reduction is calculated separately for each matched pair before aggregation.

A factorial interaction contrast is also calculated to investigate non-additive effects between the feature and threshold penalties.

### Running the analysis

Run the following commands from the repository root using Git Bash on Windows:

```bash
PY=".venv-run/Scripts/python.exe"

# Calculate Pareto fronts and confidence intervals.
"$PY" experiments/analysis/pareto_ablation/analyze_pareto.py california_housing

# Generate Pareto front figures.
"$PY" experiments/analysis/pareto_ablation/plot_pareto.py california_housing

# Calculate matched penalty ablation effects.
"$PY" experiments/analysis/pareto_ablation/analyze_ablation.py california_housing

# Generate the penalty ablation figure.
"$PY" experiments/analysis/pareto_ablation/plot_ablation.py california_housing
```

Repeat the four commands with `covtype` instead of `california_housing` for the classification analysis.

The existing combined reproduction and book-based baseline CSV files must be available before running the analysis.

### Output files

Aggregated results are stored in:

```text
experiments/analysis/results/california_housing/pareto_ablation/
```

Figures are stored in:

```text
experiments/analysis/figures/california_housing/pareto_ablation/
```

The generated figures include:

- `pareto_fronts.pdf`
- `pareto_fronts_zoom.pdf`
- `penalty_ablation.pdf`

PNG versions are also generated.

### Validation and limitations

All 573 Pareto configurations, confidence intervals, Pareto memberships, 375 paired ablation comparisons and 75 factorial interactions were independently checked.

The confidence intervals are approximate and pointwise, since repeated data splits overlap. Pareto dominance is determined using mean values and does not imply statistical significance.

The analysis is retrospective, and the selected penalty values are partly informed by previous experimental results. The model families also have different hyperparameter search spaces.

Memory estimates represent model storage rather than measured runtime memory consumption.

Both datasets have been included in the integrated Pareto and ablation regeneration tests. Covertype outputs use the corresponding `covtype/pareto_ablation/` directories.

## Task A – Covertype probability calibration

The calibration experiment trains standard LightGBM and ToaD (FP=16, TP=0.25) with 128 trees and maximum depth 4 for each of the five seeds. Models are fitted on the inner training partition, sigmoid calibration is fitted on the separate validation partition using `CalibratedClassifierCV` with a `FrozenEstimator`, and both uncalibrated and calibrated predictions are evaluated on the untouched original test set.

The clean Covertype book baseline dataset preparation must be completed first.

```bash
"$PY" experiments/python/uncertainty/calibrate_covertype_task_a.py
"$PY" experiments/analysis/uncertainty/plot_task_a_calibration.py
```

The retained `experiments/analysis/results/covtype/calibration_task_a/covtype_calibrated_comparison.csv` contains 20 rows (five seeds, two model variants and two calibration conditions). Metrics include accuracy, ROC AUC, Brier score and ECE. Calibration does not guarantee improved probability quality.

Classifier probability calibration is not applicable to California Housing regression; its predictive uncertainty is evaluated using quantile prediction intervals.

## Integration and reproduction validation

Both datasets use fixed seeds 42–46. The integrated pipeline uses eight training threads and CPU execution. Direct Python dependencies are pinned, but the complete transitive environment and compiler versions are not locked.

A fresh local repository clone on Windows was used to verify environment installation, clean C++ compilation and selected experiment stages:

| Test | Scope |
|---|---|
| Smoke test | Two models per dataset, seed 42 |
| Housing uncertainty | 45 quantile models, seed 42 |
| Original robustness | 15 models per dataset, 10% label noise, seed 42 |
| Clean book baseline | Full 18-configuration grid per dataset, seed 42, including ranking and refitting |
| Book baseline robustness | Two final configurations per dataset, 10% label noise, seed 42 |
| Task A probability calibration | Both Covertype variants, seed 42 |
| Pareto and ablation | Regeneration from retained aggregate results for both datasets |

The selected seed-42 uncertainty, robustness, book baseline and calibration result tables matched the original numerical results exactly. This does not establish byte-identical model files or cross-platform equivalence. The original tracked analysis artifacts were restored after regeneration testing.

The complete five-seed pipeline has not been rerun end to end in a fresh clone. The full analysis-only mode, all Covertype Task C model-dependent analyses in a fresh clone, and a fresh Linux/WSL build remain unverified. A dry run checks command construction, not successful execution of every command.

Training caches use model files and completion logs rather than comprehensive input hashes. Reuse existing models only when data, parameters and implementation are unchanged. Generated datasets, model files and raw results are normally excluded from Git; retained aggregate results and figures support inspection without full retraining.

See [COMPUTE_REPORT.md](../COMPUTE_REPORT.md) for the compute measurements and validation details.
