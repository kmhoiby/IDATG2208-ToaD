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

Datasets, models and evaluation results are stored in separate seed-specific directories.

```text
experiments/
    data/
        seed_42/
            california_housing.train
            california_housing.test
    models/
        seed_42/
            california_housing/
            california_housing-baseline/
    results/
        seed_42/
            california_housing/
                results.csv
    python/
        get_dataset.py
        evaluate_models.py
        plot_results.py
    analysis/
        combine_results.py
        compare_penalties.py
```

The same structure is used for Covertype and the remaining seeds.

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
python experiments/analysis/combine_results.py california_housing
```

For Covertype:

```bash
python experiments/analysis/combine_results.py covtype
```

The script verifies the expected seeds, model counts and parameter combinations before combining the results.

The combined CSV files are stored in `experiments/analysis/`.

### Comparing penalties

To analyse the effect of feature and threshold penalties, run:

```bash
python experiments/analysis/compare_penalties.py california_housing
```

For Covertype:

```bash
python experiments/analysis/compare_penalties.py covtype
```

ToaD models are compared with LightGBM baseline models using the same seed, number of trees and maximum depth.

The analysis reports:

- Compact model-size reduction.
- Conventional model-size reduction.
- Differences in dataset-specific performance metrics.
- Mean and standard deviation across five seeds.

Results are stored in dataset-specific penalty comparison CSV files.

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
python experiments/analysis/combine_results.py california_housing

# Combine the robustness results.
python experiments/analysis/combine_robustness_results.py
```

The robustness analysis verifies the expected model configurations, seeds, result counts and numerical values.

The combined results are saved to:

`experiments/analysis/california_housing_robustness_combined.csv`

The complete file contains 750 model results.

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
python experiments/analysis/plot_rmse_memory.py

# Plot the penalty compression-performance trade-off.
python experiments/analysis/plot_compression_rmse.py

# Isolate the effect of the compact model representation.
python experiments/analysis/plot_housing_compact_representation.py

# Plot all robustness experiments.
python experiments/analysis/plot_robustness.py
```

The figures are saved in:

`experiments/analysis/figures/california_housing/`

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
`experiments/validation/`.

The scripts require the corresponding original and robustness datasets
to have been generated beforehand.

Run the following commands from the repository root using a Python
environment with the required dependencies installed.

```bash
# Inspect the geographical distribution across five seeds.
python experiments/validation/inspect_geographical_distribution.py

# Validate irrelevant noise features for seed 42.
python experiments/validation/verify_robustness.py

# Validate label noise for seed 42.
python experiments/validation/verify_label_noise.py

# Validate reduced training datasets for seed 42.
python experiments/validation/verify_training_subsets.py

# Validate geographical distribution shift across all five seeds.
for seed in 42 43 44 45 46; do
    python experiments/validation/verify_distribution_shift.py "$seed" || break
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

The complete pipeline has not yet been independently reproduced from a fresh repository clone.
