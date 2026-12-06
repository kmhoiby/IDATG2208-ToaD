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
bash run_task.sh "../Release/lightgbm.exe" california_housing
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
