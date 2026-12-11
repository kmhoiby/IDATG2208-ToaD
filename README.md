# IDATG2208 - Portfolio Project: Boosted Trees on a Diet (ToaD)

## Team

- Katrine Stien
- Kristine Marie Høiby

## About the Project

This repository contains our portfolio project for **IDATG2208 Machine Learning**. We are working on **Theme 2: Boosted Trees on a Diet: Compact Models for Resource-Constrained Devices**, based on the ICLR 2026 paper and Aurélien Géron's textbook.

The project investigates the trade-off between predictive performance, model memory, robustness and predictive uncertainty in standard LightGBM and ToaD models.

The experiments are conducted on two datasets:

- California Housing (regression)
- Covertype (binary classification)

## Project Structure

- `docs/` – Documentation, notes and the LaTeX report.
- `src/` – C++ source code for the LightGBM-ToaD implementation.
- `experiments/data/` – Locally generated datasets.
- `experiments/models/` – Locally trained models and training logs.
- `experiments/results/` – Individual experimental evaluation results.
- `experiments/python/` – Dataset preparation, feature selection and model evaluation scripts.
- `experiments/validation/` – Dataset and model validation scripts.
- `experiments/analysis/` – Analysis and visualisation scripts organised by experiment type.
- `experiments/analysis/results/` – Combined experimental results organised by dataset and experiment type.
- `experiments/analysis/figures/` – Generated figures organised by dataset and experiment type.

The main experiment categories are:

| Category | Purpose |
|---|---|
| `baseline` | LightGBM and ToaD reproduction experiments |
| `robustness` | Sensitivity to noise, reduced training data and distribution shift |
| `uncertainty` | Predictive uncertainty and prediction interval evaluation |
| `failure_diagnosis` | Feature concentration, threshold reuse and controlled feature perturbation |
| `book_baseline` | Textbook-inspired model compression and robustness experiments |

The shell scripts located at the repository root provide entry points for training and evaluating the experiments.

Generated datasets, trained models and seed-specific evaluation results are excluded from Git. Combined results and figures are retained to support analysis without requiring model retraining.

## Getting Started & Replication

### 1. Build LightGBM (ToaD fork)

Compile the C++ implementation using CMake. Build prerequisites are described in the [LightGBM installation guide](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html).

Adjust the executable path according to your operating system and build location.

### 2. Run the reproduction experiments

The reproduction scripts handle Python environment setup, dependency installation, dataset preparation, model training and evaluation.

Run the following commands from the repository root.

**Linux:**

```bash
bash run_task.sh ./lightgbm california_housing
```

**Windows using Git Bash:**

```bash
bash run_task.sh ./Release/lightgbm.exe california_housing
```

To reproduce the experiments across five random seeds:

```bash
bash run_seeds.sh ./Release/lightgbm.exe california_housing
```

Replace `california_housing` with `covtype` to run the Covertype reproduction experiments.

### 3. Run the additional experiments

The recommended execution order for the California Housing experiments is:

1. Original reproduction experiments across five seeds.
2. Robustness experiments.
3. Quantile regression and uncertainty evaluation.
4. Feature and threshold concentration and controlled feature perturbation.
5. Book-based compression baseline.
6. Book-based baseline robustness experiments.

Additional experiments reuse the original datasets and Python environment. The book-based robustness experiments also reuse the previously generated robustness datasets.

### 4. Detailed experimental instructions

See [experiments/README.md](experiments/README.md) for experimental configurations, execution commands, validation procedures, evaluation metrics, memory estimation, result aggregation and figure generation.

Existing combined results and figures can be found in `experiments/analysis/results/` and `experiments/analysis/figures/`, respectively.

### 5. Reproducibility

The California Housing experiments use five fixed random seeds (42–46). The experiment scripts support resuming completed training runs.

The reorganised California Housing pipeline has been functionally tested, and checksum comparisons confirmed that the existing experimental data, models, evaluation results and retained analysis outputs were preserved.

A complete independent reproduction from a fresh repository clone has not yet been performed.

## Status

- [x] Environment setup and C++ compilation verified.
- [x] Task E – Initial reproduction on California Housing.
- [ ] Task D – Multi-seed reproduction and robustness analysis.
  - [x] California Housing – Five-seed reproduction.
  - [x] California Housing – Robustness experiments and analysis.
  - [x] Covertype – Five-seed reproduction.
  - [ ] Covertype – Robustness experiments and analysis.
- [ ] Task C – Uncertainty analysis and failure diagnosis.
  - [x] California Housing – Quantile regression and prediction interval evaluation.
  - [x] California Housing – Feature and threshold concentration analysis.
  - [x] California Housing – Controlled feature perturbation and failure diagnosis.
  - [ ] Covertype – Probability calibration and failure diagnosis.
- [ ] Task B – Book-based compression baseline.
  - [x] California Housing – Shrinkage, shallow trees, feature selection and early stopping.
  - [x] California Housing – Memory-performance comparison.
  - [x] California Housing – Book-based baseline robustness experiments and analysis.
  - [ ] Covertype – Book-based compression baseline and robustness analysis.
- [ ] Task A – Ablations and Pareto fronts.
  - [x] California Housing
- [ ] Final report and reproducibility documentation.
