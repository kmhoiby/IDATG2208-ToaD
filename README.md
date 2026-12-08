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
- `experiments/data/` – Locally generated training and test datasets.
- `experiments/models/` – Locally trained model files and training logs.
- `experiments/results/` – Individual experimental evaluation results.
- `experiments/python/` – Dataset preparation and model evaluation scripts.
- `experiments/validation/` – Dataset inspection, robustness validation and quantile model verification scripts.
- `experiments/analysis/` – Combined results, analysis scripts and visualisations.
- `experiments/analysis/figures/` – Dataset-specific experimental figures.
- `src/` – C++ source code for the LightGBM-ToaD implementation.
- `run_task.sh` – Automated single-seed reproduction experiments.
- `run_seeds.sh` – Automated reproduction experiments across five seeds.
- `run_robustness.sh` – Automated California Housing robustness experiments.
- `run_uncertainty.sh` – Automated California Housing quantile regression experiments.

Generated datasets, trained models and seed-specific evaluation results are excluded from Git. Selected combined results and figures are retained to support analysis without requiring model retraining.

## Getting Started & Replication

### 1. Build LightGBM (ToaD fork)

Compile the C++ implementation using CMake. Adjust the executable path according to your operating system and build location.

### 2. Run the experiments

The reproduction scripts handle Python environment setup, dependency installation, dataset preparation, model training and evaluation. Additional experiments reuse the generated datasets and Python environment.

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

### 3. Detailed experimental instructions

See [experiments/README.md](experiments/README.md) for detailed information about:

- Experimental configurations and hyperparameters.
- Single-seed and five-seed reproduction.
- Robustness experiments.
- Quantile regression and prediction interval evaluation.
- Feature and threshold concentration and controlled feature perturbation.
- Model evaluation and memory estimation.
- Combining and analysing experimental results.
- Generating figures.
- Reproducibility and methodological limitations.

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
- [ ] Task A – Ablations and Pareto fronts.
- [ ] Final report and reproducibility documentation.
