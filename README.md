# IDATG2208 - Portfolio Project: Boosted Trees on a Diet (ToaD)

## Team

- Katrine Stien
- Kristine Marie Høiby

## About the Project

This repository contains our portfolio project for **IDATG2208 Machine Learning**. We are working on **Theme 2: Boosted Trees on a Diet: Compact Models for Resource-Constrained Devices**, based on the ICLR 2026 paper by Herrmann et al. and Aurélien Géron's textbook.

The project investigates the trade-off between predictive performance, estimated model memory, robustness and predictive uncertainty in standard LightGBM and ToaD models.

The experiments are conducted on two datasets:

- California Housing (regression)
- Covertype (binary classification)

The implementation is based on the [authors' LightGBM-ToaD fork](https://github.com/TinyAIoT/LightGBM-ToaD), extended with experiment automation, evaluation, validation and analysis scripts.

## Getting Started and Reproduction

### Prerequisites

- Bash (Git Bash on Windows).
- Python 3 with virtual environment and pip support.
- CMake and a compatible C++ compiler.
- Internet access for downloading datasets and installing Python dependencies.
- Sufficient disk space for generated datasets, trained models and training logs.

Additional build prerequisites are described in the [LightGBM installation guide](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html).

### Clone the repository

```bash
git clone https://github.com/kmhoiby/IDATG2208-ToaD.git
cd IDATG2208-ToaD
```

### One-command reproduction

Run the following command from the repository root:

```bash
bash run_all.sh
```

The reproduction pipeline handles:

1. Python virtual environment setup and dependency installation.
2. Compilation of the LightGBM-ToaD implementation, if required.
3. Dataset preparation.
4. LightGBM and ToaD reproduction experiments across five fixed seeds.
5. Robustness experiments.
6. Uncertainty evaluation, probability calibration and failure diagnosis.
7. Textbook-inspired compression baselines and robustness experiments.
8. Pareto front analysis, confidence intervals and penalty ablation.
9. Result aggregation and figure generation.

The full pipeline covers both California Housing and Covertype. All model training is CPU-based and does not require a GPU.

### Alternative execution modes

| Command | Purpose |
|---|---|
| `bash run_all.sh` | Execute the full reproduction pipeline. |
| `bash run_all.sh --setup-only` | Prepare the Python environment and build LightGBM. |
| `bash run_all.sh --dry-run` | Display the planned experiment commands without executing them. |
| `bash run_all.sh --smoke` | Run an isolated training and evaluation test on both datasets. |
| `bash run_all.sh --analysis-only` | Regenerate analyses using existing experiment artifacts. |
| `bash run_all.sh --help` | Display available execution modes. |

For a quick functional check, we recommend:

```bash
bash run_all.sh --smoke
```

The smoke test trains and evaluates one LightGBM and one ToaD model per dataset in an isolated temporary directory.

The analysis-only mode requires the relevant locally generated datasets, trained models and individual evaluation results. The aggregated results committed to the repository are not sufficient to execute every analysis.

The full pipeline is computationally more expensive than the smoke test and generates a substantial number of local files.

### Individual experiments

Individual training, evaluation and analysis scripts can also be executed separately.

See [experiments/README.md](experiments/README.md) for detailed experimental configurations, execution commands, validation procedures, evaluation metrics, memory estimation, result aggregation and figure generation.

## Project Structure

| Path | Description |
|---|---|
| `run_all.sh` | Main reproduction pipeline. |
| `run_*.sh` | Individual experiment entry points. |
| `COMPUTE_REPORT.md` | Hardware, software, compute usage and reproducibility validation. |
| `docs/` | Documentation, notes and report-related material. |
| `src/` | C++ source code for the LightGBM-ToaD implementation. |
| `external_libs/` | Vendored C++ dependencies. |
| `experiments/data/` | Locally generated datasets. |
| `experiments/models/` | Locally trained models and training logs. |
| `experiments/results/` | Individual evaluation results and pipeline logs. |
| `experiments/python/` | Dataset preparation, feature selection and model evaluation scripts. |
| `experiments/validation/` | Dataset and model validation scripts. |
| `experiments/analysis/` | Analysis and visualisation scripts. |
| `experiments/analysis/results/` | Aggregated experimental results. |
| `experiments/analysis/figures/` | Generated figures. |

Generated datasets, trained models and individual experimental results are generally excluded from Git. Aggregated results and figures are retained to support inspection of the experimental findings without requiring model retraining.

## Experimental Scope

| Task | Experiment | California Housing | Covertype |
|---|---|---|---|
| E | Initial scaled-down reproduction | Completed | — |
| D | Five-seed reproduction | Completed | Completed |
| D | Robustness experiments | Completed | Completed |
| C | Predictive uncertainty and calibration | Quantile regression | Probability calibration assessment |
| C | Feature concentration and failure diagnosis | Completed | Completed |
| B | Textbook-inspired compression baseline | Completed | Completed |
| B | Compression baseline robustness | Completed | Completed |
| A | Pareto fronts with confidence intervals | Completed | Completed |
| A | Feature and threshold penalty ablation | Completed | Completed |
| A | Calibration with `CalibratedClassifierCV` | Not applicable | Completed |

California Housing is a regression task and is therefore evaluated using regression metrics and prediction intervals. Classifier-specific probability calibration is performed on Covertype.

The main analysis categories are:

| Category | Purpose |
|---|---|
| `baseline` | LightGBM and ToaD reproduction and memory-performance comparisons. |
| `robustness` | Sensitivity to irrelevant features, label noise, reduced training data and distribution shift. |
| `uncertainty` | Prediction intervals and classification calibration assessment. |
| `failure_diagnosis` | Feature concentration, threshold reuse and controlled feature perturbation. |
| `book_baseline` | Shrinkage, shallow trees, feature selection, early stopping and robustness. |
| `pareto_ablation` | Pareto fronts, confidence intervals and penalty ablation. |
| `calibration_task_a` | Covertype probability calibration results. |

Aggregated results and figures are organised by dataset and experiment category in:

- [Experimental results](experiments/analysis/results/)
- [Experimental figures](experiments/analysis/figures/)

## Reproducibility

### Fixed seeds and environment

Both datasets use five fixed random seeds: **42, 43, 44, 45 and 46**.

The reproduction pipeline uses a dedicated local Python virtual environment (`.venv-run`) and pinned direct Python dependencies. Training scripts support resuming completed runs where implemented.

Pipeline execution logs are stored in:

```text
experiments/results/run_logs/
```

Fixed seeds and pinned dependencies improve reproducibility but do not guarantee identical results across all hardware, operating systems and software environments.

### Reproduction validation

The integrated implementation has been tested using a fresh local repository clone on Windows with Git Bash.

The validation included:

- Successful C++ compilation from a clean build directory.
- Successful installation of the pinned Python dependencies.
- Successful smoke tests on both datasets.
- Validation of 427 planned commands in the full pipeline dry run.
- 165 model training runs across selected reproduction experiments.
- Exact reproduction of eight evaluation CSV comparisons using seed 42.
- Byte-identical reproduction of all 18 Pareto and ablation CSV files using the retained five-seed results.
- Successful regeneration and verification of the corresponding Pareto and ablation figures.
- Checksum verification to confirm preservation of the original experimental artifacts during integration.

The full five-seed training pipeline and the complete analysis-only pipeline have not been independently rerun end-to-end from a fresh clone. The validation therefore demonstrates reproducibility for the tested experiment configurations and analyses rather than a complete independent reproduction of every experiment.

### Compute report

See [COMPUTE_REPORT.md](COMPUTE_REPORT.md) for:

- Hardware and software environments.
- Fixed seeds and experimental workload.
- Recorded training times and available runtime estimates.
- Reproduction validation procedures and limitations.

All experiments were conducted using CPUs, with **zero GPU hours**.

## References

- Herrmann et al. (2026). *Boosted Trees on a Diet: Compact Models for Resource-Constrained Devices*. ICLR 2026. [Paper](https://arxiv.org/abs/2510.26557).
- [Original LightGBM-ToaD implementation](https://github.com/TinyAIoT/LightGBM-ToaD).
- Aurélien Géron. *Hands-On Machine Learning*. Textbook reference for the gradient boosting and model compression experiments.
- [LightGBM documentation](https://lightgbm.readthedocs.io/).
