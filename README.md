# IDATG2208 - Portfolio Project: Boosted Trees on a Diet (ToaD)

## Team
- Katrine Stien
- Kristine Marie Høiby

## About the Project
This repository contains our portfolio project for **IDATG2208 Machine Learning**. We are working on **Theme 2: Boosted Trees on a Diet: Compact Models for Resource-Constrained Devices** based on the ICLR 2026 paper and Aurélien Géron's textbook.

## Project Structure
- `experiments/data/` – Local datasets (ignored by Git, generated via `experiments/python/get_dataset.py`)
- `docs/` – Documentation, notes, and the LaTeX report
- `experiments/models/` - Trained model files (ignored by Git, generated automatically)
- `experiments/results/` – Generated figures, tables, and analysis results
- `experiments/python/` - Evaluation and plotting scripts (`evaluate_models.py`, etc.)
- `src/` & Root – C++ source code and configuration for LightGBM-ToaD

## Getting Started & Replication
We have implemented a fully automated, cross-platform execution script (`run_task.sh`) that handles everything from environment setup to training and evaluation with zero manual configuration.

###
1. **Build LightGBM (ToaD-fork):** Compile the C++ binary using CMake (see instructions in `experiments/README.md`). For example, on Windows, ensure you have the compiled binary at `Release/lightgbm.exe`.

### Running Experiments & Evaluation Open your terminal (Git Bash, WSL, Linux, or Mac) from the **repository root** and run the task script for your chosen dataset (`california_housing` or `covtype`):

```bash
./run_task.sh "../Release/lightgbm.exe" california_housing
```

## Status
- [x] Environment setup and C++ compilation verified
- [ ] E-tasks: Baseline reproduction on Dataset 1
- [ ] D-tasks: Multi-seed runs and robustness sweeps
- [ ] C-tasks: Uncertainty analysis and failure diagnosis
- [ ] B-tasks: Book-based compression baseline
- [ ] A-tasks: Ablations and Pareto fronts
