# IDATG2208 - Portfolio Project: Boosted Trees on a Diet (ToaD)

## Team
- Katrine Stien
- Kristine Marie Høiby

## About the Project
This repository contains our portfolio project for **IDATG2208 Machine Learning**. We are working on **Theme 2: Boosted Trees on a Diet: Compact Models for Resource-Constrained Devices** based on the ICLR 2026 paper and Aurélien Géron's textbook.

## Project Structure
- `data/` – Local datasets (ignored by Git, generated via `experiments/python/get_dataset.py`)
- `docs/` – Documentation, notes, and the LaTeX report
- `results/` – Generated figures, tables, and analysis results
- `src/` & Root – C++ source code and configuration for LightGBM-ToaD

## Getting Started & Replication
1. **Download Data:** Run the python script in `experiments/python/` to fetch the datasets (`california_housing` and `covertype`).
2. **Build:** Follow instructions in `experiments/README.md` to compile the ToaD-adapted LightGBM framework using CMake.
3. **Run Experiments:** Execute the experiment scripts located in the `experiments/` folder.

## Status
- [x] Environment setup and C++ compilation verified
- [ ] E-tasks: Baseline reproduction on Dataset 1
- [ ] D-tasks: Multi-seed runs and robustness sweeps
- [ ] C-tasks: Uncertainty analysis and failure diagnosis
- [ ] B-tasks: Book-based compression baseline
- [ ] A-tasks: Ablations and Pareto fronts
