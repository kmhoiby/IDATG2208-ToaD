# Compute Report

## 1. Overview

All experiments were conducted using CPU-based training on two personal laptops. No GPU acceleration or external computing infrastructure was used.

The experiments reproduce and extend the ToaD methodology on California Housing (regression) and binary Covertype (classification).

**Total GPU usage: 0 GPU-hours.**

## 2. Hardware

| Component | California Housing | Covertype |
|---|---|---|
| Computer | ASUS Vivobook M3504YA | ASUS Vivobook S14 |
| CPU | AMD Ryzen 7 7730U | AMD Ryzen 7 8845HS |
| Physical CPU cores | 8 | 8 |
| Logical processors | 16 | 16 |
| System memory | 15.4 GiB reported | 16 GB |
| GPU | AMD Radeon Graphics | Exact model not recorded |
| Operating system | Windows 11 Home, build 26200 | Windows 11 Home |
| Execution environment | Git Bash | Ubuntu 26.04 LTS (WSL) |
| Configured training threads | 8 | 8 |
| Training device | CPU | CPU |
| GPU-hours | 0 | 0 |

The Covertype WSL environment had approximately 7.4 GiB of available memory and 2 GiB of swap.

Eight CPU threads were configured for the integrated training pipeline. Some earlier California Housing runs used automatic thread selection.

## 3. Software Environment

The authors' modified LightGBM implementation was used for model training. The standard Python LightGBM package was used for prediction and evaluation.

The historical experiment environments were:

| Software | California Housing | Covertype |
|---|---|---|
| Python | 3.13.17 | 3.14.4 |
| LightGBM (Python package) | 4.7.0 | 4.7.0 |
| Scikit-learn | 1.9.1 | 1.9.1 |
| NumPy | 2.5.5 | 2.5.4 |
| Pandas | 3.1.2 | 3.1.1 |
| SciPy | 1.18.1 | 1.18.1 |
| Matplotlib | 3.11.2 | 3.11.2 |
| CMake | 4.4.5 | Not recorded |
| Git | 2.45.1.windows.1 | Not recorded |

The California Housing executable was built using the Visual Studio 18 2026 CMake generator with the following configuration:

- `USE_GPU=OFF`
- `USE_CUDA=OFF`
- `USE_DEBUG=OFF`

The integrated reproduction pipeline uses the pinned direct Python dependencies in `experiments/python/requirements.txt`. Minor differences between the historical environments are retained in this report for transparency.

## 4. Reproducibility and Random Seeds

All main experiments use five fixed random seeds:

`42, 43, 44, 45, 46`

The seeds control dataset splitting, model training, validation splitting, and randomized robustness experiments.

The original datasets are divided into 80% training and 20% test data. The textbook baseline experiments additionally split the original training partition into training and validation subsets.

Randomized robustness experiments use separate NumPy `SeedSequence` streams derived from the experiment seed. Separate streams are used for irrelevant features, label corruption, training subsets, distribution shift sampling, and feature perturbation.

The smoke test uses seed 42.

Fixed seeds improve reproducibility, but bitwise-identical results across different operating systems, compilers, hardware configurations, and dependency versions are not guaranteed.

## 5. Experimental Workload

### 5.1 California Housing

| Experiment | Model training runs |
|---|---:|
| Clean LightGBM and ToaD grid | 2,775 |
| Robustness experiments | 750 |
| Quantile boosting | 225 |
| Textbook baseline feature ranking | 5 |
| Textbook baseline validation | 90 |
| Textbook baseline final refitting | 90 |
| Textbook robustness feature ranking | 50 |
| Textbook robustness validation | 100 |
| Textbook robustness final refitting | 100 |
| **Total** | **4,185** |

The Pareto-front analysis, penalty ablation, and feature perturbation analysis reuse existing trained models and do not require additional model training.

The counts represent the final experimental protocol rather than every exploratory or repeated training run performed during development.

### 5.2 Covertype

The clean experiment grid contains 2,775 trained models, and the robustness experiments contain 750 trained models.

The textbook baseline experiments include 90 evaluated configurations, and the textbook robustness experiments include 100 evaluated configurations. Feature-ranking models, validation training, final refitting, and probability calibration introduce additional computational work.

The uncertainty, feature perturbation, Pareto-front, and penalty ablation analyses reuse previously trained models where applicable.

## 6. Compute Usage

### 6.1 California Housing

Historical training time was reconstructed from the LightGBM training logs corresponding to the final experimental protocol.

For each completed training log, the final cumulative iteration time was extracted. Intermediate cumulative times were not summed. Original experiment directories duplicated during repository integration were excluded.

All 4,185 expected training logs contained completion markers and valid, non-decreasing cumulative timing measurements.

| Experiment | Training runs | Logged training time (seconds) | Logged training time (hours) |
|---|---:|---:|---:|
| Clean grid | 2,775 | 3,301.883 | 0.9172 |
| Robustness | 750 | 3,317.562 | 0.9215 |
| Quantile boosting | 225 | 625.263 | 0.1737 |
| Textbook baseline | 185 | 25.749 | 0.0072 |
| Textbook robustness | 250 | 31.477 | 0.0087 |
| **Total** | **4,185** | **7,301.934** | **2.0283** |

The accumulated logged data-loading time was 138.284 seconds (0.0384 hours).

These measurements represent the accumulated elapsed training times reported by LightGBM, not total project wall-clock time or measured CPU core-hours.

Dataset downloads, compilation, Python evaluation, plotting, process startup, exploratory experiments, and other development overhead are not fully captured.

### 6.2 Covertype

Historical wall-clock estimates reported during development include:

- Approximately 7 hours for one major Task D experiment run.
- Approximately 2–3 hours for one major Task B experiment run.

These are approximate durations of individual experiment batches rather than a complete measurement of the Covertype workload.

Complete historical training and wall-clock times were not recorded for all Covertype experiments.

### 6.3 GPU and CPU Accounting

No GPU was used for either dataset. Total GPU usage was therefore 0 GPU-hours.

CPU core-hours and energy consumption were not measured directly. Configured thread counts are not treated as measured CPU utilization.

The complete historical compute cost cannot be reconstructed from the available measurements.

## 7. Reproduction Instructions

The complete experiment pipeline is available through the repository's root-level run script:

```bash
bash run_all.sh
```

Additional execution modes are available:

| Command | Purpose |
|---|---|
| `bash run_all.sh --setup-only` | Prepare the Python environment and LightGBM executable |
| `bash run_all.sh --dry-run` | Display the planned experiment commands without executing them |
| `bash run_all.sh --smoke` | Train and evaluate small models for both datasets in an isolated directory |
| `bash run_all.sh --analysis-only` | Regenerate analyses using existing experiment artifacts |
| `bash run_all.sh --help` | Display usage instructions |

The full experiment pipeline is computationally expensive. Completed models may be reused by the individual experiment scripts.

Future executions automatically record start and finish timestamps, the Git commit, working-tree status, execution mode, fixed seeds, elapsed wall-clock time, and exit status.

Execution logs are stored locally in:

`experiments/results/run_logs/`

## 8. Integration and Validation

The unified reproduction pipeline was introduced in commit `1c4fd7d`.

The following integration checks were completed:

- Shell syntax validation.
- Python compilation and dependency checks.
- Dry-run validation of 422 planned commands with no duplicate command lines.
- Successful isolated smoke tests for California Housing and Covertype.
- Successful training and evaluation of one LightGBM and one ToaD model per dataset during the smoke test.
- Successful execution logging for both successful and failed runs.
- Checksum verification of 12,795 original experiment files and 167 original analysis files.

The smoke tests used an existing Python environment and compiled LightGBM executable.

A complete end-to-end execution of the unified pipeline has not yet been validated. Individual experiment components were executed during development, but the integration checks do not establish complete end-to-end reproducibility. Subsequent fresh clone validation, including a clean build and smoke tests on both datasets, is documented in Section 9.

## 9. Fresh Clone Reproduction Validation

On 16 December 2026, the reproduction pipeline was tested in an isolated local Git clone at commit `8a0d010`. The clone initially contained no local virtual environment, compiled LightGBM executable, build directory, training datasets or trained models.

The initial build exposed missing vendored dependency files that had previously been excluded by Git ignore rules. A total of 172 dependency files were restored without modifying the existing LightGBM implementation.

After restoring these files, a clean build and functional smoke test were completed successfully.

### Validation environment

| Component | Configuration |
|---|---|
| Operating system | Windows 11 Home, Git Bash |
| Python | 3.12.10 |
| CMake | 4.4.5 |
| Compiler | MSVC 19.51.36260.0 |
| Build generator | Visual Studio 18 2026 |
| Training device | CPU |
| Training threads | 8 |
| Smoke test seed | 42 |
| GPU and CUDA support | Disabled |

### Validation results

| Test | Result |
|---|---|
| Fresh clone and commit verification | PASS |
| Shell syntax and help command | PASS |
| Full pipeline dry-run (422 planned commands) | PASS |
| Fresh Python dependency installation | PASS |
| Python dependency consistency check | PASS |
| Clean LightGBM build | PASS |
| California Housing dataset generation | PASS |
| Covertype dataset generation | PASS |
| LightGBM and ToaD training on both datasets | PASS |
| Model evaluation and memory estimation | PASS |
| Clean Git working tree | PASS |

The clean environment setup and compilation completed in 53 seconds, using the previously installed Python environment but no previous CMake build artifacts. The isolated smoke test completed in 51 seconds.

### Smoke test results

All four models used 16 boosting iterations, a maximum tree depth of 2 and seed 42.

| Dataset | Model | Memory (bits) | RMSE | R² | Accuracy | ROC AUC |
|---|---|---:|---:|---:|---:|---:|
| California Housing | LightGBM | 8192 | 0.805545 | 0.504809 | — | — |
| California Housing | ToaD | 3748 | 0.804766 | 0.505766 | — | — |
| Covertype | LightGBM | 8192 | — | — | 0.732382 | 0.801653 |
| Covertype | ToaD | 3565 | — | — | 0.732382 | 0.801653 |

All reported smoke test metrics and memory estimates matched the previous integration smoke test at the displayed numerical precision, despite differences in the Python version and the newly compiled executable.

### Validation limitations

The fresh clone test verifies dependency installation, clean compilation, dataset generation, basic model training and evaluation for both datasets. It does not constitute a complete rerun of all experiments.

The full experiment pipeline was checked using dry-run mode but has not been executed end-to-end from a fresh clone. Fresh clone validation was performed on Windows; equivalent validation under Linux or WSL has not been completed.

Existing compiler warnings were retained to avoid unnecessary modifications to the authors' implementation. Bitwise reproducibility of model files and predictions across environments was not established.

## 10. Final Integration and Extended Reproduction Validation

Following the successful fresh clone build and smoke tests, additional experiment components were reproduced in the isolated local clone on 16–17 December 2026.

During the technical review of the unified pipeline, the California Housing uncertainty evaluation step was found to be missing after quantile model training. This was corrected in commit `372a2b9`, adding one evaluation command per seed.

The final pipeline contains 427 planned experiment commands, compared with 422 in the initial integration version.

### Extended functional validation

Selected experiment configurations were independently retrained and evaluated using the executable compiled in the fresh clone and its Python 3.12.10 environment.

| Experiment | Dataset | Validation scope | Result |
|---|---|---|---|
| Quantile regression | California Housing | Seed 42, 45 trained models and 15 evaluated configurations | PASS |
| Label noise robustness | California Housing | Seed 42, 10% label noise, 15 models | PASS |
| Label noise robustness | Covertype | Seed 42, 10% label noise, 15 models | PASS |
| Clean textbook baseline | California Housing | Seed 42, 18 final configurations | PASS |
| Clean textbook baseline | Covertype | Seed 42, 18 final configurations | PASS |
| Textbook baseline robustness | California Housing | Seed 42, 10% label noise, two final configurations | PASS |
| Textbook baseline robustness | Covertype | Seed 42, 10% label noise, two final configurations | PASS |
| Post-hoc probability calibration | Covertype | Seed 42, LightGBM and ToaD, before and after calibration | PASS |
| Pareto and penalty ablation analysis | California Housing | Regeneration using retained five-seed aggregate results | PASS |
| Pareto and penalty ablation analysis | Covertype | Regeneration using retained five-seed aggregate results | PASS |

The reproduced training and evaluation results were compared against the corresponding original experimental results. All compared result tables from the selected retraining experiments matched exactly at the parsed numerical and tabular level.

Some California Housing result files were also byte-identical to their original counterparts. Exact numerical equality does not necessarily imply byte-identical CSV serialization, model files or generated figures.

The Pareto and penalty ablation analyses were regenerated using the retained aggregate results for both datasets. These tests validate the analysis components without requiring additional model training.

### Additional validation workload

| Experiment | Training runs |
|---|---:|
| Fresh clone smoke tests | 4 |
| California Housing quantile regression | 45 |
| Label noise robustness, both datasets | 30 |
| Clean textbook baseline, both datasets | 74 |
| Textbook baseline robustness, both datasets | 10 |
| Covertype probability calibration | 2 |
| **Total** | **165** |

The textbook baseline training counts include feature-ranking models, validation models and final model refitting.

These additional training runs were performed for integration validation and are separate from the historical experimental workload reported in Sections 5 and 6. Their complete elapsed training and evaluation times were not aggregated into the historical compute totals.

All additional validation runs used CPU-based training. GPU usage remained zero.

### Preservation of original results

The extended validation was performed in an isolated local clone to avoid overwriting the original experiment artifacts.

The regenerated Pareto and ablation artifacts were restored to their original tracked versions after comparison. Both the source repository and the isolated clone had clean Git working trees following the functional validation.

The original experimental results were retained for the final submission.

### Final reproduction status

The integrated repository provides a single-command entry point for both datasets and all experimental tasks, using fixed seeds 42–46 and pinned direct Python dependencies.

The following aspects have been validated:

- Fresh Python environment installation and dependency consistency.
- Clean compilation of the CPU-based LightGBM-ToaD executable.
- Dataset generation for both datasets.
- Basic LightGBM and ToaD training and evaluation.
- Selected uncertainty, robustness, textbook baseline and calibration experiments.
- Pareto-front and penalty ablation analysis for both datasets.
- Dry-run execution planning for 427 commands.
- Preservation of existing experimental results.
- Documentation references to all 60 explicitly referenced Python scripts in the experiment README.

A complete uninterrupted execution of `bash run_all.sh` from a fresh clone has not been performed. The extended functional tests cover selected configurations and experiment components rather than every configuration across all five seeds.

The full analysis-only pipeline has not been independently executed from a fresh clone containing all required local experiment artifacts.

Fresh clone validation was conducted on Windows using Git Bash. Equivalent end-to-end validation on Linux or WSL has not been completed.

The reported memory measurements represent estimated model storage requirements rather than measured runtime memory consumption.

The historical compute measurements remain unchanged. Complete project wall-clock time, CPU core-hours and energy consumption were not measured.

**Final GPU usage: 0 GPU-hours.**
