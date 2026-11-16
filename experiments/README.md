# Instructions & explanations

## Implementation

To implement Boosted Trees on a Diet (ToaD) we made some adaptations to the LightGBM framework. We included a new penalizer in the serial tree learner; see the `mrf_` pointer enabled functions in `src/treelearner/serial_tree_learner.cpp` for details.
Moreover, we added various helper functionalities that are implemented in `src/treelearner/memory_restricted_forest.hpp`.

## Experiments

The `experiments` folder provides the means to fetch the datasets tested, and run the Trees on a Diet (`ToaD`) variant.
The steps are split to allow short runtimes.
Instead of manual scripts, we use a unified cross-platform automation script `run_task.sh` located at the **repository root** (handles virtual environment, `requirements.txt`, training, and evaluation automatically).
Prerequisites to build the project can be found in the [LightGBM documentation](https://lightgbm.readthedocs.io/en/latest/Installation-Guide.html).
Depending on your system, training and evaluating the different model configurations might take several hours to days!
We recommend to use some high performance computing resources if available to optimize the grid search for reproduction of the results presented in the paper. Respective Slurm scripts can be found in the `hpc` folder.

### Getting Datasets

`python/get_datasets.py` downloads the datasets. The files are stored in `experiments/data` having an 80/20 training/testing split (this is also handled automatically by `run_task.sh`).

### Running `ToaD`

From the **repository root**, run the unified task script with your LightGBM binary path and dataset name:
```bash
./run_task.sh "../Release/lightgbm.exe" california_housing
```


### Running experiments with five seeds

The script `run_seeds.sh` runs the experiments using seeds 42, 43, 44, 45, and 46.

Run from the repository root:

```bash
bash run_seeds.sh ./lightgbm covtype
```
For California Housing:

```bash
bash run_seeds.sh ./lightgbm california_housing
```


Each seed uses a separate 80/20 train-test split. Models and evaluation results are stored in separate seed-specific directories. 