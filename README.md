# DFAOD

Reference implementation for **Exploring Distribution-Aware Fuzzy Approximation for Outlier Detection**.

DFAOD groups samples into granular balls, combines distance and reconstruction relations, and assigns the score of each ball to its members. Higher scores indicate stronger evidence of an outlier.

| Mean over 20 datasets | ROC AUC | Average precision | F1 |
| --- | ---: | ---: | ---: |
| DFAOD | [0.815](results/main/AUC.csv) | [0.423](results/main/AP.csv) | [0.345](results/main/F1.csv) |

The [manuscript](paper/main.tex) contains the full comparison with 17 other methods. The [results guide](results/README.md) documents the CSV columns and rounding convention.

## Quick start

Use Python 3.10 or later. [environment.json](environment.json) records the CPU environment used for repository verification. [requirements.txt](requirements.txt) lists the minimum dependency versions. From the repository root, install the dependencies and run the small Glass benchmark.

```bash
python -m pip install -r requirements.txt
python run_unified_benchmark.py --dataset glass
python analyze_results.py --compare
```

Glass yields 98 granular balls, AUC 0.650678, AP 0.071958 and F1 0.064516. To display the published DFAOD results and check the data and tables, run the following commands.

```bash
python analyze_results.py
python -m unittest discover -s tests -v
```

## Run experiments

| Experiment | Command |
| --- | --- |
| Fixed setting on all 20 datasets | `python run_unified_benchmark.py` |
| Two datasets | `python run_unified_benchmark.py --dataset glass cardio` |
| Compare saved runs with the published DFAOD column | `python analyze_results.py --compare` |

Omit `--dataset` to use the full [dataset list](data/datasets.csv). Large datasets can take hours on CPU and require several GB of memory. Each run writes sample scores in input order to `results/runs/<dataset>.csv`. Rerunning a dataset replaces that local file. The comparison command evaluates all saved runs. The three published CSVs stay in `results/main/`.

## Evaluation protocol

The runner and evaluation script load the [fixed settings](dfaod_fixed_params.json) through the model package at startup. The implementation uses a fixed cutoff parameter δ = 1.8 and LRM regularization λ = 0.4 (called `alpha` in the code). It combines relation sources by element-wise maximum and aggregates attributes by element-wise minimum. DFAOD is deterministic for a fixed input order and needs no training split or random seed.

The last column of each data CSV is the binary label. A value of 1 denotes an outlier. Labels enter only the evaluation step. The `contamination` setting controls the predicted outlier fraction for F1 only. F1 uses the highest-scoring ⌈0.10 × n⌉ samples. A stable ascending sort places larger original row indices last among tied scores.

## Repository contents

- [data/](data/) contains the 20 preconstructed CSV datasets and their manifest. See the [data guide](data/schemas/README.md) for field definitions, label conventions and SHA-256 verification.
- [model/](model/) implements granular-ball construction and DFAOD scoring.
- [results/](results/) contains the three comparison tables at the fixed settings.
- [notes/](notes/README.md) describes data sources, preprocessing and numerical precision.
- [paper/](paper/) contains the LaTeX source, bibliography, local class and style files, and 30 figures. With TeX Live and latexmk installed, build the manuscript from that directory.

```bash
cd paper
latexmk -pdf main.tex
```
