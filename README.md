# Heatmaps for the Maximal Covering Location Problem

Code accompanying the paper **[paper title]** by [authors] ([journal, year]).

The paper introduces heatmaps: a way to reduce the set of candidate locations for large-scale Maximal Covering Location Problems (MCLP) while preserving solution quality. The methods are applied to water point placement in West Darfur.

## Repository structure

| Folder / file | Content |
|---|---|
| [`code/`](code/) | Python code: input set generation (grid, Euclidean heatmap, gridded heatmap, road heatmap, distance heatmap), removal of dominated candidates, the MCLP model, dynamic programming and the improvement method. See the [code README](code/README.md). |
| [`experiments/`](experiments/) | Notebooks that produce the figures and numerical experiments of the paper. See the [experiments README](experiments/README.md). |
| `environment.yml` | Conda environment used for the experiments (Python 3.10). |

## Installation

```bash
conda env create -f environment.yml
conda activate heatmaps
```

The optimisation models require **Gurobi** with a valid license (free for academic use).

## Workflow

1. Generate the input sets of candidate locations (`code/`).
2. Remove dominated candidates.
3. Solve the MCLP per cluster with `code/main_any_input*.py`.
4. Combine the clusters with dynamic programming (`experiments/dynamic_programming_applied.py`).
5. Optionally improve the solutions (`code/improve_coord_solutions_2.py`).
6. Analyse the results and create the figures with the notebooks in `experiments/`.

## Data

The data is not included in this repository. [Describe the data sources here, e.g. population data and water point locations for West Darfur, and where to obtain them.]

## Citation

If you use this code, please cite:

> [Authors] ([year]). [Paper title]. *[Journal]*.

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
