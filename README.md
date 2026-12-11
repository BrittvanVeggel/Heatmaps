# Heatmaps for the Maximal Covering Location Problem

Code accompanying the paper **Heatmaps for Maximum Coverage Facility Location Optimization** by Van Veggel, B. W. J. R., Den Hertog, D., Gromicho, J. A. S. Submitted to Manufacturing & Service Operations Management, 2026.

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

## Acknowledgements

The MCLP optimisation model in `code/optimization_models.py` is adapted from the
[WaterWellAccess](https://github.com/valentijnstienen/WaterwellAccess) repository by Valentijn Stienen. We thank him for making
his code available.
## Data

The data is not included in this repository, but all sources are publicly available.

| Data | Source |
|---|---|
| Population (demand points) | WorldPop: Bondarenko, M., Kerr, D., Sorichetta, A. and Tatem, A.J. (2020). *Census/projection-disaggregated gridded population datasets, adjusted to match the corresponding UNPD 2020 estimates, for 51 countries across sub-Saharan Africa using building footprints.* University of Southampton. [doi:10.5258/SOTON/WP00683](https://doi.org/10.5258/SOTON/WP00683) |
| Road network (road-based heatmaps) | [OpenStreetMap](https://www.openstreetmap.org) contributors, retrieved with [OSMnx](https://github.com/gboeing/osmnx) (Boeing, 2025) |
| Administrative boundaries (figures) | [GADM](https://gadm.org) version 4.1, Sudan |
| [Existing water points] | Data shared with us by the Netherlands Red Cross, not public. |

The case study covers West Darfur, Sudan. Place the data in a `data/` folder next to `code/` and `experiments/`, or change `PATH_FOR_DATA` in the settings files.

## Citation

If you use this code, please cite:

> [Van Veggel, B. W. J. R., Den Hertog, D., Gromicho, J. A. S.] ([2026]). [Heatmaps for the Maximal Covering Location Problem]. *[Submitted to Manufacturing & Service Operations Management]*.

## License

This project is licensed under the MIT License.
