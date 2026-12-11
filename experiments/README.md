# Experiments

These notebooks and scripts contain the figures and numerical experiments of the heatmap paper. Most notebooks analyse the results produced by the scripts in `code/` (input sets, coverage curves, runtimes), read from `../results/` and `../data/`. Figures are saved to `../results/numerical_plots/`, `../results/methods_images/` or `../results/`, and LaTeX tables are printed in the notebook output.

## How to run

1. Run the scripts in `code/` first to generate the input sets and solve the MCLP per cluster.
2. Several notebooks import functions from `code/`. Add the following to the first cell of a notebook, or start Jupyter with `code/` on your Python path:

   ```python
   import sys
   sys.path.append('../code')
   ```

## Overview

### Methods illustrations
| File | Content | Figures saved |
|---|---|---|
| `algorithm images Methods section.ipynb` | Illustrations for the methods section: study area, step-by-step construction of the Euclidean heatmap, road heatmap and distance heatmap, gridding, domination and the improvement step | `DATA_*`, `EHM_*`, `RBCHM_*`, `DHM_*`, `GRIDDED_*`, `NONDOM_*`, `IMPROVE_*` |

### Experiments: generating results
| File | Content | Output |
|---|---|---|
| `heatmap for different distances - experiment.ipynb` | Generates Euclidean heatmaps for different covering distances and records their sizes and runtimes | `heatmap_info_experiments_.csv`, `ehm_cluster_sizes_for_diff_distances.csv` |
| `dynamic_programming_applied.py` | Combines the per-cluster coverage curves of a run into one coverage curve for the whole region using dynamic programming (set `CASENAME` at the top of the script) | `different_solutions_<CASENAME>.csv`, memo file |

### Experiments: analysis and figures
| Notebook | Topic | Figures saved |
|---|---|---|
| `analysis inputsets sizes.ipynb` | Size of the heatmap input sets compared to the grid, reduction by domination, and gridded heatmaps | `SIS_*` |
| `analysis heatmap for different distances.ipynb` | Euclidean heatmap for different covering distances: size, runtime and population density, including regression | `ehm_all_*` |
| `Analysis road heatmaps.ipynb` | Examples and sizes of the road heatmap, gridded heatmap and non-dominated sets | `ex_nondom_*`, `ex_gridded_hm_*`, `total_road_heatmap*` |
| `Analysis road heatmaps for different distances.ipynb` | Road heatmap for different (driveway) distances: cluster formation, sizes and runtimes | `RHM_*`, `full_road_heatmap_maxdist_*` |
| `analysis rbchm input.ipynb` | Coverage curves when using the road heatmap as input set | `RBCHM_coverage_curve_500_50`, `RBCHM_coverage_curve_500_125` |
| `experiments for distance heatmap.ipynb` | Distance heatmap experiments | `dhm_*` |
| `analysis quality solutions.ipynb` | Quality of the solutions: coverage curves of the different input sets compared to the grid | `QUAL_*`, `grid_vs_echm*` |
| `Analysis improvement method.ipynb` | The improvement method: gain in coverage, distances moved and runtimes | `IMPROV_*` |

## Requirements

Same environment as the code (see `environment.yml` in the root of the repository). Gurobi is not needed for these notebooks.

## Data

The results and data files read by these notebooks are not included in this repository. Paths are relative to this folder (`../results/`, `../data/`); adjust them if you store the files elsewhere.
