# Code

Python code for the heatmap paper: generating reduced candidate location sets ("heatmaps") for the Maximal Covering Location Problem (MCLP) and solving the MCLP on them. The case study is water point placement in West Darfur.

## Workflow

1. **Generate an input set** of candidate locations, either a regular grid (baseline) or one of the heatmap variants.
2. **Remove dominated candidates.** A candidate is dominated if another candidate covers at least the same population points.
3. **Solve the MCLP per cluster** with Gurobi, for an increasing number of facilities, which gives a coverage curve per cluster.
4. **Combine the clusters** with dynamic programming into one coverage curve for the whole region.
5. **Improve the solutions** by moving each chosen location to a better nearby location.

Each script reads its settings from a `settings_*.py` file. Change the settings there rather than in the scripts.

## Files

### Data loading
| File | Description |
|---|---|
| `load_data_hms.py` | Loads population data and solution/result files into (Geo)DataFrames |

### Input set generation
| File | Description |
|---|---|
| `all_grid_input_generation.py` | Regular grid of candidate locations (baseline input set) |
| `heatmap_visualize.py` | Core functions for the (Euclidean) heatmap, the road heatmap, grids within polygons, and visualisation |
| `gridded_heatmaps.py` | Gridded heatmaps: heatmap cells represented by grid points |
| `gridded_heatmaps_for_different_distances.py` | Gridded heatmaps for different covering distances |
| `heatmap_for_different_distances.py` | Heatmaps for different covering distances |
| `road_heatmap_2.py` | Road heatmap: candidate sets based on road catchment areas |
| `distance_hm.py` | Distance heatmap within a polygon around a solution |

### Reduction and clustering
| File | Description |
|---|---|
| `dominance_tools.py` | Fast detection of dominated candidates (subset dominance on coverage sets; uses Numba) |
| `subclustering_hm_AC.py` | Splits large population clusters into smaller subclusters |

### Optimisation
| File | Description |
|---|---|
| `optimization_models.py` | The MCLP model in Gurobi |
| `main_any_input.py` | Solves the MCLP per cluster for a chosen input set and saves coverage curves, runtimes and model sizes |
| `main_any_input_subclusters.py` | As above, for subclustered input |
| `main_any_input_rds.py` | As above, for road heatmap input |
| `dynamic_programming.py` | Combines the coverage curves of all clusters into one optimal allocation of facilities across clusters |

### Solution improvement
| File | Description |
|---|---|
| `improve_coord_solutions.py` | Improves found solutions per cluster by replacing each chosen location with the best candidate within a given radius, taking into account the population already covered by the other locations |

### Settings and utilities
| File | Description |
|---|---|
| `settings_any_input.py` | Settings for `main_any_input*.py`: input type (`grid`, `heatmaps`, `heatmap_grids`, `kmeans`), grid step, covering distance, MIP gap, paths |
| `settings_input.py` | Settings for heatmap generation |
| `settings_road.py` | Settings for the road heatmap and `main_any_input_rds.py`: covering distance, driveway distance, MIP gap, paths |
| `settings_improve.py` | Settings for the solution improvement step |
| `basic_usefull_functions.py` | General helper functions |

## Requirements

See `environment.yml` in the root of the repository. The optimisation scripts need **Gurobi** with a valid license (free for academics).

## Data

Paths to data and results are set in the settings files (`PATH_FOR_DATA`, `PATH_FOR_RESULTS`) and default to `../data/` and `../results/`. The data is not included in this repository.
