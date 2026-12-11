import matplotlib.pyplot as plt
import numpy as np
import pandas as pd   
import geopandas as gpd
from tqdm import tqdm
 
from dynamic_programming import *
# from settings_any_input import *
from settings_road import *
from basic_usefull_functions import *

import time


CASENAME = 'hm_input_roads_500_125_'
DRIVEWAY_DIST=125

optimal_coverage = pd.read_csv('../results/'+CASENAME+'optimal_coverage.csv', sep = ';')  
# df_pop = gpd.read_parquet(PATH_FOR_DATA+'df_pop_temp_subclustered.parquet')
PATH_FOR_INPUTSET = PATH_FOR_DATA+'input_sets/road_hm/maxdist_'+str(buf_opt)+'/hm_dd_'+str(int(DRIVEWAY_DIST))+'/'
df_pop = gpd.read_parquet(PATH_FOR_INPUTSET+'_pop_wir_subclustered.parquet').sort_values(['road_cluster','indx'])



clust_map = {i:i for i in range(1,optimal_coverage.Cluster.max()+1)} | {i: round(0.1 * abs(i),1) for i in optimal_coverage[optimal_coverage.Cluster<0].Cluster.unique()}
optimal_coverage.Cluster = optimal_coverage.Cluster.map(clust_map)
# df_pop.cluster_order = df_pop.cluster_order.map(clust_map)
df_pop.cluster_order = df_pop.road_cluster.map(clust_map)


# df_pop = gpd.read_file(PATH_FOR_RESULTS+CASENAME+'_'+'_final_pop_set.geojson', driver = 'GeoJSON')

import sys
print(sys.getrecursionlimit())
sys.setrecursionlimit(2000)
print(sys.getrecursionlimit())

optimal_coverage, df_cov, M, tot_pop = tune_data(optimal_coverage, path_pop = df_pop)

s = time.time()
memo, par = allocate_optimally(sum([k for i,k in M.items() if i!=max(M.keys())])+1, optimal_coverage, df_cov, M)
f = time.time()
# memo = pd.read_csv('../results/memo_final_grid_heatmaps_100_only_nondom.csv')
# memo['inp'] = list(zip(memo['Unnamed: 0'],memo['Unnamed: 1']))
# memo['oup'] = list(zip(memo['coverage'],memo['nr_wells_last_cluster']))
# memo = dict(zip(memo.inp,memo.oup))



print(f-s, ' seconds runtime to find the optimal allocation')
if SAVE_MEMO:
    df = create_df_from_memo(memo, save=True, name=CASENAME)
#
    
df_sol = create_df_sol(memo, optimal_coverage, save=True, name=CASENAME, nr_wells= range(1,max(memo.keys())[1], 1))
if PLOT_FINAL_PARETO:
    plot_pareto(par, percentage=True, tot_pop=tot_pop)
    plot_pareto(par, percentage=False, tot_pop=tot_pop)
