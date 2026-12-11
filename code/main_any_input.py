from ast import literal_eval as le
import pandas as pd
import numpy as np
import geopandas as gpd
import math
import os
import time
from gurobipy import * 
from progress.bar import Bar
from shapely.geometry import Point, Polygon, MultiPoint
from shapely.ops import unary_union
from shapely import wkt, union_all
from tqdm import tqdm
from math import sqrt
from pandarallel import pandarallel
from settings_any_input import *
pandarallel.initialize(progress_bar=True, nb_workers = NR_WORKERS)

from optimization_models import optimize_locations
from heatmap_visualize import invert_dictionary_with_lists_as_values

def pop_p_sq_km(df):
    return len(df)/(union_all(df.buffer(500)).area/ (1000**2))

from ast import literal_eval as le
def str_to_list(s):
    return le('['+s+']')

### prepare the data ###
if INPUT_NAME in ['heatmap_grids', 'heatmaps']:
    POP_INPUT_NAME = 'grid_hms'
else: POP_INPUT_NAME = INPUT_NAME

print('Working on ', CASENAME)

df_pop = gpd.read_file(PATH_FOR_DATA+'df_pop_temp_index_'+POP_INPUT_NAME+'.geojson', driver='GeoJSON')
print(df_pop.head())

### create the dataframes to save results into ###
CLUSTERS =  sorted(df_pop[df_pop.cluster_order!=0].cluster_order.unique(), reverse=False) #[df_pop.cluster_order!=0]
current_locations = []

# if os.path.exists(PATH_FOR_RESULTS+CASENAME+'_optimal_coverage.csv'):
#     optimal_coverage = pd.read_csv(PATH_FOR_RESULTS+CASENAME+'_optimal_coverage.csv', sep = ';')
#     amount_variables = pd.read_csv(PATH_FOR_RESULTS+CASENAME+'_amount_variables.csv', sep = ";")
#     runtimes = pd.read_csv(PATH_FOR_RESULTS+CASENAME+'_runtimes.csv', sep = ';')
#     CLUSTERS = list(set(CLUSTERS).difference(set(amount_variables.Cluster)))
#     print(CLUSTERS)
# else:
runtimes = pd.DataFrame(columns = ['Cluster', 'MaxNumberWaterwells', 'Runtime'])
optimal_locations = pd.DataFrame(columns = ['x', 'y', 'Cluster'])
amount_variables = pd.DataFrame(columns = ['Cluster', 'nr_pop', 'nr_wps', 'vars_used', 'pop_p_sq_km', 'runtime_mio'])
optimal_coverage = pd.DataFrame(columns = ['Cluster', 'MaxNumberWaterwells', 'Households covered', 'Coverage (%)', 'Solution_coords'])

if any([SAVE_COVERAGE_CURVES,SAVE_AMOUNT_VARIABLES,SAVE_RUNTIMES,SAVE_MEMO] ):
    if not os.path.exists(PATH_FOR_RESULTS): 
        os.makedirs(PATH_FOR_RESULTS)  
    
CLUSTERS = [i for i in CLUSTERS if i!=70]    
    
for c in tqdm(CLUSTERS):
    start= time.time()
    #make local population set
    df_pop_temp = df_pop[df_pop.cluster_order==c].set_index('id_temp').copy()
    
    #gather location set
    new_wps_filtered = gpd.read_file(PATH_FOR_INPUTSET+INPUT_NAME+'/'+INPUT_NAME+'_'+str(c)+'.GeoJSON', driver='GeoJSON')
    
    if 'nondom_select' not in new_wps_filtered.columns:
        new_wps_filtered['nondom_select'] = ~new_wps_filtered.dominated
    if ONLY_NON_DOMINANTED: new_wps_filtered = new_wps_filtered[new_wps_filtered.nondom_select].reset_index()
    
    new_wps_filtered.pop_pts_index = new_wps_filtered.pop_pts_index.apply(str_to_list)
    #change geometry type to points if needed
    if new_wps_filtered.loc[0].geometry.geom_type in ['Polygon', 'MultiPolygon']:
        new_wps_filtered['geometry']= new_wps_filtered.geometry.centroid

    #save to df_pop_temp what wells they are coverd by
    d = new_wps_filtered.pop_pts_index.to_dict()
    d2 =invert_dictionary_with_lists_as_values(d)
    d2 = d2 | {s:[] for s in list(set(df_pop_temp.index).difference(set(d2.keys())))}
    df_pop_temp['cov_well_index'] = pd.Series(df_pop_temp.index).map(d2)
    
    if len(new_wps_filtered) == 1:
        df_final = pd.DataFrame({'Cluster':[c], 'MaxNumberWaterwells':[1], "Households covered":[df_pop_temp.VALUE.sum()], 
                                 "Coverage (%)":[100], "Solution_coords":[str([(g.x,g.y) for g in new_wps_filtered.geometry])] })
        runtime=0   

    else:    
        opt_start = time.time()
        X,_,df_final = optimize_locations(df_pop_temp, new_wps_filtered, current_locations, c, PLOT_INFO=PLOT_INFO, 
                                          CHOICE=CHOICE, OBJECTIVE=OBJECTIVE, MAX_NUMBER_WELLS=MAX_NUMBER_WELLS, MIN_COVER=MIN_COVER,
                                          MIP_GAP=MIP_GAP, PLOT_PARETO=PLOT_PARETO, CASENAME=CASENAME)
        runtime = time.time() - opt_start

    # Save locations        
    optimal_coverage = pd.concat([optimal_coverage, df_final], axis = 0)
    #save variables
    amv = pd.Series(d2).apply(len).sum()
    amount_variables.loc[len(amount_variables)] = {'Cluster':c,'nr_pop':len(df_pop_temp),'nr_wps':len(new_wps_filtered),'vars_used':amv, 'pop_p_sq_km':pop_p_sq_km(df_pop_temp), 'runtime_mio':runtime}
    
    #save runtimes
    runtimes.loc[len(runtimes)] = {'Cluster':c, 'MaxNumberWaterwells':len(df_final), 'Runtime':runtime}

    if any([SAVE_COVERAGE_CURVES,SAVE_AMOUNT_VARIABLES,SAVE_RUNTIMES,SAVE_MEMO] ):      
        if SAVE_COVERAGE_CURVES:
            optimal_coverage.reset_index(drop=True, inplace = True)
            optimal_coverage.to_csv(PATH_FOR_RESULTS+CASENAME+'_optimal_coverage.csv', sep = ';')
        if SAVE_AMOUNT_VARIABLES:
            amount_variables.to_csv(PATH_FOR_RESULTS+CASENAME+'_amount_variables.csv', sep = ";")
        if SAVE_RUNTIMES:
            runtimes.to_csv(PATH_FOR_RESULTS+CASENAME+'_runtimes.csv', sep = ';')

print('************* FINISHED CALCULATING THE COVERAGE CURVES!! *************') 
    
if DYNAMIC_PROGRAMMING:
    from dynamic_programming import *
    
    optimal_coverage, df_cov, M, tot_pop = tune_data(optimal_coverage, path_pop = df_pop)
    s = time.time()
    memo, par = allocate_optimally(sum(M.values()), optimal_coverage, df_cov, M)
    f = time.time()
    print(f-s, ' seconds runtime to find the optimal allocation')
    if SAVE_MEMO:
        df = create_df_from_memo(memo, save=True, name=CASENAME)
    df_sol = create_df_sol(memo, optimal_coverage, save=True, name=CASENAME, nr_wells= range(1,max(memo.keys())[1]))
    if PLOT_FINAL_PARETO:
        plot_pareto(par, percentage=True, tot_pop=tot_pop)
        plot_pareto(par, percentage=False, tot_pop=tot_pop)    
        