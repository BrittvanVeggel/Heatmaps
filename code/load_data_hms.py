# Load packages, basic functions and data
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import intersection_all, union_all, box
from shapely.ops import Point, nearest_points

from pandarallel import pandarallel
# pandarallel.initialize(progress_bar=True, nb_workers = 6)
from settings_input import *

def flatten(lst):
    return [l for subl in lst for l in subl]
def mean(l):
    return sum(l)/len(l)
def list_to_gdf(list):
    return gpd.GeoDataFrame(pd.DataFrame({'geometry':list}), crs='32634')

def load_pop_data(path= 'Results/population_points_WD_xy_CLUSTERED.csv'):
    df_pop = pd.read_csv(path, sep = ";", index_col =0)
    df_pop = df_pop.sort_values(by = ['cluster'], inplace = False).reset_index(drop = True)
    # Order the dataframe such that the largest cluster is computed first
    order_dict = {}
    for i, cluster_num in enumerate(df_pop['cluster'].value_counts().index):
        order_dict[cluster_num] = i
    df_pop['cluster_order'] = df_pop['cluster'].map(order_dict)
    df_pop = df_pop.sort_values(by = ['cluster_order'], inplace = False).reset_index(drop = True)
    # Preprocess other columns
    df_pop['geometry'] = df_pop.apply(lambda r: Point(r.X, r.Y), axis = 1)
    return gpd.GeoDataFrame(df_pop, geometry = 'geometry', crs = 'EPSG:32634')

def load_sol_data(df_pop,path='ParetoFrontsFinal/CAP_1000_0.00001_optimal_locations.csv',  n=300):
    df_sol = pd.read_csv(path, sep=';')
    df_sol['geometry'] = df_sol.apply(lambda r: Point(r.x, r.y), axis = 1)
    df_sol = gpd.GeoDataFrame(df_sol)
    df_sol.drop(columns=['Unnamed: 0'], inplace=True)

    #find population points and density within range 
    df_sol['pop_pts_wi_range'] = df_sol.geometry.buffer(buf_opt).parallel_apply(lambda b: list(df_pop[df_pop.geometry.within(b)].index))

    np_pop = df_pop.VALUE.to_numpy()
    df_sol['pop_nr_wi_range']  = df_sol.pop_pts_wi_range.parallel_apply(lambda l: list(np_pop[l]))
    df_sol = df_sol[df_sol.pop_pts_wi_range.apply(len) != 0].reset_index(drop=True)
    df_sol['tot_pop'] = df_sol.pop_nr_wi_range.apply(sum)

    df_sol['sol']=False
    df_sol.loc[df_sol.tot_pop > df_sol['tot_pop'].sort_values(ascending=False).to_list()[n], 'sol'] = True

    #create list of shapely points 
    d = df_pop.geometry.to_dict()
    df_sol['pop_pts_geo'] = df_sol.pop_pts_wi_range.parallel_apply(lambda l: [d[i] for i in l])

    d = {}
    for i in df_sol.Cluster.unique():
        res = df_pop.loc[flatten(df_sol.loc[df_sol.Cluster==i,'pop_pts_wi_range'].to_list())].cluster_order.to_list()[0]
        d[i]=res

    df_sol['cluster_order'] = df_sol.Cluster.map(d)
    return df_sol

def load_df_res(path = 'WaterwellAccess-main/ParetoFronts/TEST_SAVING_COORDS_0.0001_optimal_coverage.csv'):
    import ast
    df_res = pd.read_csv(path, sep='\t' , index_col=0)
    df_res.Solution_coords=df_res.Solution_coords.parallel_apply(ast.literal_eval)
    return df_res

def create_df_sol(cluster, wells, df_pop, df_res, buf_opt=buf_opt):
    df_solu = list_to_gdf([Point(a,b) for a,b in df_res.loc[(df_res.Cluster==cluster) & (df_res.MaxNumberWaterwells== wells), 'Solution_coords'].to_list()[0]])
    df_solu['cluster'] = cluster
    df_solu['pop_pts_wi_range'] = df_solu.geometry.buffer(buf_opt).parallel_apply(lambda b: list(df_pop[df_pop.geometry.within(b)].index))

    np_pop = df_pop.VALUE.to_numpy()
    df_solu['pop_nr_wi_range']  = df_solu.pop_pts_wi_range.parallel_apply(lambda l: list(np_pop[l]))
    df_solu = df_solu[df_solu.pop_pts_wi_range.apply(len) != 0].reset_index(drop=True)
    df_solu['tot_pop'] = df_solu.pop_nr_wi_range.apply(sum)


    #create list of shapely points 
    d = df_pop.geometry.to_dict()
    df_solu['pop_pts_geo'] = df_solu.pop_pts_wi_range.parallel_apply(lambda l: [d[i] for i in l])
    return df_solu

def load_solution_data(c, w, df_pop, buf_opt=buf_opt, path = 'WaterwellAccess-main/ParetoFronts/TEST_SAVING_COORDS_0.0001_optimal_coverage.csv'):
    df_res = load_df_res(path)
    return create_df_sol(c,w, df_pop, df_res, buf_opt)