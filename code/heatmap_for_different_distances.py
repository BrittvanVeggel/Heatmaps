import geopandas as gpd
from math import floor
import matplotlib.pyplot as plt
import os
import pandas as pd
from shapely import union_all
from tqdm.notebook import tqdm
import time

from settings_any_input import *
from heatmap_visualize import *
from load_data_hms import *
import dominance_tools as dt

dists = [100, 250, 750, 1000]

def assign_clusters(df_pop, dist):
    def cluster_xy(xy, dist):
        from sklearn.cluster import DBSCAN

        dbscan = DBSCAN(eps=2*dist, min_samples=1)
        dbscan.fit(xy)
        return dbscan.labels_

    a = pd.Series(cluster_xy(df_pop[['X','Y']].to_numpy(), dist))
    b = a.value_counts().index
    cluster_ranking = dict(zip(b, range(len(b))))
    return a.map(cluster_ranking)

# Apply DBScan if this has not yet been calculated
if os.path.exists(PATH_FOR_DATA+'df_pop_clustered_for_different_distances.parquet'):
    print('I dont need to apply DBScan to cluster the population data for the different distances')
    df_pop = gpd.read_parquet(PATH_FOR_DATA+'df_pop_clustered_for_different_distances.parquet')
else:
    print('I need to apply DBScan to cluster the population data for the different distances')
    df_pop = gpd.read_file('../data/population_points_subclustered.geojson')
    ##### Create clusters for different distances 
    df_pop['X'] = df_pop.geometry.x
    df_pop['Y'] = df_pop.geometry.y

    for dist in dists:
        df_pop['cluster_order_'+str(dist)] = assign_clusters(df_pop, dist)
    
        print('for distance ', dist)
        print('number of clusters: ', len(df_pop['cluster_order_'+str(dist)].unique()))
        print('sizes largest clusters: ', df_pop['cluster_order_'+str(dist)].value_counts().head().to_dict())
        print('occurences clusters with 1/2/3 points: ', df_pop['cluster_order_'+str(dist)].value_counts().value_counts().sort_index().head(3).to_dict())

    df_pop.to_file(PATH_FOR_DATA+'df_pop_different_clusters.geojson')

# Remove distances that have already been calculated
# for dist in dists:
#     if os.path.exists(PATH_FOR_DATA+'input_sets/heatmaps/dist_'+str(dist)+'/heatmap_info__dist_'+str(dist)+'.csv'):
#         print('I have already calculated the results for distance ', dist)
#         dists = [d for d in dists if d!=dist]

# Calculate distances that remain :)
print('Distances that will be calculated', dists)    
for dist in dists:#tqdm(dists):
    hm_info = pd.DataFrame()

    pop_d = dict()
    col='cluster_order_'+str(dist)
    # col='cluster_order'

    for c in tqdm(sorted(df_pop[col].unique(), reverse=True)):

        #create temporary population dataframe
        # df_pop_temp = df_pop[df_pop[col]==c].reset_index()
        len_pop = sum(df_pop[col]==c)
        area = union_all(df_pop[df_pop[col]==c].buffer(buf_opt)).area/(1000**2)

        #generate the heatmap
        s_hm = time.time() 
        hm = polyg_heatmap(c, df_pop[df_pop[col]==c].reset_index(), pop_pts_index=True, col=col, buf_opt=dist)
        e_hm = time.time()
        # del df_pop_temp
        
        #indicate dominated points
        s_dm = time.time()
        hm['pop_pts_set'] = hm.pop_pts_index.apply(set)
        hm['area'] = hm.geometry.area
        hm = hm.sort_values('area', ascending=False)
        hm['nondom_select'] = ~dt.mark_dominated_bitmask_vectorized(hm.pop_pts_set, later_equal_dominates=True)
        e_dm = time.time()
        size_nondom = sum(hm.nondom_select)
        
        #generate the gridded heatmap
        s_gp = time.time()
        grid_hm = find_gridpoints_hm(hm, gridstep=GRIDSTEP)
        e_gp = time.time()
        hm['grid_element'] = False
        hm.loc[grid_hm['index'].to_list(), 'grid_element'] = True
        size_grid = sum(hm.grid_element)
        del grid_hm

        #save regular heatmap
        hm['cluster'] = c
        # hm.pop_pts_index = hm.pop_pts_index.astype(str).str.replace(r'[\[\]]', '', regex=True)
        hm.drop(['pop_pts_set','area'], axis=1, inplace=True)
        hm.to_parquet(PATH_FOR_DATA+'input_sets/heatmaps/dist_'+str(dist)+'/heatmap_dist_'+str(dist)+'_cluster_'+str(c)+'.parquet')
        # hm.to_parquet(PATH_FOR_DATA+'input_sets/heatmaps/heatmaps_'+str(c)+'.parquet')
        size_hm = len(hm)
        del hm

        #save heatmap info    
        hm_info = pd.concat([hm_info, pd.DataFrame({'Cluster':[c],
                                                    'distance':[dist],
                                                    'time_hm':[e_hm-s_hm], 
                                                    'time_dom':[e_dm-s_dm],
                                                    'time_grid':[e_gp-s_gp],
                                                    'size_pop':[len_pop],
                                                    'size_area': [area], 
                                                    'size_hm':[size_hm],
                                                    'size_hm_nondom': [size_nondom],
                                                    'size_hm_grid':[size_grid]
                                                    })], 
                            ignore_index=True)
        import gc
        gc.collect()

        # if (c%20==0) or (c in [df_pop.cluster_order.max(),0]):
        hm_info.to_csv(PATH_FOR_DATA+'input_sets/heatmaps/dist_'+str(dist)+'/heatmap_info_'+str(dist)+'.csv')
    #     hm_info.to_csv(PATH_FOR_DATA+'input_sets/heatmaps/dist_'+str(dist)+'/heatmap_info__dist_'+str(dist)+'.csv')
    # hm_info.to_csv(PATH_FOR_DATA+'input_sets/heatmaps/dist_'+str(dist)+'/heatmap_info__dist_'+str(dist)+'.csv')



