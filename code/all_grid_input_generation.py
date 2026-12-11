import dominance_tools as dt
import geopandas as gpd
from math import floor
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import union_all
from tqdm import tqdm
import time

from settings_any_input import *
from heatmap_visualize import flatten,invert_dictionary_with_lists_as_values

df_pop = gpd.read_parquet(PATH_FOR_DATA+'df_pop_temp_subclustered.parquet')
buf_opt = 500

def coordinate_input(i, df_pop,spacing,type_coord='grid', pop_pts_index=True, calc_mean_dist=False, buf_opt=buf_opt, col = 'cluster_order'): 
    """returns a polygon based input set 
       i              : the solution number or cluster number  
       df_sol         : geodataframe of solutions or emty list
       df_pop         : geodataframe of population data
       max_size_clust : maximum size of a cluster 
       solution       : true if generating a heatmap for solution, false if generating heat map for entire cluster
       pop_pts_index  : true to include a list of population points covered by a heatmap polygon in the dataframe
       calc_mean_dist : true to include mean distance for all covered households of a polygon to polygon
       buf            : buffer around households"""
    from shapely import polygonize, union_all, Point
    from math import floor
    
    def generate_grid_in_polygon(spacing, polygon, crs_ = 32634):
        ''' This Function generates evenly spaced points within the given 
            GeoDataFrame. The parameter 'spacing' defines the distance between 
            the points in coordinate units. 
        '''
        # Square around the country with the min, max polygon bounds
        minx, miny, maxx, maxy = polygon.bounds
        # Now generate the entire grid
        x_coords = list(np.arange(np.floor(minx), int(np.ceil(maxx)), spacing))
        y_coords = list(np.arange(np.floor(miny), int(np.ceil(maxy)), spacing))
        grid = [Point(x) for x in zip(np.meshgrid(x_coords, y_coords)[0].flatten(), np.meshgrid(x_coords, y_coords)[1].flatten())]
        grid_df = gpd.GeoDataFrame(geometry = grid, crs=crs_)
        # Only use points that are within the specified polygon
        extracted_grid = gpd.clip(grid_df, polygon)
        extracted_grid = extracted_grid.reset_index(drop=True)
        extracted_grid['x'] = extracted_grid.geometry.apply(lambda g: g.x)
        extracted_grid['y'] = extracted_grid.geometry.apply(lambda g: g.y)
        return (extracted_grid)   
 
    def coord_dict(gdf):
        return {i:(x,y) for i,x,y in zip(gdf.index, gdf.centroid.x, gdf.centroid.y)}

    def find_neighbors(dfa,dfb, buf_opt=buf_opt):
        """finds for each point in dfb the indexes of dfa that are within buf_opt distance 
           dfa            : geodataframe of demand points
           dfb            : geodataframe of facilities
           buf            : buffer around households"""
        from sklearn.neighbors import BallTree
        d_a = coord_dict(dfa)
        d_b = coord_dict(dfb)
        # Build the BallTree using haversine metric
        tree = BallTree(list(d_a.values()), metric='euclidean')
        # Find all points in list2 within 500 meters of points in list1
        indices = tree.query_radius(list(d_b.values()), r=buf_opt)
        if list(d_a.keys()) == list(range(len(d_a))):
            return pd.Series(indices)
        else:
            d = dict(enumerate(d_a.keys()))
            return pd.Series([[d[i] for i in l] for l in indices])

    def coverage_from_index(row, val=df_pop.VALUE.to_dict()):
        return sum([val[i] for i in row])

    def calc_mean_distances(df_pop, hm, buf_opt=buf_opt):    
        from scipy.spatial import cKDTree
        from collections import defaultdict

        kd_tree1 = cKDTree(coord_list(df_pop))
        kd_tree2 = cKDTree(coord_list(hm))

        dm = kd_tree2.sparse_distance_matrix(kd_tree1, max_distance=buf_opt, output_type='ndarray')

        # Step 1: Group the last components by the first component of each tuple
        grouped_values = defaultdict(list)
        # Group by the first element (tup[0]) and collect the last element (tup[2])
        for tup in dm:
            grouped_values[tup[0]].append(tup[2])
        return [np.mean(grouped_values[i]) for i in hm.index]

    def needed_cluster_dictionaries(df_pop, bc):
        import itertools as it
        buff_clusts = {i: df_pop.loc[bc &(df_pop.subcluster_==i)].geometry.buffer(500).to_list() for i in df_pop[bc].subcluster_.unique()}
        buff_unions   = {i: union_all(buff_clusts[i]) for i in buff_clusts.keys()}

        overlapping_areas = {i: union_all([buff_unions[j] for j in buff_unions.keys() if j!=i]).intersection(buff_unions[i]) for i in buff_unions.keys()}
        overlapping_areas = {(i,j): overlapping_areas[i].intersection(overlapping_areas[j]) for i,j in it.product(overlapping_areas.keys(),overlapping_areas.keys()) if (i!=j)}
        overlapping_areas = {a : b for a,b in overlapping_areas.items() if not b.is_empty and a[0]>a[1]}
        return buff_clusts, buff_unions, overlapping_areas

    def potential_locations_kmeans(df, buf_range):
        from sklearn.cluster import KMeans
        
        if len(df)==1:
            pts = df.geometry.to_list()
        elif len(df)==2:
            pts = [union_all(df.geometry).centroid]
        else:
            buf = union_all(df.buffer(buf_range))
            num_facilities = round(buf.area/(500*500) + 0.5)
        
            k=1
            while num_facilities > len(df):
                num_facilities = round(buf.area/((1+k*0.1)*500*500) + 0.5)
                k=k+1
            
            # Prepare coordinates
            coords = df[['X', 'Y']].to_numpy()

            # Apply KMeans with population as weight
            kmeans = KMeans(n_clusters=num_facilities, n_init='auto')
            kmeans.fit(coords, sample_weight=df.VALUE)

            # Extract centroids (proposed new facility locations)
            pts = [Point(c) for c in kmeans.cluster_centers_]
        return gpd.GeoDataFrame(geometry= pts, crs=df.crs)
    
    def potential_locations_grid(df, spacing, buf_range):        
        if len(df)==1:
            return gpd.GeoDataFrame({'geometry':df.geometry.to_list(), 'x':df.geometry.x.to_list(), 'x':df.geometry.y.to_list()})
        elif len(df) in [2,3]:
            pt = union_all(df.geometry).centroid
            return gpd.GeoDataFrame({'geometry':[pt], 'x':[pt.x], 'x':[pt.y]})

        else:
            polygon = union_all(df.buffer(buf_range))        
            return generate_grid_in_polygon(spacing, polygon, crs_ = 32634)
    
    if type_coord == 'grid':
        clust_split = potential_locations_grid(df_pop, spacing, buf_opt)
    elif type_coord == 'kmeans':
        clust_split = potential_locations_kmeans(df_pop, buf_range=buf_opt)
         
    clust_split = clust_split[~clust_split.geometry.is_empty]
    clust_split.drop_duplicates(inplace=True, ignore_index=True)

    if pop_pts_index:
        clust_split['pop_pts_index'] = find_neighbors(df_pop[df_pop.cluster_order==floor(i)],clust_split)
        clust_split['coverage'] = clust_split.pop_pts_index.map(coverage_from_index)
        clust_split.pop_pts_index = clust_split.pop_pts_index.apply(sorted)
    else:
        temp_series = find_neighbors(df_pop[df_pop.cluster_order==floor(i)],clust_split)
        clust_split['coverage'] = temp_series.map(coverage_from_index)
        
    clust_split = clust_split[clust_split.coverage>0].reset_index(drop=True)
    if calc_mean_dist:
        clust_split['mean_dist'] = calc_mean_distances(df_pop.loc[relv_pop], clust_split)
    return clust_split   
    
grd_info = pd.DataFrame()

col='cluster_order'
gridstep = 250
type_c = 'grid'

pop_d = dict()

# df_pop = df_pop[df_pop.cluster_order<0]
# df_pop.cluster_order = 0


CLUSTERS = sorted(df_pop.cluster_order.unique(), reverse=False)
print(CLUSTERS)


for c in tqdm(CLUSTERS):
    #create temporary population dataframe
    df_pop_temp = df_pop[df_pop[col]==c].reset_index()
    pop_d = pop_d | dict(zip(df_pop_temp.id,df_pop_temp.index))

    #generate the coordinate set
    s_hm = time.time() 
    grid = coordinate_input(c,df_pop_temp,gridstep,type_coord=type_c, pop_pts_index=True, calc_mean_dist=False, buf_opt=buf_opt, col = col)
    e_hm = time.time()

    #indicate dominated points
    s_dm = time.time()
    grid['pop_pts_set'] = grid.pop_pts_index.apply(set)
    grid['nondom_select'] = ~dt.mark_dominated_bitmask_vectorized(grid.pop_pts_set, later_equal_dominates=True)
    e_dm = time.time()
    
    #save grid heatmap
    grid['cluster'] = c 
    grid.drop(['pop_pts_set'], axis=1, inplace=True)
    grid.to_parquet(PATH_FOR_DATA+'input_sets/'+type_c+'/'+type_c+'_'+str(c)+'.parquet')
    size_grid = len(grid)
    size_after_dom = (grid.nondom_select).sum()
    grid = gpd.GeoDataFrame()
    
    #save population
    df_pop_temp.drop(['index','cluster'], axis=1, inplace=True)
    #save heatmap info    
    grd_info = pd.concat([grd_info, pd.DataFrame({'Cluster':[c],'time_coord':[e_hm-s_hm],
                                                'time_dom':[e_dm-s_dm], 
                                                'size_pop':[len(df_pop_temp)], 
                                                'size_grid':[size_grid],
                                                'size_after_dom':[size_after_dom],
                                                'size_area': [union_all(df_pop_temp.buffer(buf_opt)).area/(1000**2)]})], 
                        ignore_index=True)
    if (c%20==0) or (c in [df_pop.cluster_order.max(),0]):
        grd_info.to_csv(PATH_FOR_RESULTS+type_c+'_info_generation.csv')
    
df_pop['id_temp'] = df_pop.index
df_pop.id_temp = df_pop.id_temp.map(pop_d)
df_pop.to_parquet(PATH_FOR_DATA+'df_pop_temp_index_'+type_c+'.parquet')




    
# def find_dominated_pts(hm1):
#     def find_relevant_indexes(hm):
#         #first elements')
#         first_elts = list(hm.pop_pts_index.apply(lambda l:l[0]))
#         #dictionary of waterpoints per population point')
#         d = hm.pop_pts_index.to_dict()
#         d2 = invert_dictionary_with_lists_as_values(d)
#         d2 = {k:set(v) for k,v in d2.items()}
#         #dict of points with lengths')
#         lens_index = {l:set(hm.loc[hm.nr_cov > l].index) for l in hm.nr_cov.unique()}
#         return {i:list(d2[e].intersection(lens_index[length])) for i,e,length in (zip(hm.index,first_elts,hm.nr_cov))}#, total=len(hm)
#
#     def find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm):
#        #if we leave out sets with a certain coverage, do we still cover all population points?
#         a = set(flatten(hm.pop_pts_index))
#         for i in sorted(hm.nr_cov.unique()):
#             c = set(flatten(hm[hm.nr_cov > i].pop_pts_index))
#             if len(c) != len(a):
#                 return i-1
#
#     def test_if_pts_are_dominated(hm, highest_cov_nr):
#         hm.sort_values('nr_cov', ascending=False,inplace=True)
#         #filter out irrelevant sets (largest sets (they cant be dominated) and the sets for which we know they are dominated)
#         b_already_dom = hm.nr_cov<=highest_cov_nr
#         b_not_large_sets = hm.nr_cov<hm.nr_cov.max()
#         b_filt = ~b_already_dom & b_not_large_sets
#         #prepare the results dictionary
#         results = {i:False for i in hm[~b_not_large_sets].index} | {j:True for j in hm[b_already_dom].index}
#         #iterate over the
#         for i,st,sets in (zip(hm[b_filt].id,
#                                  hm[b_filt].set_cov,
#                                  hm[b_filt].sets)): #, total=sum(b_filt)
#             #assume that the heat map location is not dominated, untill we can find one set that is not.
#             results[i] = False
#             for set_j in hm.loc[sets,'set_cov']:
#                 if st.issubset(set_j):
#                     results[i] = True
#                     break
#         return pd.Series(results)
#
#     highest_cov_nr = find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm1)
#     d = find_relevant_indexes(hm1.loc[hm1.nr_cov>highest_cov_nr])
#     d = d | {i:[] for i in hm1.loc[hm1.nr_cov<=highest_cov_nr].index}
#
#     # print('setting set_cov')
#     hm1['set_cov'] = hm1.pop_pts_index.apply(set)
#
#     # print('saving the relevant indexes to the heatmap')
#     hm1['id'] = hm1.index
#     hm1['sets'] = hm1.id.map(d)
#
#     # print('actual test of domination of points')
#     hm1['dominated']= test_if_pts_are_dominated(hm1, highest_cov_nr)
#     return hm1.dominated
#
