from ast import literal_eval as le
import geopandas as gpd
from math import floor
import numpy as np
import os
import pandas as pd
import re
from shapely import Point, union_all
from shapely.geometry import Point
from shapely.strtree import STRtree
import time
from tqdm import tqdm

from pandarallel import pandarallel
pandarallel.initialize(progress_bar=False, nb_workers = 8)

from settings_improve import *


#############################
# NumPy Utility Functions
#############################
def flatten(lst):
    return [l for subl in lst for l in subl]
def flatten_unique(lst):
    return list(set().union(*lst))
def pd_strs_to_lists(series: pd.Series) -> list:
    """
    Convert a Series of comma-separated numeric strings into lists of integers.
    Much faster than ast.literal_eval for large datasets.
    Assumes values are like '1, 2, 3' or '42'.
    """
    # If stored as strings without brackets, split and map to int
    return series.str.split(',').apply(lambda lst: np.fromiter((int(x) for x in lst if x.strip()), dtype=int))

def np_flatten(list_of_arrays):
    """
    Flatten a list of NumPy arrays into a single 1D NumPy array.

    input:
        list_of_arrays: list of np.ndarray, each containing integers
    output:
        flattened_array: np.ndarray (dtype=int)
    """
    if len(list_of_arrays) == 0:
        return np.array([], dtype=int)
    return np.concatenate(list_of_arrays)

def np_difference(a, b):
    """
    Compute the set difference (a - b) between two arrays, assuming unique values.

    input:
        a: np.ndarray (dtype=int)
        b: np.ndarray (dtype=int)
    output:
        diff: np.ndarray (dtype=int) containing elements in a not in b
    """
    if len(a) == 0:
        return np.array([], dtype=int)
    if len(b) == 0:
        return a
    return np.setdiff1d(a, b, assume_unique=True)


#############################
# Core Improvement Functions
#############################

def improve_solutions_cluster_np(hm_pol, df_sol, df_pop, c, val,radius_limit=None, calc_distance=False, col='subcluster'):
    """
    Improve all solutions for a given cluster by replacing existing points 
    with better polygons. Each population point is assigned uniquely
    (no double-counting across solutions).
    """
    # --- Preprocess heatmap polygons ---
    hm_pol_pop_idx = [np.array(l,dtype=int) for l in hm_pol.pop_pts_index]
    hm_pol_indexes = np.array(hm_pol.index)

    hm_pol_cx = np.array([geom.centroid.x for geom in hm_pol.geometry])
    hm_pol_cy = np.array([geom.centroid.y for geom in hm_pol.geometry])

    # --- Preprocess solutions ---
    df_sol_pop_idx = [np.array(l,dtype=int) for l in df_sol.pop_pts_wi_range]
    # Order solutions by total population served
    order = df_sol.index.to_numpy()    
    orig_hm_indexes = df_sol.hm_index.to_dict()
    
    np_sol_x,np_sol_y = df_sol.loc[order].geometry.x.to_numpy(), df_sol.loc[order].geometry.y.to_numpy()

    results = []

    # --- Global bookkeeping ---
    # covered_global_dict = df_sol.loc[order].pop_pts_wi_range.apply(np.array).copy(deep=True).to_dict()# union of pts covered so far
    covered_global_dict = {}
    for i, mi in enumerate(order):
        covered_global_dict[mi] = np.array(df_sol_pop_idx[i])

    for index_mi,mi in enumerate(order):
        start_time = time.perf_counter()

        sol_x = np_sol_x[index_mi]
        sol_y = np_sol_y[index_mi]

        # --- Current coverage (remove overlap globally) ---
        raw = covered_global_dict[mi] 
        covered_global = np.array(flatten_unique([v for k,v in covered_global_dict.items() if k != mi]))
        curr = np_difference(raw, covered_global)  # only those not already covered

        # --- Candidate selection ---
        if radius_limit is not None:
            dx = hm_pol_cx - sol_x
            dy = hm_pol_cy - sol_y
            distances = np.hypot(dx, dy) 
            mask = distances <= radius_limit
            subset_idx = np.where(mask)[0]
            subset_pop_idx = [hm_pol_pop_idx[i] for i in subset_idx] 
        else:
            subset_idx = np.arange(len(hm_pol_pop_idx))
            if calc_distance:
                dx = hm_pol_cx - sol_x
                dy = hm_pol_cy - sol_y
                distances = np.hypot(dx, dy)
            subset_pop_idx = hm_pol_pop_idx

        # --- Evaluate candidates ---
        coverage_candidates = np.zeros(len(subset_pop_idx), dtype=float)
        for k, pops in enumerate(subset_pop_idx):
            # Only count uncovered points
            unique_pops = np_difference(pops, covered_global)
            try:coverage_candidates[k] = val[unique_pops].sum()
            except: print(c, max(flatten(hm_pol_pop_idx)), len(val))
          
        rewrite = False  
        if len(coverage_candidates)>0:
            best_local_idx = np.argmax(coverage_candidates) 
            new_area       = subset_idx[best_local_idx]
            best_cov       = coverage_candidates[best_local_idx]  
            best_cov_pop   = subset_pop_idx[best_local_idx]
            
            new_area_index = hm_pol_indexes[new_area]
            
            new_tot_cov_pop    = hm_pol_pop_idx[new_area]
            new_single_cov_pop = np_difference(subset_pop_idx[best_local_idx], covered_global) #np_difference(new_tot_cov_pop, covered_global)
            no_longer_cov_pop  = np_difference(curr, new_single_cov_pop)
            new_covt_pop       = np_difference(new_single_cov_pop, curr)
        
            gain   = val[new_covt_pop].sum() - val[no_longer_cov_pop].sum()
            coords = (float(hm_pol_cx[new_area]), float(hm_pol_cy[new_area]))
            dist_m = distances[new_area] if calc_distance else None
            change = True 
            
            if gain <0: rewrite=True
            else: covered_global_dict[mi] = new_tot_cov_pop
            
        if (len(coverage_candidates)==0) or rewrite:   
            new_area_index = orig_hm_indexes[mi] 
            best_cov       = val[raw].sum()
            best_cov_pop   = raw
            
            new_tot_cov_pop    = raw
            new_single_cov_pop = curr
            no_longer_cov_pop  = []
            new_covt_pop       = []
        
            gain   = 0
            coords = (sol_x,sol_y)
            dist_m = 0 if calc_distance else None
            change = False


        iteration_time = time.perf_counter() - start_time

        results.append({'initial_solution':         (sol_x, sol_y),
                        'cluster':                  c,
                        'new_area_index':           new_area_index,
                        'new_area_centroid_coords': coords,
                        'init_tot_cov':             val[raw].sum(),
                        'init_single_cov':          val[curr].sum(),
                        'new_tot_cov':              val[new_tot_cov_pop].sum(),
                        'new_single_cov':           val[new_single_cov_pop].sum(),
                        'gain_cov':                 val[new_covt_pop].sum(),
                        'lost_cov':                 val[no_longer_cov_pop].sum (),
                        'improvement':              gain,
                        'init_tot_cov_pts':         raw,
                        'init_single_cov_pts':      curr,
                        'new_tot_cov_pts':          new_tot_cov_pop,
                        'new_single_cov_pts':       new_single_cov_pop,
                        'gain_cov_pts':             new_covt_pop,
                        'lost_pts':                 no_longer_cov_pop,
                        'distance_moved_m':         dist_m,
                        'change':                   change,
                        'iteration_time_sec':       iteration_time})
        
    return pd.DataFrame(results)        
 
def improve_full_solution(w,sol,coords,df,buf_opt,radius_limit=None,calc_distance=True, col='cluster', use_full=False,
                          hm_path = '../data/input_sets/heatmaps/dist_500/'):
    #create df sol for this solution
    s = time.time()
    df_sol = generate_df_sol(i=w,df=df, df_pop=df_pop, buf_opt=buf_opt)
    e = time.time()
    time_gen_sol = e-s
    
    tot_improv = pd.DataFrame()
    runtime_improv_sol = {}
    
    for c in (sol.keys()):
        temp_sol = df_sol[df_sol.cluster==c].sort_values("tot_pop", ascending=False).reset_index()
        # print(hm_path, c)
        if int(c)!=c:
            if use_full :
                hm = gpd.read_parquet(hm_path+'heatmap_dist_500_cluster_0.parquet')
                b = df_pop.cluster_order==c
                df_pop.loc[b,'id_temp'] = df_pop[df_pop.cluster_order==c].index
            else: hm = gpd.read_parquet(hm_path+'heatmap_dist_500_cluster_'+str(int(c*-10))+'.parquet')
        # if c<0: hm = gpd.read_parquet(hm_path+'heatmap_dist_500_cluster_0.parquet') c = 0
        else: hm = gpd.read_parquet(hm_path+'heatmap_dist_500_cluster_'+str(int(c))+'.parquet')
        
        temp_sol["hm_index"] = gpd.sjoin(temp_sol, hm, how="left", predicate="within")["index_right"].values
        # hm = hm.loc[temp_sol.hm_index.to_list() + list(hm[hm.nondom_select].index)]
        hm = hm[hm.nondom_select]
         
        #improve solution
        s = time.time()
        temp_pop = df_pop[df_pop.cluster_order==c].sort_values('id_temp').set_index('id_temp')
        val = temp_pop.VALUE.to_numpy()
        df_improv = improve_solutions_cluster_np(hm_pol=hm,
                                                 df_sol= temp_sol,
                                                 df_pop=temp_pop,
                                                 c=c,
                                                 val=val,
                                                 radius_limit=radius_limit,
                                                 calc_distance=calc_distance,
                                                 col=col)
        e=time.time()

        df_improv['cluster'] = c
        df_improv['total_time_cluster'] = e-s
        df_improv['time_gen_sol'] = time_gen_sol

        tot_improv = pd.concat([tot_improv, df_improv], ignore_index=True)
    return tot_improv  
    
#############################
# Additional Utility Functions
#############################

def generate_df_sol(i, df, df_pop, buf_opt):
    """
    Generate solution GeoDataFrame for one solution row in df.

    Parameters
    ----------
    i : int
        Index of the solution row in df.
    df : DataFrame
        DataFrame containing solution definitions (sol_distribution, coordinates).
    df_pop : GeoDataFrame
        Population GeoDataFrame with geometry, cluster_order, id_temp, VALUE, etc.
    buf_opt : float
        Buffer radius (in same units as df_pop CRS) for neighbor search.

    Returns
    -------
    GeoDataFrame
        Columns:
        - geometry : solution coordinates as Points
        - cluster : cluster assignment of each solution point
        - pop_pts_wi_range : list of population ids within buffer
        - pop_nr_wi_range : population values for those ids
        - tot_pop : sum of covered population
    """
    from sklearn.neighbors import BallTree
    def map_to_value(r, val):
        """Map list of ids to their population values."""
        return [val[i] for i in r]

    def coord_dict(gdf):
        """Map index to (x, y) coordinates of centroid."""
        return {i: (x, y) for i, x, y in zip(gdf.index, gdf.centroid.x, gdf.centroid.y)}

    def find_neighbors(dfa, dfb, buf_opt):
        """Find neighbors of dfb points within buf_opt distance of dfa points."""
        d_a = coord_dict(dfa)
        d_b = coord_dict(dfb)

        tree = BallTree(list(d_a.values()), metric="euclidean")
        indices = tree.query_radius(list(d_b.values()), r=buf_opt)

        d = dict(enumerate(dfa.index))
        return pd.Series([[d[i] for i in l] for l in indices])

    from shapely import union_all
    from shapely.ops import nearest_points
    # --- Step 1: Build initial df_sol ---
    sol = df.loc[i].sol_distribution
    coord = df.loc[i].coordinates

    df_sol = pd.DataFrame({"geometry": [Point(cds) for cds in coord]})
    df_sol = gpd.GeoDataFrame(df_sol, crs=df_pop.crs)
    df_sol["cluster"] = np.repeat(list(sol.keys()), list(sol.values()))

    results = []

    # --- Step 2: For each cluster, assign pop indices ---
    df_sol['pop_pts_wi_range'] = pd.Series([[]] * len(df_sol), dtype=object)
    df_sol['tot_pop'] = pd.Series([0] * len(df_sol), dtype=object)
    for c in (sol.keys()):
        # Filter and sort df_pop for this cluster
        bc = df_pop.cluster_order == c
        pop_cluster = df_pop[bc].sort_values("id_temp").set_index('id_temp')
        coverage_cluster = pop_cluster.VALUE.to_numpy()

        # Neighbor search: pop within range of solution coords
        sol_in_clust = df_sol.cluster == c
        sol_clust_index = df_sol[sol_in_clust].index

        neighbors = find_neighbors(pop_cluster, df_sol.loc[sol_in_clust], buf_opt=buf_opt)
        df_sol.loc[sol_in_clust, 'pop_pts_wi_range'] = pd.Series(neighbors.to_list(), index=sol_clust_index)
        df_sol.loc[sol_in_clust, 'tot_pop'] = pd.Series([coverage_cluster[np.array(l, dtype=int)].sum() for l in df_sol.loc[sol_in_clust, 'pop_pts_wi_range']] ,index=sol_clust_index)
        
        # #check if there is overlap:
        # total_cov_cluster = coverage_cluster[flatten_unique(df_sol.loc[sol_in_clust, 'pop_pts_wi_range'].to_list())]
        # if total_cov_cluster!= df_sol.loc[sol_in_clust, 'tot_pop'].sum():
        #     overlapping =

        
    # --- Step 3: Concatenate results ---
    df_sol['pop_nr_wi_range'] = df_sol.pop_pts_wi_range.apply(len)
    return df_sol

def create_df_sol(cluster, wells, df_pop, df_res, buf_opt):
    """
    Create a GeoDataFrame of solution points with coverage info.

    input:
        cluster: int, cluster number
        wells:   int, number of wells in solution
        df_pop:  GeoDataFrame, population points
        df_res:  DataFrame, solution metadata with 'Solution_coords'
        buf_opt: float, buffer radius for coverage

    output:
        df_solu: GeoDataFrame, solution points with coverage info
    """

    coords_list = df_res.loc[
        (df_res.Cluster == cluster) &
        (df_res.MaxNumberWaterwells == wells),
        "Solution_coords"
    ].to_list()[0]

    df_solu = gpd.GeoDataFrame(
        geometry=[Point(x, y) for x, y in coords_list],
        crs="32634"
    )
    df_solu["cluster"] = cluster

    pop_points = df_pop.geometry.values
    tree = STRtree(pop_points)
    pop_idx_lookup = {id(geom): idx for idx, geom in enumerate(pop_points)}

    buffers = [geom.buffer(buf_opt) for geom in df_solu.geometry]

    pop_pts_wi_range = []
    for buf in buffers:
        hits = tree.query(buf)
        idxs = np.array([pop_idx_lookup[id(h)] for h in hits if h.within(buf)], dtype=int)
        pop_pts_wi_range.append(idxs)

    df_solu["pop_pts_wi_range"] = pop_pts_wi_range
    val_arr = df_pop.VALUE.to_numpy()
    df_solu["pop_nr_wi_range"] = [val_arr[idxs] for idxs in pop_pts_wi_range]
    df_solu = df_solu[[len(p) != 0 for p in pop_pts_wi_range]].reset_index(drop=True)
    df_solu["tot_pop"] = [vals.sum() for vals in df_solu.pop_nr_wi_range]

    geom_arr = df_pop.geometry.values
    df_solu["pop_pts_geo"] = [[geom_arr[i] for i in idxs] for idxs in pop_pts_wi_range]

    return df_solu

buf_opt = 500 
df = pd.read_csv('../results/different_solutions_final_grid_only_nondom.csv')
df = df.rename({'Unnamed: 0':'nr_wells'}, axis=1).set_index('nr_wells')
print('loaded in solutions')

df_pop = gpd.read_parquet(PATH_FOR_DATA+'df_pop_temp_subclustered.parquet')
clust_map = {i:i for i in range(1,df_pop.cluster_order.max()+1)} | {i: round(0.1 * abs(i),1) for i in df_pop[df_pop.cluster_order<0].cluster_order.unique()}
df_pop.cluster_order = df_pop.cluster_order.map(clust_map)

print('loaded in population')

inds = [5 , 10, 25, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 700, 750, 800, 900, 1000, 1250, 1500, 1750, 2000, 3000, 4000, 5000, 6000, 7500, 7750, 8000, 8250, 8500, 8750, 9000, df.index.max()]
assign_as_many_as_possible = True

if not os.path.exists(PATH_FOR_RESULTS+'improve_coord_solutions'):
    os.mkdir(PATH_FOR_RESULTS+'improve_coord_solutions')
        
if not 'id' in df_pop.columns:
    df_pop['id'] = df_pop.index
    
if not 'cluster_order' in df_pop.columns:
    df_pop['cluster_order'] = -1

    from shapely import unary_union, convex_hull
    results = pd.read_csv('../snellius_final/results/WaterWell_final_maxcover_3000_0.001_optimal_coverage.csv', sep=';')
    results.Solution_coords = results.Solution_coords.parallel_apply(le)

    d = results.groupby('Cluster')['MaxNumberWaterwells'].max().to_dict()
    d = {k:v for k,v in d.items() if not float(k).is_integer()}
    b = list(zip(d.keys(),d.values()))

    results.set_index(pd.MultiIndex.from_tuples(list(zip(results.Cluster, results.MaxNumberWaterwells))), inplace=True)
    d2 = dict(zip(results.Cluster.unique(), 
                  results.loc[b,'Solution_coords'].parallel_apply(lambda l: unary_union([Point(c).buffer(550) for c in l]))))

    for c,p in d2.items():
        b1 = (df_pop.subcluster<0) & (df_pop.cluster_order==floor(c))
        b2 = df_pop.loc[b1].intersects(p)
        df_pop.loc[df_pop[b1][b2].index, 'subcluster'] = c

    b1 = (df_pop.subcluster==-1)
    df_pop.loc[b1,'subcluster'] = df_pop.loc[b1,'cluster_order'] 

    if assign_as_many_as_possible:
        for c,p in d2.items():
            b1 = (df_pop.subcluster==floor(c)) & (df_pop.cluster_order==floor(c))
            b2 = df_pop.loc[b1].within(convex_hull(p).buffer(100))
            df_pop.loc[df_pop[b1][b2].index, 'subcluster'] = c

def clean_np_int64(s):
    return re.sub(r'np\.int64\((-?\d+)\)', r'\1', s)
    
print("preprocess columns of df")
for col in tqdm(df.columns):
    if type(df.loc[5,col]) == str:
        if 'np' in df.loc[5,col]:
            df.loc[inds, col] = df.loc[inds,col].apply(clean_np_int64)
        df.loc[inds, col] = df.loc[inds,col].apply(le)
        
for RADIUS_LIMIT in tqdm([int(GRIDSTEP*p) for p in [0.5, 1,2,3,4,5,6]] + [None]):   
    if not os.path.exists(PATH_FOR_RESULTS+'improve_coord_solutions/radius_'+str(RADIUS_LIMIT)):
        os.mkdir(PATH_FOR_RESULTS+'improve_coord_solutions/radius_'+str(RADIUS_LIMIT))
        
    dict_improvs = {}
    tp = df_pop.VALUE.sum()

    if ONLY_SURROUNDINGS: CASENAME_ADD = '_surroundings'
    else: CASENAME_ADD = '_full_clusters'

    print('improving solutions')
    for w,sol,coords in tqdm(zip(df.loc[inds].index, df.loc[inds].sol_distribution, df.loc[inds].coordinates), total=len(inds)):   
        s = time.time() 
        dict_improvs = improve_full_solution(w,sol,coords,df,buf_opt,radius_limit=RADIUS_LIMIT,calc_distance=True, col='cluster',use_full=False,
                              hm_path = '../data/input_sets/heatmaps/dist_500/')
        e=time.time()
                          
        # RADIUS_LIMIT = 'full' if RADIUS_LIMIT==None else RADIUS_LIMIT
        dict_improvs['improved_solution_w'] = w      
        dict_improvs['radius_limit'] = RADIUS_LIMIT    
        dict_improvs['total_running_time'] =  e-s                       
        dict_improvs.to_csv(PATH_FOR_RESULTS+'/improve_coord_solutions/radius_'+str(RADIUS_LIMIT)+'/improve_coord_solutions_'+str(w)+'_wells'+CASENAME_ADD+'_radius_'+str(RADIUS_LIMIT)+'.csv', sep=';')
        dict_improvs = pd.DataFrame()
