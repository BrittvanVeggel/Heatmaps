# Load packages, basic functions and data
import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from shapely import union_all, box, symmetric_difference_all, unary_union
from shapely.ops import Point, nearest_points
import time
from tqdm import tqdm
from pandarallel import pandarallel
from settings_input import *
pandarallel.initialize(progress_bar=True, nb_workers = NR_WORKERS)



def flatten(lst):
    return [l for subl in lst for l in subl]
def mean(l):
    return sum(l)/len(l)
def list_to_gdf(list):
    return gpd.GeoDataFrame(pd.DataFrame({'geometry':list}), crs='32634')
def flatten_remove_duplicates(lst):
    return list(set(flatten(lst)))
def mean(l):
    return sum(l)/len(l)
def coverage_from_index(row, val):
    return sum(val[row])
def invert_dictionary_with_lists_as_values(d):
    inverse = {}
    for k,v in d.items():
        for x in v:
            inverse.setdefault(x, []).append(k)
    return inverse 

def mean_dist_from_index(row, df_pop):
    b = row['pop_pts_index']
    geo = row['geometry'].centroid
    return (df_pop.loc[b].geometry.distance(geo) * df_pop.loc[b].VALUE).sum()/df_pop.loc[b].VALUE.sum()
def polyg_heatmap(i, df_pop, df_sol=[], max_size_clust=20000, solution=False, pop_pts_index=False, calc_mean_dist=False, buf_opt=buf_opt, col = 'cluster_order'): 
    """returns a polygon based heat map 
       c              : the solution number or cluster number  
       df_sol         : geodataframe of solutions or emty list
       df_pop         : geodataframe of population data
       max_size_clust : maximum size of a cluster 
       solution       : true if generating a heatmap for solution, false if generating heat map for entire cluster
       pop_pts_index  : true to include a list of population points covered by a heatmap polygon in the dataframe
       calc_mean_dist : true to include mean distance for all covered households of a polygon to polygon
       buf            : buffer around households"""
    from shapely import polygonize, union_all
    from math import floor
    
    def list_of_geoms(g):
        try: 
            return [g.geoms[i] for i in range(len(g.geoms))] 
        except: return [g]
        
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
            return pd.Series(indices, index=dfb.index)
        else:
            d = dict(enumerate(d_a.keys()))
            return pd.Series([[d[i] for i in l] for l in indices],index=dfb.index)

    def coverage_from_index(row, val=df_pop.VALUE.to_dict()):
        return sum([val[i] for i in row])

    def heat_map_split(popg, buf = 500):
        from shapely.ops import polygonize

        if type(popg) != list:
            popg = [g.buffer(buf) for g in popg]
        return polygonize(union_all([g.boundary for g in popg]))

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

    def find_heat_map_from_clustered_areas(overlapping_areas, buff_clusts, df_pop, bc):
        overlap_per_subclust = {ind: union_all([a for (i,j),a in overlapping_areas.items() if i==ind or j==ind]) for ind in buff_clusts.keys()}
        heat_maps_inside_overlap  = {(i,j): heat_map_split(df_pop[bc & (df_pop.subcluster.isin(list((i,j))))].geometry.buffer(500).intersection(a).to_list()) for (i,j),a in overlapping_areas.items()}
        heat_maps_outside_overlap = {ind: heat_map_split(df_pop[bc & (df_pop.subcluster==ind)].geometry.buffer(500).difference(overlap_per_subclust[ind]).to_list()) for ind in buff_clusts.keys()}

        li = flatten([get_geometry(a,0) for a in list(heat_maps_inside_overlap.values())+list(heat_maps_outside_overlap.values())])
        return list_to_gdf(li).drop_duplicates(ignore_index=True)

    def heat_map_split_subclustered(c, df_pop, mc_, col='cluster_order'):
        """ c      : the cluster order number
            df pop : the geodataframe with the population data
            mc_    : the maximum size of a cluster """
        bc = (df_pop[col]==c)
        #subcluster the cluster using aglomerative clustering
        df_pop.loc[bc,'subcluster_'] = split_cluster(c, df_pop[bc], mc_)
        #find the overlapping subclusters
        buff_clusts, buff_unions, overlapping_areas = needed_cluster_dictionaries(df_pop, bc)
        #form heatmaps for each subcluster and combine them
        fin = find_heat_map_from_clustered_areas(overlapping_areas, buff_clusts, df_pop, bc)
        return fin

    if solution:
        #find the buffers of 1 and 1,5km around solution
        area_around_sol1km   = df_sol.loc[i].geometry.buffer(2*buf_opt)
        relv_pop1km=   list((set(df_pop[df_pop.within(area_around_sol1km)].index) - set(flatten(df_sol.pop_pts_wi_range.to_list()))).union(set(df_sol.loc[i, 'pop_pts_wi_range'])))
        relv_pop   = list((set(df_pop[df_pop.within(area_around_sol1_5km)].index) - set(flatten(df_sol.pop_pts_wi_range.to_list()))).union(set(df_sol.loc[i, 'pop_pts_wi_range'])))
        clust_split = list_to_gdf(heat_map_split(df_pop.loc[relv_pop1km].geometry.buffer(buf).to_list()))

    else:
        #define relevent population to be the whole cluster
        relv_pop = df_pop[col] == i                   
        # # if the cluster is too large, split the cluster
        # if sum(relv_pop) > max_size_clust:
        #     clust_split = list_to_gdf(heat_map_split_subclustered(i, df_pop.loc[relv_pop] ,max_size_clust))
        # else:
        clust_split = list_to_gdf(heat_map_split(df_pop.loc[relv_pop].geometry.buffer(buf_opt).to_list()))
         
    clust_split = clust_split[~clust_split.geometry.is_empty]
    clust_split.drop_duplicates(inplace=True, ignore_index=True)

    if pop_pts_index:
        clust_split['pop_pts_index'] = find_neighbors(df_pop[df_pop[col]==floor(i)],clust_split)
        clust_split['coverage'] = clust_split.pop_pts_index.map(coverage_from_index)
        clust_split.pop_pts_index = clust_split.pop_pts_index.apply(sorted)
    else:
        temp_series = find_neighbors(df_pop[df_pop[col]==floor(i)],clust_split)
        clust_split['coverage'] = temp_series.map(coverage_from_index)
        
    clust_split = clust_split[clust_split.coverage>0].reset_index(drop=True)
    if calc_mean_dist:
        clust_split['mean_dist'] = calc_mean_distances(df_pop.loc[relv_pop], clust_split)
    return clust_split
   
def road_heatmap(c, df_pop, G, edges, node_pop_dict_cov, node_pop_dict, pop_pts_index=False, dist=500, runtime=False, col='cluster_order'):
    """returns a heat map based on road catchment
    c                 : integer or float indicating cluster number
    df_pop            : geodataframe of population data  
    G                 : networkx network of roads in same crs as df_pop
    edges             : geodataframe of road nework 
    node_pop_dict_cov : dictionary with starting nodes as keys and coverage as values
    node_pop_dict     : dictionary with starting nodes as keys and coverage as values
    pop_pts_index     : boolean indicating if the heat map should include a column with lists of 
                        population points that are covered by the geometry
    dist              : float indicating max traveling distance
    runtime           : boolean indicating if running times should be returned

    returns
    df : geodataframe of heat map
    t  : tuple of 4 deminsions containing running time of 
    (spliting heatmap, starting nodes, coverage, pop_pts index) only returned if runtime==True
    """
    import time
    import networkx as nx
    def list_of_geoms(item):
        if item.geom_type == 'LineString': return [item]
        return [g for g in item.geoms]
    def routes_surpassing(g, catchment):
        return [i for i,v in catchment.items() if g.within(v)]
    def flatten(lst):
        return [l for subl in lst for l in subl]
    def map_list(list, d):
        return flatten([d[i] for i in list])
    def sum_coverage(l, d):
        return sum([d[i] for i in l])

    def road_heatmap_split(df_pop, c, G, edges, dist=dist, col='cluster_order'):
        """returns the basis of geometries of the heat map based on roads
           df_pop         : geodataframe of population data
           c              : cluster number  
           G              : networkx network of roads in same crs as df_pop
           edges          : geodataframe of road nework 
           dist           : max traveling distance"""

        def find_catchment_area(start_node, dist=dist, G=G, edges=edges):
            import networkx as nx
            result = nx.single_source_dijkstra(G, start_node, weight='length', cutoff=dist)
            if len(result[1]) == 1: return Point()
            else : return edges.loc[flatten([[(min(l[i],l[i+1]), max(l[i],l[i+1]),0)  for i in range(len(l)-1)] for l in result[1].values() if len(l)>1])].unary_union

        def catchment_dictionary(clust_df_pop, G, edges, dist=dist):
            catchment_area = {strn : find_catchment_area(start_node = strn, G=G, edges=edges, dist=dist) for strn in tqdm(clust_df_pop.start_node.unique())}
            filt_catchment = {strn : catchment_area[strn] for strn in clust_df_pop.start_node.unique() 
                              if catchment_area[strn] != Point()}
            return filt_catchment

        def uu_heatmap_split(list):
            uu = unary_union(list)
            return list_of_geoms(uu)

        bc = df_pop[col]==c
        catchment = catchment_dictionary(df_pop[bc], G, edges, dist=dist)
        hm_uu = uu_heatmap_split(list(catchment.values()))
        return list_to_gdf(hm_uu), catchment

    def combine_geometries_with_equal_coverage(df):
        df.start_nodes = df.start_nodes.apply(tuple)
        df = df.groupby('start_nodes').agg({'geometry': union_all}).reset_index()
        df = df.set_geometry('geometry', crs=df_pop.crs)
        df.start_nodes = df.start_nodes.apply(list)
        return df

    s0 = time.time()
    #calcualte catchment areas and split the road segements by overlapping 
    print('Calculating catchments')
    df, catchment = road_heatmap_split(df_pop, c, G, edges, dist=dist, col=col)
    s1 = time.time()
    # for each geometry, find the start nodes (the nodes where households start their travel) that can reach the edge
    print('finding start nodes and combining geometries with equal coverage, hm size: ', len(df), ' runtime: ', s1-s0)
    if len(df)>0:
        df['start_nodes'] = df.geometry.parallel_apply(routes_surpassing, catchment=catchment)
        df = combine_geometries_with_equal_coverage(df)
        s2 = time.time()
        #caluclate the coverage from the households that the edges cover
        print('finding coverage', s2-s1)
        df['coverage'] = df.start_nodes.parallel_apply(sum_coverage, d=node_pop_dict_cov)
        s3 = time.time()
        #if desired, list the households that can travel to the edge
        if pop_pts_index:
            print('finding population point indexes', s3-s2)
            df['pop_pts_index'] = df.start_nodes.parallel_apply(map_list, d=node_pop_dict)
        end = time.time()
        #return the df and the running time if desired
        print('done', end-s3)
        if runtime: return df, (s1-s0, s2-s1, s3-s2, end-s3)
        else: return df
    else:
        if runtime: return df, (s1-s0, 0, 0, 0)
        else: return df
    
def generate_grid_in_polygon(spacing, polygon, crs_ = 32634):
    ''' 
        This Function generates evenly spaced points within the given 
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
    return (extracted_grid) 
def pixel_heatmap(i, df_sol, df_pop, solution=True, pop_pts_index=False, calc_mean_dist=False):
    def coverage_pixel(geo_buf, df_pop=df_pop):
        pc = df_pop.geometry.within(geo_buf)
        return df_pop.loc[pc, 'VALUE'].sum()

    def coverage_and_dist_pixel(pixel, df_pop=df_pop):
        b = df_pop.geometry.within(pixel.buffer(500))
        return pd.Series([df_pop.loc[b, 'VALUE'].sum(), 
                          (df_pop.loc[b].geometry.distance(pixel) * df_pop.loc[b].VALUE).sum()/df_pop.loc[b].VALUE.sum()] )

    def find_pop_pts_index(geo, df_pop=df_pop):
        pc = df_pop.geometry.within(geo.buffer(buf_opt))
        return list(df_pop.loc[pc].index)
        
    if solution:
        #define relevent pop to be all population within 1km range of solution
        area_around   = df_sol.loc[i].geometry.buffer(1000)
        # area_around_sol1_5km = df_sol.loc[i].geometry.buffer(1500)
        relv_pop = list((set(df_pop[df_pop.within(area_around)].index) - set(flatten(df_sol.pop_pts_wi_range.to_list()))).union(set(df_sol.loc[i, 'pop_pts_wi_range'])))
    else:
        #define relevent population to be the whole cluster
        relv_pop = df_pop.cluster_order == i                   
        relv_pop1km = relv_pop
        area_around = df_pop.loc[relv_pop,'geometry'].buffer(buf_opt).unary_union

    pixels = generate_grid_in_polygon(spacing = 40, polygon = area_around)
    if pop_pts_index:
        pixels['pop_pts_index'] = pixels.geometry.parallel_apply(find_pop_pts_index)
        pixels['coverage']      = pixels.pop_pts_index.parallel_apply(coverage_from_index, 
                                                                      val=np.array(df_pop.VALUE.to_list()))
        if calc_mean_dist:
            pixels['mean_dist'] = pixels.parallel_apply(mean_dist_from_index, df_pop=df_pop[relv_pop], axis=1)
              
    else: 
        if calc_mean_dist:
            r = pixels.geometry.parallel_apply(coverage_and_dist_pixel, df_pop=df_pop.loc[relv_pop])
            pixels['coverage'] = r[0]
            pixels['mean_dist'] = r[1]
        else:
            pixels['coverage'] = pixels.geometry.buffer(500).parallel_apply(coverage_pixel,
                                                                            df_pop=df_pop.loc[relv_pop])
        
    return pixels

def visualize_results(df_hm, i, df_sol, df_pop, save_hm=False, col='coverage'):
    area_around_sol1_5km = df_sol.loc[i].geometry.buffer(1500)
    inds = list(set(df_pop[df_pop.within(area_around_sol1_5km)].index) - set(flatten(df_sol.pop_pts_wi_range.to_list())))+df_sol.loc[i, 'pop_pts_wi_range']
    
    fig,ax = plt.subplots()
    
    pixels=False
    if df_hm.geometry.type[0] =='Point': pixels=True
        
    #heat map
    if col=='coverage': barname= 'Coverage within 500m'
    elif col=='mean_dist': barname='Weighted mean distance to (centre of) location'
    else: barname=col
    
    if pixels: 
        df_hm.plot(column=col, cmap='Blues', legend=True, legend_kwds={'label': barname},
                                     marker='s', markersize=12, ax=ax)
    else: 
        df_hm.plot(column=col, cmap='Blues', legend_kwds={'label': barname}, legend=True, ax=ax)
    
    #surrounding population
    df_pop.loc[df_pop.geometry.within(area_around_sol1_5km)].plot(alpha=0.25, markersize=5, color='green',
                                                                  label='Pop covered by other solutions', ax=ax)
    # pop that is not yet covered by another facility
    df_pop.loc[inds].plot(column='VALUE', markersize=15, cmap='Oranges', legend_kwds={'label': "Population count"}, legend=True, label='Population', ax=ax)
        
    #initial solution & surrounding solutions
    df_sol.loc[df_sol.geometry.within(area_around_sol1_5km)].plot(marker='^', color='red', alpha=0.25, 
                                                                  markersize=25, label='Surrounding solutions', ax=ax)
    df_sol.loc[[i]].plot(marker='^', color='hotpink', markersize=60, label='Solution', ax=ax)

    plt.legend(fontsize='xx-small')
    if save_hm : plt.savefig(col+'_heatmap_'+str(i)+'.jpg')
    plt.show()

def load_data_road_hm(pop_path = '../snellius_final/data/population_points_subclustered.geojson',
                      admin_path = '../data/locality_poly_mar20/locality_poly_mar20.shp',
                      locality = 'West Darfur'):
    
    import osmnx as ox  
    from osmnx.projection import project_graph

    #### Population data in both local and standard crs ####
    df_pop = gpd.read_file(pop_path, driver='GeoJSON')
    df_pop2 = df_pop.to_crs(epsg=4326)

    ##### GRAPH & EDGES #####
    df = gpd.read_file(admin_path)
    df = df[df.State_En == locality]

    # download graph from polygon
    G = ox.graph_from_polygon(df.geometry.unary_union,
                       simplify = False, network_type='all', retain_all = True, truncate_by_edge = True)
    # project graph with local crs
    G = project_graph(G, to_crs=df_pop.crs)

    #create edges and nodes dataframe in local crs 
    #nodes, edges = ox.utils_graph.graph_to_gdfs(G, nodes=True, edges=True, node_geometry=True, fill_edge_geometry=True)
    nodes, edges = ox.convert.graph_to_gdfs(G, nodes=True, edges=True, node_geometry=True, fill_edge_geometry=True)
    edges.drop(['oneway', 'reversed','name', 'maxspeed','ref','bridge','access','service','junction'], axis=1, inplace=True)
    nodes.drop(['highway'], axis=1, inplace=True)
    
    edges['connection'] = [(min(a,b), max(a,b)) for a,b,_ in edges.index]
    edges.set_index(pd.MultiIndex.from_tuples(edges.connection), inplace=True)

    return df_pop, G, edges, nodes

def start_nodes_for_population(df_pop, G, driveway_dist=DRIVEWAY_DIST):
     '''Finds for each population point the nearest node on a graph within the driveway_dist distance  '''
     import osmnx as ox
     def start_nodes_column(df_pop, G):
         return ox.nearest_nodes(G=G, X=df_pop.geometry.x.to_list(), Y=df_pop.geometry.y.to_list(), return_dist=True)

     def dictionaries_for_coverage(df_pop):
         df_pop['indx'] = df_pop.index
         snodes = df_pop.groupby('start_node').agg({"indx":'list', 'VALUE':'sum'})
         node_pop_dict = snodes.indx.to_dict()
         node_pop_dict_cov = snodes.VALUE.to_dict()
         #node_pop_dict = {startn:list(df_pop[df_pop.start_node==startn].index) for startn in tqdm(df_pop.start_node.unique())}
         #node_pop_dict_cov = {startn:df_pop.loc[l,'VALUE'].sum() for startn,l in tqdm(node_pop_dict.items())}
         return node_pop_dict, node_pop_dict_cov
        
     #calcualte where df_pop accesses the road
     r = start_nodes_column(df_pop, G)
     df_pop[['start_node','dist_startnode']] = pd.DataFrame({'start_node':r[0], 'dist_to_startnode':r[1]})

     #create a dataframe of population points that are within a dist-50m range of their nodes
     pop_wir = df_pop[df_pop.dist_startnode<=driveway_dist].reset_index(drop=True)

     #create dictionaries needed
     node_pop_dict, node_pop_dict_cov = dictionaries_for_coverage(pop_wir)
     return df_pop, pop_wir, node_pop_dict, node_pop_dict_cov          

def remove_duplicate_coverage(df, sub_pop):
    '''Removes  points with similar coverage and replaces it with centroid of the covered points
    df      : geodataframe of potential locations
    sub_pop : geodataframe of population points'''
    from shapely import unary_union
    
    iu = list(df.pop_pts_wi_range.apply(sorted).apply(str).drop_duplicates().index)
    arr_geos = sub_pop.geometry.to_numpy()
    df.loc[iu,'geometry'] = df.loc[iu].pop_pts_wi_range.apply(lambda l: unary_union(arr_geos[l]).centroid)
    return df.loc[iu].reset_index(drop=True)
    
def load_newwps(c, df_pop, buf_opt=buf_opt, dominated = True, dominated_factor=90000, too_large=200000, col='cluster_order'):
    #create temporary population dataframe
    df_pop_temp = df_pop[df_pop[col]==c].reset_index()
    #generate the heat map
    hm = polyg_heatmap(c, df_pop_temp, pop_pts_index=True, col=col)
    #do not proceed if the heat map is too large!
    if len(hm)> too_large:
        return 'Too Large', 'Too Large', len(hm), 'Too Large'
    size_before_dom = len(hm)
    
    #check if there is only one point in the set or only one point that can cover the entire population
    one_point_covers_all = False
    if len(hm)==1:
        print('Only one point!')
        one_point_covers_all = True  
        b_all_covering = hm.index
    else:
        hm['nr_cov']  = hm.pop_pts_index.apply(len)
        b_all_covering = (hm.nr_cov==len(df_pop_temp))
        if sum(b_all_covering)>0 :
            print('One point covers all the population!')
            one_point_covers_all = True    
        
    #filter dominated points (if desired)
    if dominated and not one_point_covers_all:
        s_dom = time.time()
        print('Size heatmap before removing dominated ', len(hm))
        def find_relevant_indexes(hm):
            #first elements')
            first_elts = list(hm.pop_pts_index.apply(lambda l:l[0]))
            #dictionary of waterpoints per population point')
            d = hm.pop_pts_index.to_dict()
            d2 = invert_dictionary_with_lists_as_values(d)
            d2 = {k:set(v) for k,v in d2.items()}
            #dict of points with lengths')
            lens_index = {l:set(hm.loc[hm.nr_cov > l].index) for l in hm.nr_cov.unique()}
            return {i:list(d2[e].intersection(lens_index[length])) for i,e,length in tqdm(zip(hm.index,first_elts,hm.nr_cov), total=len(hm))}
       
        def find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm):
           #if we leave out sets with a certain coverage, do we still cover all population points?
            a = set(flatten(hm.pop_pts_index))
            for i in sorted(hm.nr_cov.unique()):
                c = set(flatten(hm[hm.nr_cov > i].pop_pts_index))
                if len(c) != len(a):
                    return i-1

        def test_if_pts_are_dominated(hm, highest_cov_nr):
            hm.sort_values('nr_cov', ascending=False,inplace=True)
            #filter out irrelevant sets (largest sets (they cant be dominated) and the sets for which we know they are dominated)    
            b_already_dom = hm.nr_cov<=highest_cov_nr    
            b_not_large_sets = hm.nr_cov<hm.nr_cov.max()
            b_filt = ~b_already_dom & b_not_large_sets
            #prepare the results dictionary
            results = {i:False for i in hm[~b_not_large_sets].index} | {j:True for j in hm[b_already_dom].index}
            #iterate over the 
            for i,st,sets in tqdm(zip(hm[b_filt].id, 
                                     hm[b_filt].set_cov,
                                     hm[b_filt].sets), total=sum(b_filt)):
                #assume that the heat map location is not dominated, untill we can find one set that is not. 
                results[i] = False
                for set_j in hm.loc[sets,'set_cov']:
                    if st.issubset(set_j):
                        results[i] = True
                        break
            return pd.Series(results)   

        def find_dominated_pts(hm1):
            highest_cov_nr = find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm1)
            d = find_relevant_indexes(hm1.loc[hm1.nr_cov>highest_cov_nr])
            d = d | {i:[] for i in hm1.loc[hm1.nr_cov<=highest_cov_nr].index}

            # print('setting set_cov')
            hm1['set_cov'] = hm1.pop_pts_index.apply(set)

            # print('saving the relevant indexes to the heatmap')
            hm1['id'] = hm1.index
            hm1['sets'] = hm1.id.map(d)

            # print('actual test of domination of points')
            hm1['dominated']= test_if_pts_are_dominated(hm1, highest_cov_nr)
            return hm1.dominated 
        
        #filter out only the places with low coverage
        b = hm.pop_pts_index.apply(len) < dominated_factor 
        #find dominated
        x2 = find_dominated_pts(hm.loc[b])
        #save dominated
        hm['dominated'] = False
        hm.loc[b, 'dominated'] = x2
        runtime_dom = time.time()-s_dom
        #create new_wps
        new_wps = hm[hm.dominated==False].reset_index(drop=True)
        print('Size heatmap after removing dominated ', len(new_wps))
    elif one_point_covers_all:
        new_wps = hm.loc[b_all_covering].reset_index()
        size_after_dom = len(new_wps)
        runtime_dom=0
    else :
        new_wps = hm
        runtime_dom=0
        
    new_wps['polygons'] = new_wps.geometry
    new_wps['geometry'] = new_wps.geometry.centroid
    new_wps['x'] = new_wps.geometry.x
    new_wps['y'] = new_wps.geometry.y
    
    size_after_dom = len(new_wps)
    
    #save to df_pop_temp what wells they are coverd by
    d = new_wps.pop_pts_index.to_dict()
    df_pop_temp['cov_well_index'] = pd.Series(invert_dictionary_with_lists_as_values(d)).loc[df_pop_temp.index]
    
    return new_wps, df_pop_temp, (size_before_dom,size_after_dom), runtime_dom
    
def load_road_newwps(c, df_pop , G, edges, node_pop_dict_cov,node_pop_dict, buf_opt=buf_opt, 
                     dominated = True, dominated_factor=90000, col='cluster_order'):
    
    #create temporary population dataframe
    df_pop_temp = df_pop[df_pop[col]==c].reset_index()
    di = {v:k for k,v in df_pop_temp.indx.to_dict().items()}
    
    node_pop_dict = {k:[di[i] for i in v if i in di.keys()] for k,v in node_pop_dict.items()}
    #generate the heat map
    hm = road_heatmap(c, df_pop_temp, G, edges, node_pop_dict_cov, node_pop_dict, 
                      pop_pts_index=True, dist=buf_opt, col=col)
    if len(hm)==0: return hm, 'Empty', 0, 'Empty'
    hm['pop_pts_index'] = hm.start_nodes

    #do not proceed if the heat map is too large!
    if len(hm)> 200000:
        return 'Too Large', 'Too Large', len(hm), 'Too Large'
    size_before_dom = len(hm)
    
    #check if there is only one point in the set or only one point that can cover the entire population
    one_point_covers_all = False
    if len(hm)==1:
        print('Only one point!')
        one_point_covers_all = True  
        b_all_covering = hm.index
    else:
        hm['nr_cov']  = hm.pop_pts_index.apply(len)
        b_all_covering = (hm.nr_cov==len(df_pop_temp))
        if sum(b_all_covering)>0 :
            print('One point covers all the population!')
            one_point_covers_all = True    

    #filter dominated points (if desired)
    if dominated and not one_point_covers_all:
        s_dom = time.time()
        print('Size heatmap before removing dominated ', len(hm))
        def find_relevant_indexes(hm):
            #first elements')
            first_elts = list(hm.pop_pts_index.apply(lambda l:l[0]))
            #dictionary of waterpoints per population point')
            d = hm.pop_pts_index.to_dict()
            d2 = invert_dictionary_with_lists_as_values(d)
            d2 = {k:set(v) for k,v in d2.items()}
            #dict of points with lengths')
            lens_index = {l:set(hm.loc[hm.nr_cov > l].index) for l in hm.nr_cov.unique()}
            return {i:list(d2[e].intersection(lens_index[length])) for i,e,length in tqdm(zip(hm.index,first_elts,hm.nr_cov), total=len(hm))}

        def find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm):
           #if we leave out sets with a certain coverage, do we still cover all population points?
            a = set(flatten(hm.pop_pts_index))
            for i in sorted(hm.nr_cov.unique()):
                c = set(flatten(hm[hm.nr_cov > i].pop_pts_index))
                if len(c) != len(a):
                    return i-1

        def test_if_pts_are_dominated(hm, highest_cov_nr):
            hm.sort_values('nr_cov', ascending=False,inplace=True)
            #filter out irrelevant sets (largest sets (they cant be dominated) and the sets for which we know they are dominated)    
            b_already_dom = hm.nr_cov<=highest_cov_nr    
            b_not_large_sets = hm.nr_cov<hm.nr_cov.max()
            b_filt = ~b_already_dom & b_not_large_sets
            #prepare the results dictionary
            results = {i:False for i in hm[~b_not_large_sets].index} | {j:True for j in hm[b_already_dom].index}
            #iterate over the 
            for i,st,sets in tqdm(zip(hm[b_filt].id, 
                                     hm[b_filt].set_cov,
                                     hm[b_filt].sets), total=sum(b_filt)):
                #assume that the heat map location is not dominated, untill we can find one set that is not. 
                results[i] = False
                for set_j in hm.loc[sets,'set_cov']:
                    if st.issubset(set_j):
                        results[i] = True
                        break
            return pd.Series(results)   

        def find_dominated_pts(hm1):
            highest_cov_nr = find_highest_cov_nr_for_which_all_pop_pts_are_dominated(hm1)
            d = find_relevant_indexes(hm1.loc[hm1.nr_cov>highest_cov_nr])
            d = d | {i:[] for i in hm1.loc[hm1.nr_cov<=highest_cov_nr].index}

            # print('setting set_cov')
            hm1['set_cov'] = hm1.pop_pts_index.apply(set)

            # print('saving the relevant indexes to the heatmap')
            hm1['id'] = hm1.index
            hm1['sets'] = hm1.id.map(d)

            # print('actual test of domination of points')
            hm1['dominated']= test_if_pts_are_dominated(hm1, highest_cov_nr)
            return hm1.dominated 

        #filter out only the places with low coverage
        b = hm.pop_pts_index.apply(len) < dominated_factor 
        #find dominated
        x2 = find_dominated_pts(hm.loc[b])
        #save dominated
        hm['dominated'] = False
        hm.loc[b, 'dominated'] = x2
        runtime_dom = time.time()-s_dom
        #create new_wps
        new_wps = hm[hm.dominated==False].reset_index(drop=True)
        print('Size heatmap after removing dominated ', len(new_wps))
    elif one_point_covers_all:
        new_wps = hm.loc[b_all_covering].reset_index()
        size_after_dom = len(new_wps)
        runtime_dom=0
    else :
        new_wps = hm
        runtime_dom=0

    new_wps['linestring'] = new_wps.geometry
    new_wps.geometry = new_wps.geometry.representative_point()
    new_wps['x'] = new_wps.geometry.x
    new_wps['y'] = new_wps.geometry.y

    size_after_dom = len(new_wps)

    #save to df_pop_temp what wells they are coverd by
    d = new_wps.pop_pts_index.to_dict()
    d_inv = invert_dictionary_with_lists_as_values(d)
    df_pop_temp.loc[df_pop_temp.index,'cov_well_index'] = df_pop_temp.indx.map(d_inv)
    df_pop_temp = df_pop_temp[~df_pop_temp.cov_well_index.isnull()]
    return new_wps, df_pop_temp, (size_before_dom,size_after_dom), runtime_dom
  
def find_gridpoints_hm(hm, gridstep=250):
    # create centroids
    ct = hm.geometry.centroid
    hm['centroid_x'] = ct.x
    hm['centroid_y'] = ct.y
    hm_x = hm.centroid_x.to_numpy()
    hm_y = hm.centroid_y.to_numpy()

    # find bounds
    bx,by,ex,ey = hm_x.min()-gridstep, hm_y.min()-gridstep, hm_x.max()+gridstep, hm_y.max()+gridstep
    
    #create the partition lines for x and y
    gridpts_x = [bx+n*gridstep for n in range(round((ex-bx)/gridstep +1.5))]
    gridpts_y = [by+n*gridstep for n in range(round((ey-by)/gridstep +1.5))]

    #assign zones 
    for x1,z in zip(gridpts_x[0:-2], range(len(gridpts_x)-1)):
        hm.loc[((hm_x >= x1) & (hm_x <= x1+gridstep)), 'x_zone'] = z
    hmzx = hm.x_zone.to_numpy()
    for y1,z in zip(gridpts_y[0:-2], range(len(gridpts_y)-1)):
        hm.loc[(hm_y >= y1) & (hm_y <= y1+gridstep), 'y_zone'] = z
    hmzy = hm.y_zone.to_numpy()

    #create numpy arrays of coverage 
    cov = hm.coverage.to_numpy()
    ind = np.array(hm.index)

    #for each existing zone combination, find the area with the highest coverage
    selection = []
    for zx,zy in (list(set(list(zip(hm.x_zone,hm.y_zone))))):
        b = (hmzx==zx) & (hmzy==zy)
        selection.append(hm.loc[b].coverage.idxmax())
    return hm.loc[selection].reset_index()  

def add_multilinestring_column_from_solution_coords(df_final, new_wps_filtered):
    from ast import literal_eval as le
    
    def solution_coords_to_mulitlinestring(l,dc = dict(zip(list(zip(new_wps_filtered.x, 
                                                                    new_wps_filtered.y)),
                                                           new_wps_filtered.linestring)) ):
        from shapely.ops import unary_union
        return unary_union([dc[coords] for coords in l])

    #save solution coords as list again
    df_final.Solution_coords = df_final.Solution_coords.apply(le)
    
    return df_final.Solution_coords.apply(solution_coords_to_mulitlinestring)
#     def sda_heatmap_split(list):
#         sda = symmetric_difference_all(list)
#         sd  = union_all(list).difference(sda)
#         return list_of_geoms(sda)+list_of_geoms(sd)

# def is_dominated(r, hm1):
#     polyg = r.geometry
#     st =  r.set_cov
#     ln =  r.nr_cov
#     sets = hm1[(hm1.nr_cov>ln)&(hm1.geometry.intersects(polyg.buffer(500)))].sort_values('nr_cov', ascending=False).set_cov.to_list()
#     for set_j in sets:
#         if set_j != st and st.issubset(set_j):
#             return True
#     return False

# def find_dominated_points(hm):
#     hm1 = hm.copy()
#     hm1['set_cov'] = hm.pop_pts_index.apply(set)
#     hm1['nr_cov']  = hm.pop_pts_index.apply(len)
#     hm1['dominated']=False
#     return hm1.sort_values('nr_cov', ascending=True).parallel_apply(is_dominated, hm1=hm1, axis=1)


    
# def polyg_heatmap(df_pop, buf_opt=buf_opt, max_size_clust=20000, solution=False, pop_pts_index=False, calc_mean_dist=False,  col = 'cluster_order'):
    # """returns a polygon based heat map
#        c              : the solution number or cluster number
#        df_sol         : geodataframe of solutions or emty list
#        df_pop         : geodataframe of population data
#        max_size_clust : maximum size of a cluster
#        solution       : true if generating a heatmap for solution, false if generating heat map for entire cluster
#        pop_pts_index  : true to include a list of population points covered by a heatmap polygon in the dataframe
#        calc_mean_dist : true to include mean distance for all covered households of a polygon to polygon
#        buf            : buffer around households"""
#     from shapely import polygonize, union_all
#     from math import floor
#
#     def list_of_geoms(g):
#         try:
#             return [g.geoms[i] for i in range(len(g.geoms))]
#         except: return [g]
#
#     def coord_dict(gdf):
#         return {i:(x,y) for i,x,y in zip(gdf.index, gdf.centroid.x, gdf.centroid.y)}
#
#     def find_neighbors(dfa,dfb, buf_opt=buf_opt):
#         """finds for each point in dfb the indexes of dfa that are within buf_opt distance
#            dfa            : geodataframe of demand points
#            dfb            : geodataframe of facilities
#            buf            : buffer around households"""
#         from sklearn.neighbors import BallTree
#         d_a = coord_dict(dfa)
#         d_b = coord_dict(dfb)
#         # Build the BallTree using haversine metric
#         tree = BallTree(list(d_a.values()), metric='euclidean')
#         # Find all points in list2 within 500 meters of points in list1
#         indices = tree.query_radius(list(d_b.values()), r=buf_opt)
#         if list(d_a.keys()) == list(range(len(d_a))):
#             return pd.Series(indices, index=dfb.index)
#         else:
#             d = dict(enumerate(d_a.keys()))
#             return pd.Series([[d[i] for i in l] for l in indices],index=dfb.index)
#
#     def coverage_from_index(row, val=df_pop.VALUE.to_dict()):
#         return sum([val[i] for i in row])
#
#     def heat_map_split(popg, buf = 500):
#         from shapely.ops import polygonize
#
#         if type(popg) != list:
#             popg = [g.buffer(buf) for g in popg]
#         return polygonize(union_all([g.boundary for g in popg]))
#
#     def calc_mean_distances(df_pop, hm, buf_opt=buf_opt):
#         from scipy.spatial import cKDTree
#         from collections import defaultdict
#
#         kd_tree1 = cKDTree(coord_list(df_pop))
#         kd_tree2 = cKDTree(coord_list(hm))
#
#         dm = kd_tree2.sparse_distance_matrix(kd_tree1, max_distance=buf_opt, output_type='ndarray')
#
#         # Step 1: Group the last components by the first component of each tuple
#         grouped_values = defaultdict(list)
#         # Group by the first element (tup[0]) and collect the last element (tup[2])
#         for tup in dm:
#             grouped_values[tup[0]].append(tup[2])
#         return [np.mean(grouped_values[i]) for i in hm.index]
#
#     def needed_cluster_dictionaries(df_pop, bc):
#         import itertools as it
#         buff_clusts = {i: df_pop.loc[bc &(df_pop.subcluster_==i)].geometry.buffer(500).to_list() for i in df_pop[bc].subcluster_.unique()}
#         buff_unions   = {i: union_all(buff_clusts[i]) for i in buff_clusts.keys()}
#
#         overlapping_areas = {i: union_all([buff_unions[j] for j in buff_unions.keys() if j!=i]).intersection(buff_unions[i]) for i in buff_unions.keys()}
#         overlapping_areas = {(i,j): overlapping_areas[i].intersection(overlapping_areas[j]) for i,j in it.product(overlapping_areas.keys(),overlapping_areas.keys()) if (i!=j)}
#         overlapping_areas = {a : b for a,b in overlapping_areas.items() if not b.is_empty and a[0]>a[1]}
#         return buff_clusts, buff_unions, overlapping_areas
#
#     def find_heat_map_from_clustered_areas(overlapping_areas, buff_clusts, df_pop, bc):
#         overlap_per_subclust = {ind: union_all([a for (i,j),a in overlapping_areas.items() if i==ind or j==ind]) for ind in buff_clusts.keys()}
#         heat_maps_inside_overlap  = {(i,j): heat_map_split(df_pop[bc & (df_pop.subcluster.isin(list((i,j))))].geometry.buffer(500).intersection(a).to_list()) for (i,j),a in overlapping_areas.items()}
#         heat_maps_outside_overlap = {ind: heat_map_split(df_pop[bc & (df_pop.subcluster==ind)].geometry.buffer(500).difference(overlap_per_subclust[ind]).to_list()) for ind in buff_clusts.keys()}
#
#         li = flatten([get_geometry(a,0) for a in list(heat_maps_inside_overlap.values())+list(heat_maps_outside_overlap.values())])
#         return list_to_gdf(li).drop_duplicates(ignore_index=True)
#
#     def heat_map_split_subclustered(c, df_pop, mc_, col='cluster_order'):
#         """ c      : the cluster order number
#             df pop : the geodataframe with the population data
#             mc_    : the maximum size of a cluster """
#         bc = (df_pop[col]==c)
#         #subcluster the cluster using aglomerative clustering
#         df_pop.loc[bc,'subcluster_'] = split_cluster(c, df_pop[bc], mc_)
#         #find the overlapping subclusters
#         buff_clusts, buff_unions, overlapping_areas = needed_cluster_dictionaries(df_pop, bc)
#         #form heatmaps for each subcluster and combine them
#         fin = find_heat_map_from_clustered_areas(overlapping_areas, buff_clusts, df_pop, bc)
#         return fin
#
#     clust_split = list_to_gdf(heat_map_split(df_pop.geometry.buffer(buf_opt).to_list()))
#     # clust_split = clust_split[~clust_split.geometry.is_empty]
#     clust_split.drop_duplicates(inplace=True, ignore_index=True)
#
#     if pop_pts_index:
#         clust_split['pop_pts_index'] = find_neighbors(df_pop[df_pop[col]==floor(i)],clust_split)
#         clust_split['coverage'] = clust_split.pop_pts_index.map(coverage_from_index)
#         clust_split.pop_pts_index = clust_split.pop_pts_index.apply(sorted)
#     else:
#         temp_series = find_neighbors(df_pop[df_pop[col]==floor(i)],clust_split)
#         clust_split['coverage'] = temp_series.map(coverage_from_index)
#
#     clust_split = clust_split[clust_split.coverage>0].reset_index(drop=True)
#     if calc_mean_dist:
#         clust_split['mean_dist'] = calc_mean_distances(df_pop.loc[relv_pop], clust_split)
#     return clust_split
    