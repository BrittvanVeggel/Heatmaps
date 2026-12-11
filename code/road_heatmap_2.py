import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point, Polygon, MultiPoint
from shapely import union_all
from settings_road import *
from shapely.geometry import Point, Polygon, MultiPoint, MultiLineString

from basic_usefull_functions import *

from pandarallel import pandarallel
pandarallel.initialize(progress_bar=False, nb_workers = NR_WORKERS)

def geodataframes_to_networkx(nodes_gdf, edges_gdf, source_col='level_0', target_col='level_1', node_id_col='osmid'):
    """
    Convert nodes and edges GeoDataFrames into a NetworkX graph (nx.Graph).
    
    Parameters
    ----------
    nodes_gdf : GeoDataFrame
        Must contain a unique node identifier column (default: 'osmid').
    edges_gdf : GeoDataFrame
        Must contain source and target node ID columns (default: 'level_0', 'level_1').
    source_col : str
        Column name for edge source node ID.
    target_col : str
        Column name for edge target node ID.
    node_id_col : str
        Column name for unique node IDs in the nodes_gdf.
    
    Returns
    -------
    G : networkx.Graph
        Graph with node and edge attributes from GeoDataFrames.
        CRS is stored in `G.graph['crs']`.
    """
    # Create a graph
    G = nx.Graph()
    
    # Store CRS in graph metadata
    G.graph['crs'] = nodes_gdf.crs
        
    # Add nodes with attributes
    for _, row in nodes_gdf.iterrows():
        node_id = row[node_id_col]
        attrs = row.drop(node_id_col).to_dict()
        G.add_node(node_id, **attrs)
    
    # Add edges with attributes
    for _, row in edges_gdf.iterrows():
        u = row[source_col]
        v = row[target_col]
        attrs = row.drop([source_col, target_col]).to_dict()
        G.add_edge(u, v, **attrs)
    
    return G
 
def start_nodes_for_population(df_pop,nodes,driveway_dist, node_id_col = 'node_id'):
    '''Finds for each population point the nearest node on a graph within the driveway_dist distance  '''
    
    def dictionaries_for_coverage(df_pop):
        df_pop['indx'] = df_pop.index
        snodes = df_pop.groupby('start_node').agg({"id":list, 'VALUE':'sum'})
        node_pop_dict = snodes.id.to_dict()
        node_pop_dict_cov = snodes.VALUE.to_dict()
        return node_pop_dict, node_pop_dict_cov

    #calcualte where df_pop accesses the road
    df_pop = gpd.sjoin_nearest(df_pop,nodes[['geometry',node_id_col]], how='left',max_distance=driveway_dist, 
                               distance_col='dist_startnode').rename({node_id_col:'start_node'},axis=1)
                               
    #create a dataframe of population points that are within a dist-50m range of their nodes
    pop_wir = df_pop[~df_pop.start_node.isnull()].reset_index(drop=True)

    #create dictionaries needed
    node_pop_dict, node_pop_dict_cov = dictionaries_for_coverage(pop_wir)
    return df_pop, pop_wir, node_pop_dict, node_pop_dict_cov  

def DBSCAN_pop(pop_wir, buf_opt):
     from sklearn.cluster import DBSCAN

     X = pop_wir.loc[:,['X','Y']].to_numpy()
     ac = DBSCAN(eps=buf_opt, min_samples=1)
     ac.fit(X)

     vc = pd.Series(ac.labels_).value_counts()
     d = dict(zip(vc.index, range(len(vc))))
     return [d[i] for i in ac.labels_]
      
def road_heatmap(c, df_pop, G, edges, val, dist, runtime=False, col='cluster_order'):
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
    import pandas as pd
    import networkx as nx
    from shapely import union_all
    
    def list_of_geoms(item):
        if item.geom_type == 'LineString': return [item]
        return [g for g in item.geoms]
    def routes_surpassing(g, catchment):
        return [i for i,v in catchment.items() if g.intersects(v)]
    def flatten(lst):
        return [l for subl in lst for l in subl]
    def map_list(list, d):
        return flatten([d[i] for i in list])
    def sum_coverage(l, d):
        return sum([d[i] for i in l])

    def road_heatmap_split(df_pop, c, G, edges, dist=dist):
        """returns the basis of geometries of the heat map based on roads
           df_pop         : geodataframe of population data
           c              : cluster number  
           G              : networkx network of roads in same crs as df_pop
           edges          : geodataframe of road nework 
           dist           : max traveling distance"""

        def find_catchment_area(start_node, dist=dist, G=G, edges=edges):
            import networkx as nx
            result = nx.single_source_dijkstra(G, start_node, weight='length', cutoff=dist)
            if len(result[1]) == 1: return []
            else:
                return flatten([ [(int(min(l[i],l[i+1])),int(max(l[i],l[i+1]))) for i in range(len(l)-1)] for l in result[1].values() if len(l)>0])

        def catchment_dictionary(clust_df_pop, G, edges, dist=dist):
            catchment_area = {int(strn) : find_catchment_area(start_node = strn, G=G, edges=edges, dist=dist) for strn in (clust_df_pop.start_node.unique())}
            filt_catchment = {int(strn) : catchment_area[strn] for strn in clust_df_pop.start_node.unique() 
                              if catchment_area[strn] != []}
            return filt_catchment

        def combine_geometries_with_equal_coverage(df):
            df.start_nodes = df.start_nodes.apply(tuple)
            df = df.groupby('start_nodes').agg({'geometry': union_all, 'edge':list}).reset_index()
            df = df.set_geometry('geometry', crs=df_pop.crs)
            df.start_nodes = df.start_nodes.apply(list)
            return df
    
        catchment = catchment_dictionary(df_pop, G, edges, dist=dist)
        reverse_catchment = invert_dictionary_with_lists_as_values(catchment)
        df = gpd.GeoDataFrame({'edge':reverse_catchment.keys(), 'start_nodes':reverse_catchment.values(), 'geometry':edges.loc[reverse_catchment.keys(),'geometry'].to_list()}, crs=df_pop.crs)
        return combine_geometries_with_equal_coverage(df)

    def combine_geometries_with_equal_coverage(df):
        df.start_nodes = df.start_nodes.apply(tuple)
        df = df.groupby('start_nodes').agg({'geometry': union_all}).reset_index()
        df = df.set_geometry('geometry', crs=df_pop.crs)
        df.start_nodes = df.start_nodes.apply(list)
        return df

    s0 = time.time()
    #calcualte catchment areas and split the road segements by overlapping 
    df = road_heatmap_split(df_pop, c, G, edges, dist=dist)
    s1 = time.time()
    
    if len(df)==0: return (df,(s1-s0, 0)) if runtime else df
    
    node_pop_dict = df_pop[['start_node','indx']].groupby('start_node').agg(list)['indx'].to_dict()
    df['pop_pts_index'] = df.start_nodes.parallel_apply(map_list, d=node_pop_dict)
    #caluclate the coverage from the households that the edges cover
    df['coverage'] = [val[l].sum() for l in df.pop_pts_index] 
    end = time.time()
    
    df['cluster'] = c
    #return the df and the running time if desired
    # catchments, coverage, pop_indexes
    return (df, (s1-s0, end-s1)) if runtime else df
    




