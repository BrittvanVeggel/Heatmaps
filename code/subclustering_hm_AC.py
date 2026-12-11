import geopandas as gpd
import pandas as pd
from shapely import union_all
from pandarallel import  pandarallel

from basic_usefull_functions import *
from settings_any_input import *

    
def split_cluster_in_2(df_pop_clustered):
    from sklearn.cluster import AgglomerativeClustering

    X = df_pop_clustered.loc[:,['X','Y']].to_numpy()
    ac = AgglomerativeClustering(n_clusters = 2, 
                                 # metric='euclidean',
                                 linkage='ward'
                                )
    ac.fit(X)
    return [i+1 for i in ac.labels_]

def recursive_clustering(pop_temp, hm, mc, mhm, p = 0, start_v = 0 , buf_opt=buf_opt):
    print(p, ' deep into the recursion with maxsize ', mc)
    labels = start_v + pd.Series(split_cluster_in_2(pop_temp), index=pop_temp.index) * (10**p)
    
    distribution = {l:list(labels[labels==l].index) for l in labels.unique()}
        
    too_large_clusters = [i for i in distribution.keys() if (len(distribution[i])>mc ) or (sum((hm.nondom_select) & (hm.intersects(union_all(pop_temp.loc[distribution[i]].buffer(buf_opt))))) >mhm) ]
                          # ((len(distribution[i])/pop_temp.loc[distribution[i]].buffer(buf_opt).unary_union.area > 0.00003) and len(distribution[i])>1000)]
    for c in too_large_clusters:
        distribution_s = recursive_clustering(pop_temp.loc[distribution[c]], hm, mc=mc, mhm=mhm, p=p+1, start_v=c)
        distribution = {j: distribution[j] for j in distribution.keys() if j!=c} | distribution_s

    return distribution

def are_partitions_are_disjoint(distribution):
    for j in res.keys():
        for i in res.keys():
            overlap = len(set(res[j]).intersection(set(res[i])))
            if (overlap > 0 ) & (i!=j): 
                return False
    return True

def create_normalized_column_from_results(res, c):
    from math import ceil, log10
    rename_clusters = {v:round(c+(k+1)/(10 ** ceil(log10(len(res)))), 7) for k,v in enumerate(res.keys())}
    return pd.Series({i:rename_clusters[k] for k,v in res.items() for i in v}).sort_index().to_list()
        
def assign_subclusters(pop_temp, c, mc, mcd, msc, double_check=False):
    distribution = recursive_clustering(pop_temp, mc = mc, mcd=mcd, msc=msc)
    if double_check:
        if not are_partitions_are_disjoint(distribution):
            raise Exception('Something has gone wrong!')
    return create_normalized_column_from_results(distribution, c)

def find_overlap_ratio_dict(too_small_clusters, df_buf):
    ratio_overlap = {}
    for i in sorted(too_small_clusters):
        for j in [k for k in too_small_clusters if k > i]:
            if df_buf.loc[i,'geometry'].intersects(df_buf.loc[j,'geometry']):
                r_i = df_buf.loc[i]
                r_j = df_buf.loc[j]
                #if the overlapping area is really large and the distance between the centroids really small
                #this ratio will become huge
                ratio_overlap[(i,j)] = r_i.geometry.intersection(r_j.geometry).area/r_i.centroid.distance(r_j.centroid) 
    return ratio_overlap

def gdf_w_buffers_and_centroids(pop_temp, too_small_clusters):
    df_buf = pd.DataFrame(index=too_small_clusters)
    for sc in too_small_clusters:
        df_buf.loc[sc,'geometry'] = pop_temp[pop_temp.subcluster==sc].buffer(500).unary_union
    df_buf = gpd.GeoDataFrame(df_buf, crs=pop_temp.crs)
    df_buf['centroid'] = df_buf.centroid
    return df_buf

def dict_new_clusternames(merging_clusters):
    map_cluster = {}
    for c1,c2 in merging_clusters:
        if c1 in map_cluster.keys():
            map_cluster[c2] = map_cluster[c1]
        elif c2 in map_cluster.keys():
            map_cluster[c1] = map_cluster[c2]
        else:
            map_cluster[c1] = min(c1,c2)
            map_cluster[c2] = min(c1,c2)
    return map_cluster
      
def recombine_too_small_clusters(pop_temp, msc, threshold=200):
    # filter out clusters that are too small
    x = pop_temp.subcluster.value_counts()
    too_small_clusters = x[x<msc].index
    
    #if there are more clusters that are too small
    if len(too_small_clusters)>1:
        #create geodataframe with unions of the buffers of these 
        df_buf = gdf_w_buffers_and_centroids(pop_temp, too_small_clusters)
        
        #test what clusters with a high ratio in overlapping area vs centroid distance
        ratio_overlap = find_overlap_ratio_dict(too_small_clusters, df_buf)
        
        #merge clusters with a high overlap:distance ratio
        merging_clusters = [k for k,v in ratio_overlap.items() if v>threshold]
        map_cluster = dict_new_clusternames(merging_clusters)
        
        #assign to pop_temp
        changing_clusters = pop_temp.subcluster.isin(map_cluster.keys())
        pop_temp.loc[changing_clusters,'subcluster'] = pop_temp.loc[changing_clusters,'subcluster'].map(map_cluster)  
    
    return pop_temp.subcluster



################ FOR ROADS ################
def create_normalized_column_from_results(res, c):
    from math import ceil, log10
    rename_clusters = {v:round(c+(k+1)/(10 ** ceil(log10(len(res)))), 7) for k,v in enumerate(res.keys())}
    return pd.Series({i:rename_clusters[k] for k,v in res.items() for i in v}).sort_index().to_list()

def split_cluster_in_n(df_pop_clustered, n, c):
    from sklearn.cluster import AgglomerativeClustering

    X = df_pop_clustered.loc[:,['X','Y']].to_numpy()
    ac = AgglomerativeClustering(n_clusters = n, 
                                 metric='euclidean',
                                 linkage='average'
                                )
    ac.fit(X)
    labels =  pd.Series([i+1 for i in ac.labels_])
    res = {l:list(labels[labels==l].index) for l in labels.unique()}
    return create_normalized_column_from_results(res, c)

def DBSCAN_pop(pop_wir, buf_opt):
    from sklearn.cluster import DBSCAN

    X = pop_wir.loc[:,['X','Y']].to_numpy()
    ac = DBSCAN(eps=buf_opt, min_samples=1)
    ac.fit(X)

    vc = pd.Series(ac.labels_).value_counts()
    d = dict(zip(vc.index, range(len(vc))))
    return [d[i] for i in ac.labels_]


# def split_cluster_in_2(df_pop_clustered):
#     from sklearn.cluster import AgglomerativeClustering
#
#     X = df_pop_clustered.loc[:,['X','Y']].to_numpy()
#     ac = AgglomerativeClustering(n_clusters = 2,
#                                  metric='euclidean',
#                                  linkage='ward'
#                                 )
#     ac.fit(X)
#     return [i+1 for i in ac.labels_]
#
# def recursive_clustering(pop_temp, mc=MAX_CLUSTER_SIZE, p = 0, start_v = 0 ):
#     print(p, ' deep into the recursion')
#     labels = start_v + pd.Series(split_cluster_in_2(pop_temp), index=pop_temp.index) * (10**p)
#
#     distribution = {l:list(labels[labels==l].index) for l in labels.unique()}
#     too_large_clusters = [i for i in distribution.keys() if len(distribution[i])>mc]
#
#     for c in too_large_clusters:
#         distribution_s = recursive_clustering(pop_temp.loc[distribution[c]], p=p+1, start_v=c)
#         distribution = {j: distribution[j] for j in distribution.keys() if j!=c} | distribution_s
#
#     return distribution
#
# def are_partitions_are_disjoint(distribution):
#     for j in res.keys():
#         for i in res.keys():
#             overlap = len(set(res[j]).intersection(set(res[i])))
#             if (overlap > 0 ) & (i!=j):
#                 return False
#     return True
#
# def create_normalized_column_from_results(res):
#     from math import ceil, log10
#     rename_clusters = {v:k/(10 ** ceil(log10(len(res)))) for k,v in enumerate(res.keys())}
#     return pd.Series({i:rename_clusters[k] for k,v in res.items() for i in v}).sort_index().to_list()
#
# def assign_subclusters(pop_temp, mc= MAX_CLUSTER_SIZE, double_check=False):
#     distribution = recursive_clustering(pop_temp, mc = mc)
#     if double_check:
#         if not are_partitions_are_disjoint(distribution):
#             raise Exception('Something has gone wrong!')
#     return create_normalized_column_from_results(distribution)
