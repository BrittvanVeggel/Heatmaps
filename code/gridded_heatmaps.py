import geopandas as gpd
from math import floor
import matplotlib.pyplot as plt
import pandas as pd
from shapely import union_all
from tqdm import tqdm
import time

from settings_any_input import *
from heatmap_visualize import *
from load_data_hms import *
import dominance_tools as dt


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
    
def find_relevant_indexes(hm):
    #first elements')
    first_elts = list(hm.pop_pts_index.apply(lambda l:l[0]))
    #dictionary of waterpoints per population point')
    d = hm.pop_pts_index.to_dict()
    d2 = invert_dictionary_with_lists_as_values(d)
    d2 = {k:set(v) for k,v in d2.items()}
    #dict of points with lengths')
    lens_index = {l:set(hm.loc[hm.nr_cov > l].index) for l in hm.nr_cov.unique()}
    return {i:list(d2[e].intersection(lens_index[length])) for i,e,length in (zip(hm.index,first_elts,hm.nr_cov))}#, total=len(hm)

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
    for i,st,sets in (zip(hm[b_filt].id, 
                             hm[b_filt].set_cov,
                             hm[b_filt].sets)): #, total=sum(b_filt)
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
    
    