# Load packages, basic functions and data
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import intersection_all, union_all, box
from shapely.ops import Point, nearest_points, LineString
import time

from basic_usefull_functions import *

def solution_coordinate_to_polygon(coordinate, df_pop):
    if type(coordinate)==tuple:
        coordinate = Point(coordinate)
    nearby_pop = df_pop.intersects(coordinate.buffer(buf_opt))
    return intersection_all(df_pop[nearby_pop].buffer(buf_opt).to_list())

def distance_heatmap_for_polygon(poly, df_surr_pop, spacing_intensity=50, plot=True,  show_optimal_loc=True, return_df=True, mean_dist=True, weighted=True, crs_='32634'):
    from scipy.spatial import distance_matrix
    def generate_grid_in_polygon(polygon, spacing = 250, crs_=crs_):
        import numpy as np
        from shapely.geometry import Point,Polygon
        import geopandas as gpd
        ''' This Function generates evenly spaced points within the given GeoDataFrame.
            The parameter 'spacing' defines the distance between the points in coordinate units. '''
        minx, miny, maxx, maxy = polygon.bounds    
        # Square around the country with the min, max polygon bounds
        # Now generate the entire grid
        x_coords = list(np.arange(np.floor(minx), int(np.ceil(maxx)), spacing))
        y_coords = list(np.arange(np.floor(miny), int(np.ceil(maxy)), spacing))
        mg = np.meshgrid(x_coords, y_coords)
        grid = [Point(x) for x in zip(mg[0].flatten(), mg[1].flatten())]
        grid_df = gpd.GeoDataFrame({'geometry':grid}, crs=crs_)

        extracted_grid = gpd.clip(grid_df, polygon)
        extracted_grid = extracted_grid.reset_index(drop=True)
        return (extracted_grid)
        
    a,b,c,d = poly.bounds
    spacing = min([c-a, d-b])/spacing_intensity

    df = generate_grid_in_polygon(poly, spacing)
    dm = distance_matrix([(p.x,p.y) for p in df.geometry], [(p.x,p.y) for p in df_surr_pop.geometry])
    if weighted:
        df['weighted_mean_dist'] = [sum([distances*weight for distances,weight in zip(r,df_surr_pop.VALUE)])/df_surr_pop.VALUE.sum() for r in dm]
    if mean_dist: 
        df['mean_dist'] = [r.mean() for r in dm]
    
    if plot:
        df2 = df.copy()
        df2['geometry'] = df2.buffer(spacing/2, cap_style='square')
        
        fig,ax= plt.subplots()
        if weighted: df2.plot(ax=ax, column='weighted_mean_dist', cmap='coolwarm', marker='s', markersize=19, legend='True')
        else: df2.plot(ax=ax, column='mean_dist', cmap='coolwarm', marker='s', markersize=19, legend='True')
        df_surr_pop.plot(ax=ax, column='VALUE')

        if show_optimal_loc:
            if weighted:
                min_ind = np.where(np.array(df.weighted_mean_dist) == np.array(df.weighted_mean_dist).min())
            else:
                min_ind = np.where(np.array(df.mean_dist) == np.array(df.mean_dist).min())  
            df2.loc[min_ind].plot(ax=ax, marker='s', color='yellow')
            df.loc[min_ind].buffer(0.6*spacing/2, cap_style='square').plot(ax=ax, marker='s', color='black')
        plt.show()
    if return_df: return df
    

