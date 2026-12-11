import matplotlib.pyplot as plt
import numpy as np
import pandas as pd   
import geopandas as gpd
from tqdm import tqdm
 
# from SETTINGS import *
# from settings_input import *
# from settings_road import *
from settings_any_input import *
  

def flatten(lst):
     return [l for subl in lst for l in subl]

def tune_data(df_pareto, path_pop = PATH_FOR_DATA+'/population_points_WD_xy.csv'):

    dictio = {v:k for k,v in enumerate(df_pareto.Cluster.unique())}
    df_pareto['cluster_enum'] = df_pareto.Cluster.map( dictio )

    df_pareto.MaxNumberWaterwells = df_pareto.MaxNumberWaterwells.astype(int)
    df_cov = df_pareto.pivot(index='cluster_enum', columns='MaxNumberWaterwells', values='Households covered')
    df_cov[0]=0

    M = {c:df_pareto.loc[df_pareto.cluster_enum==c,'MaxNumberWaterwells'].max() for c in dictio.values()}
    M[max(M.keys())+1] = df_cov.shape[1]

    if type(path_pop) == str:
        tot_pop = pd.read_csv(path_pop, sep=';').VALUE.sum()
    elif type(path_pop) in [gpd.geodataframe.GeoDataFrame, pd.core.frame.DataFrame]:
        tot_pop = path_pop.VALUE.sum()
    else:
        raise Exception('Cannot work with path_pop variable as its not a dataframe or path string!')
    df_pareto.set_index(['Cluster','MaxNumberWaterwells'], drop=False, inplace=True)
    if type((df_pareto['Solution_coords'].to_list())[0])==str:
        import ast
        df_pareto.Solution_coords = df_pareto.Solution_coords.apply(ast.literal_eval)

    return df_pareto, df_cov, M, tot_pop

def load_and_tune_data(path = '../results/hm_input_VF_final_0.001_optimal_coverage.csv',
                      path_pop = '../data/population_points_WD_xy.csv'):
    df_pareto = pd.read_csv(path, sep=';').drop('Unnamed: 0', axis=1)
    df_pareto.set_index(['Cluster','MaxNumberWaterwells'], drop=False, inplace=True)
    
    df_cov, M, tot_pop = tune_data(df_pareto, path_pop=path_pop)
    return df_pareto, df_cov, M, tot_pop

def p(n,j, df_cov):
    if (n>=len(df_cov)) or (n<0): return 0
    if j >= df_cov.shape[1]: return 0
    if j <= df_cov.shape[1] :
        pnj = df_cov.loc[n, j]
        if pd.isnull(pnj):
            return df_cov.loc[n].max()
        else: return pnj
    else:
        return df_cov.loc[n].max()
  
def V(n,i, memo, M, df):
    # memo[(n,i)] = (Vni, k), where n is cluster number, i is number of wells distributed and k is the number of wells assigned to n
    if (n,i) in memo.keys(): return memo[(n,i)][0], memo
    elif n==-1 or i==0: 
        memo[(n,i)] = (0,0)
        return 0, memo
    else: 
        res = []
        for k in range(0,min(i,M[n])+1):
            Vnmin1imink, memo = V(n-1, i-k, memo,M, df)
            res.append(Vnmin1imink + p(n,k, df))
        Vni = max(res)
        memo[(n,i)] = (Vni, res.index(Vni))
        return memo[(n,i)][0], memo

def allocate_optimally(nr_facilities, df_pareto, df_cov, M):
    par = dict()
    memo= {}
    print('Allocating optimally')
    for j in tqdm(range(1,nr_facilities)):
        Vni, memo = V(max(M.keys()), j, memo, M, df_cov)
        par[j] = Vni
    return memo, par  

def plot_pareto(par, percentage=False, tot_pop=1):
    if percentage:
        plt.plot(par.keys(), [100*cov/tot_pop for cov in par.values()])
        plt.ylabel('Coverage (%)')
    else:
        plt.plot(par.keys(), par.values())
        plt.ylabel('Coverage (#)')
    plt.xlabel('Number of wells')
    plt.grid()
    plt.show()

def reconstruct_solution(nr_facilities,memo, cov_dict=True):
    #finds the distribution for a solution with nr_facilities
    nr_clusters,max_facilities = max(memo.keys())
    nr_clusters-=1
    
    if nr_facilities > max_facilities: raise Error('Too many facilities')
        
    k = 0
    sol = {}
    cov = {}
    
    for cluster in range(nr_clusters, -1, -1):
        cov[cluster], nr_wells = memo[(cluster, nr_facilities-k)]
        k+=nr_wells
        if nr_wells > 0: 
            sol[cluster] = nr_wells
    if cov_dict: return sol, cov
    else: return sol, cov[nr_clusters]

def create_df_sol(memo, df_pareto, nr_wells = range(1, 100, 5), save=True, name=CASENAME):
    
    def sol_original_subclusters(sol, og_clust = dict(enumerate(df_pareto.Cluster.unique()))):
        return {float(og_clust[k] ):v for k,v in sol.items()}

    def sol_original_cluster(r, maxclust = int(df_pareto.Cluster.max())):
        r2 = {i: sum([v for c,v in r.items() if c>=i and c<i+1]) for i in range(maxclust)}
        return {float(k):int(v) for k,v in r2.items() if v>0}
    
    def intify(i):
        return i if ((0>=i) and (i<1)) else int(i)  
    def get_coords(sol, df_pareto=df_pareto):
        try: return flatten([df_pareto.loc[(intify(c), int(n)), 'Solution_coords'] for (c,n) in sol.items()])
        except: return []
        # return {i[0]:df_pareto.loc[i, 'Solution_coords'] for i in sol.items()}

    df = pd.DataFrame(columns = ['coverage','sol_distribution', 'coordinates'], index = nr_wells)

    print('Reconstructing solution')
    coverage = []
    sol_distr = []
    for j in tqdm(nr_wells):
        sol, cov = reconstruct_solution(j,memo,cov_dict=False)
        coverage.append(cov)
        sol_distr.append(sol_original_subclusters(sol))
        
    df['coverage'] = coverage
    df['sol_distribution'] = sol_distr
    
    if type((df_pareto['Solution_coords'].to_list())[0])==str:
        import ast 
        df_pareto.Solution_coords = df_pareto.Solution_coords.apply(ast.literal_eval)
    df['coordinates'] = df.sol_distribution.apply(get_coords)
    if save:
        df.to_csv('../results/different_solutions_'+name+'.csv')

    return df
    
def create_df_from_memo(memo, save=True, name=''):
    res = pd.DataFrame(memo).T
    # res.drop(-1, level=0,axis=0, inplace=True)
    res = res.rename({0: 'coverage', 1: 'nr_wells_last_cluster'}, axis=1)
    if save:
        res.to_csv(PATH_FOR_RESULTS+'/memo_'+name+'.csv')
    return res
   
   
    
if False: #ONLY_APPLY_DYNAMIC_PROGRAMMING:
    import time
    optimal_coverage = pd.read_csv(PATH_FOR_RESULTS+CASENAME+'_optimal_coverage.csv', sep = ';')    
    # df_pop = gpd.read_file(PATH_FOR_RESULTS+CASENAME+'_'+'_final_pop_set.geojson', driver = 'GeoJSON')
    df_pop = gpd.read_file(PATH_FOR_RESULTS+'hm_input_final____final_pop_set.geojson', driver = 'GeoJSON')
    
    optimal_coverage, df_cov, M, tot_pop = tune_data(optimal_coverage, path_pop = df_pop)
    s = time.time()
    memo, par = allocate_optimally(sum(M.values()), optimal_coverage, df_cov, M)
    f = time.time()
    print(f-s, ' seconds runtime to find the optimal allocation')
    if SAVE_MEMO:
        df = create_df_from_memo(memo, save=True, name=CASENAME)
        
    df_sol = create_df_sol(memo, optimal_coverage, save=True, name=CASENAME, nr_wells= range(1,max(memo.keys())[1], 1))
    if PLOT_FINAL_PARETO:
        plot_pareto(par, percentage=True, tot_pop=tot_pop)
        plot_pareto(par, percentage=False, tot_pop=tot_pop)
    
