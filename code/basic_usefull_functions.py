import geopandas as gpd
import pandas as pd


def flatten(lst):
    return [l for subl in lst for l in subl]
def mean(l):
    return sum(l)/len(l)
def percentage(subl,l, d=2):
    return round(100*subl/l,d)
def list_to_gdf(list):
    return gpd.GeoDataFrame({'geometry':list}, crs='32634')
def flatten_unique(lst):
    return list(set().union(*lst))
def coverage_from_index(row, val):
    return sum(val[row])
def pop_p_sq_km(df, buf_opt):
    return len(df)/(df.buffer(buf_opt).unary_union.area/ (1000**2))
def invert_dictionary_with_lists_as_values(d):
    inverse = {}
    for k,v in d.items():
        for x in v:
            inverse.setdefault(x, []).append(k)
    return {k:list(set(v)) for k,v in inverse.items()} 
def dataframe_to_latex_multiline_headers(df: pd.DataFrame, rounding=3):
    """
    Converts a Pandas DataFrame (including its index) to LaTeX table format with multi-line headers and prints the LaTeX code.
    
    Parameters:
    df (pd.DataFrame): The DataFrame to convert to LaTeX.
    """
    # Start the LaTeX table environment
    num_cols = len(df.columns) + 1  # Adding 1 for the index column
    latex_code = "\\begin{table}[h!]\n\\centering\n\\begin{tabular}{" + "|".join(["c"] * num_cols) + "}\n"
    latex_code += "\n"
    
    # Add index name (if it exists) and column names (with manual line breaks for long headers)
    index_name = df.index.name if df.index.name else " "
    latex_code += "\\textbf{" + str(index_name) + "} & "
    
    # Example of manually splitting long headers with "\\" for multi-line headers
    latex_code += " & ".join(["\\textbf{" + str(col).replace(" ", " \\\\ ") + "}" for col in df.columns]) + " \\\\ \\hline\n"
    
    # Add rows with the index
    for index, row in df.iterrows():
        latex_code += "\\textbf{" +str(index) + "} & " + " & ".join([str(round(item, rounding)) for item in row]) + " \\\\ \\hline\n"
    
    # End the LaTeX table environment
    latex_code += "\\end{tabular}\n\\caption{Table caption here}\n\\label{tab:label}\n\\end{table}"
    
    print(latex_code)



#
