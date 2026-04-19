import pandas as pd
import numpy as np
import json

air_quality_1 = pd.read_parquet("train_data/train_air_quality.parquet")
air_quality_2 = pd.read_parquet("train_data/test_air_quality.parquet")
air_quality = pd.concat([air_quality_1, air_quality_2])


meteo_1 = pd.read_parquet("train_data/test_meteo.parquet")
meteo_2 = pd.read_parquet("train_data/train_meteo.parquet")
meteo = pd.concat([meteo_1, meteo_2])

dataframes = [meteo, air_quality]
df_name = ["meteo", "air_quality"]
FEATURES = [[
    "temp_lag_1","temp_lag_2","temp_lag_6",
    "temp_lag_12","temp_lag_18","temp_lag_24",
    "temp_roll_3","temp_roll_8","temp_roll_12",
    "rhum","wspd","pres","cldc","tsun",
    "mois","jour_annee"
],  ['valeur_lag_1', 'valeur_lag_2', 'valeur_lag_3', 'valeur_lag_4',
       'valeur_lag_5', 'valeur_lag_6', 'valeur_lag_12', 'valeur_lag_18',
       'valeur_lag_24', 'valeur_roll_3', 'valeur_roll_8', 'valeur_roll_12',
       ]]


stats = {}
df = {}

for index, (dataframe, features) in enumerate(zip(dataframes, FEATURES)):
    for feature in features:
        if feature in dataframe.columns:
            col = dataframe[feature].dropna()
            stats[feature] = {
            "mean":      float(col.mean()),
            "std":       float(col.std()),
            "quantiles": np.percentile(col, range(0,110,10)).tolist()
        }
    
    df[df_name[index]] = stats
    stats = {}
        
with open("reference_stats.json", "w") as f:
    json.dump(df, f)

print(f"Généré : {len(df)} features")