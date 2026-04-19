import pandas as pd
from pathlib import Path
import argparse
import logging
import yaml
from sklearn.feature_extraction import FeatureHasher
import scipy.sparse as sp
import math

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')



def perform_feature_engineering(file_path, index, target, drops, train_name, test_name, lags, windows):
    logging.info(f"Démarrage avec paramètres : Lags={lags} jours, Moyenne Mobile={windows} jours")
    df = pd.read_parquet(file_path)

    if drops is not None:
        df = df.drop(columns=drops)
    if index != "":
        df[index] = pd.to_datetime(df[index], format="mixed", utc=True)
        df[index] = df[index].dt.tz_convert("Europe/Paris")
        df = df.set_index(index).sort_index()

    df['annee'] = df.index.year
    df['mois'] = df.index.month
    df['jour'] = df.index.day

    df['jour_semaine'] = df.index.dayofweek
    df['est_weekend'] = (df.index.dayofweek >= 5).astype(int)
    df['jour_annee'] = df.index.dayofyear
    df['trimestre'] = df.index.quarter

    for feature in target:
        cleaned_name = feature.replace(' ', '_')

        for lag in lags:
            column_name = f"{cleaned_name}_lag_{lag}"
            df[column_name] = df[feature].shift(lag)
            
        for window in windows:
            column_name = f"{cleaned_name}_roll_{window}"
            df[column_name] = df[feature].rolling(window=window).mean().shift(1)

    df = df.dropna()

    nb_datas = len(df)
    nb_tail = int(nb_datas * 0.1)

    train_name = Path(train_name)
    test_name = Path(test_name)
    
    train_name.parent.mkdir(exist_ok=True, parents=True)
    test_name.parent.mkdir(exist_ok=True, parents=True)

    split_date = df.index[nb_datas - nb_tail]
    df[df.index < split_date].to_parquet(train_name)
    df[df.index >= split_date].to_parquet(test_name)

if __name__ == "__main__":
    try:
        with open("params.yaml", "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        logging.error("Le fichier params.yaml est introuvable.")
        exit(1)
        
    # 2. Extraction des paramètres spécifiques au preprocessing
    try:
        files_path = config['preprocessing']['file_path']
        indexes = config["preprocessing"]["indexes"]
        #list_features = config["preprocessing"]["features"]
        targets = config["preprocessing"]["targets"]
        drop_columns = config["preprocessing"]["drop_columns"]
        trains_name = config['preprocessing']['train_name']
        tests_name = config['preprocessing']['test_name']
        lags = config['preprocessing']['lags_jours']
        windows = config['preprocessing']['fenetre_moyenne_mobile']
        fh_cols    = config["preprocessing"].get("Feature_Hashing", [])
        fh_features = config["preprocessing"].get("fh_features", [])


    except KeyError as e:
        logging.error(f"Paramètre manquant dans le fichier YAML : {e}")
        exit(1)
    
    # 3. Lancement
    for index, file_path in enumerate(files_path):
        data_path = Path(file_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Fichier manquant: {data_path}")
        
        train_name = trains_name[index]
        test_name = tests_name[index]
        index_data = indexes[index]
        drops = drop_columns[index]

        #features = list_features[index]
        target = targets[index]

        if Path(train_name).exists() and Path(test_name).exists():
            continue

        perform_feature_engineering(file_path=file_path,
                                    index=index_data,
                                    target=target,
                                    drops=drops,
                                    train_name=train_name,
                                    test_name=test_name,
                                    lags=lags,
                                    windows=windows)
