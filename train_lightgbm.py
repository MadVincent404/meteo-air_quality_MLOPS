import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
import mlflow
import yaml
from sklearn.model_selection import TimeSeriesSplit
import shap
import matplotlib.pyplot as plt
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def objective(trial, lgb_cfg, train_df, search, cible):
    with mlflow.start_run(nested=True):

        params = {
            "objective": lgb_cfg['objective'],
            "n_estimators": lgb_cfg['n_estimators'],
            "random_state": 42,
            "verbosity": -1,
            "num_leaves": trial.suggest_int("num_leaves", search['num_leaves']['min'], search['num_leaves']['max']),
            "max_depth": trial.suggest_int("max_depth", search['max_depth']['min'], search['max_depth']['max']),
            "learning_rate": trial.suggest_float("learning_rate", search['learning_rate']['min'], search['learning_rate']['max'], log=True),
            "subsample": trial.suggest_float("subsample", search['subsample']['min'], search['subsample']['max']),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", search['colsample_bytree']['min'], search['colsample_bytree']['max']),
            "min_child_samples": trial.suggest_int("min_child_samples", search['min_child_samples']['min'], search['min_child_samples']['max']),
        }

        mlflow.log_params(params)

        tscv = TimeSeriesSplit(n_splits=5, test_size=250)
        scores_rmse = []

        indices = np.arange(len(train_df))

        for fold, (train_idx, test_idx) in enumerate(tscv.split(indices)):

            # Fix : variables locales pour eviter l'ecrasement de train_df
            fold_train = train_df.iloc[train_idx]
            fold_test  = train_df.iloc[test_idx]

            X_train, y_train = fold_train.drop(columns=cible), fold_train[cible]
            X_test,  y_test  = fold_test.drop(columns=cible),  fold_test[cible]

            modele = lgb.LGBMRegressor(**params)

            early_stopping_cb = lgb.early_stopping(stopping_rounds=50, verbose=False)

            modele.fit(
                X_train, y_train,
                eval_set=[(X_test, y_test)],
                callbacks=[early_stopping_cb]
            )

            fold_mse  = modele.best_score_['valid_0']['l2']
            fold_rmse = np.sqrt(fold_mse)

            scores_rmse.append(fold_rmse)
            mlflow.log_metric(f"rmse_fold_{fold}", fold_rmse)

        mean_cv_rmse = float(np.mean(scores_rmse))
        mlflow.log_metric("mean_cv_rmse", mean_cv_rmse)

        return mean_cv_rmse


if __name__ == "__main__":
    try:
        with open("params.yaml", "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except FileNotFoundError:
        logging.error("Le fichier params.yaml est introuvable.")
        exit(1)

    try:
        lgb_cfg     = config['lightgbm_training']
        search      = lgb_cfg['search_space']
        train_files = config['preprocessing']['train_name']
        test_files  = config['preprocessing']['test_name']
        targets     = config['preprocessing']['targets']
        titles      = config['preprocessing']['titles']
    except KeyError as e:
        logging.error(f"Parametre manquant dans le fichier YAML : {e}")
        exit(1)

    mlflow.set_tracking_uri("sqlite:///mlruns.db")

    for index, train_file in enumerate(train_files):

        test_file = test_files[index]
        cible     = targets[index]
        title     = titles[index]

        data_path = Path(train_file)
        if not data_path.exists():
            raise FileNotFoundError(f"Fichier manquant: {data_path}")

        if Path(train_file).exists() and Path(test_file).exists():
            train_df = pd.read_parquet(train_file)
            test_df  = pd.read_parquet(test_file)

            #preprocess



        else:
            logging.warning(f"Fichiers introuvables pour {title}, passage au suivant.")
            continue

        # Guard : supprimer toute colonne object residuelle
        obj_cols = train_df.select_dtypes(include='object').columns.tolist()
        if obj_cols:
            logging.warning(f"Colonnes object supprimees : {obj_cols}")
            train_df = train_df.drop(columns=obj_cols)
            test_df  = test_df.drop(columns=obj_cols)

        mlflow.set_experiment(title)

        with mlflow.start_run(run_name="Optuna_LightGBM"):

            logging.info(f"Demarrage de l'optimisation Bayesienne LightGBM pour {title}...")

            study = optuna.create_study(
                direction="minimize",
                study_name=f"LGBM_{title}_Tuning"
            )
            study.optimize(
                lambda trial: objective(trial, lgb_cfg, train_df, search, cible),
                n_trials=30
            )

            logging.info(f"Meilleure RMSE : {study.best_value}")
            logging.info(f"Meilleurs hyperparametres : {study.best_params}")

            best_params = study.best_trial.params
            best_params.update({
                "n_estimators": 500,
                "random_state": 42,
                "verbosity": -1
            })

            modele_final = lgb.LGBMRegressor(**best_params)
            X_all = train_df.drop(columns=cible)
            y_all = train_df[cible]
            modele_final.fit(X_all, y_all)

            mlflow.lightgbm.log_model(
                modele_final,
                artifact_path=f"best_lightgbm_model_{title}",
                registered_model_name=f"Champion_LightGBM_{title}"
            )

            logging.info("Generation des explications SHAP...")

            explainer   = shap.TreeExplainer(modele_final)
            # Fix : drop de la cible sur test_df avant SHAP
            X_recent    = test_df.drop(columns=cible).tail(30)
            shap_values = explainer.shap_values(X_recent)

            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_recent, show=False)
            plt.tight_layout()

            shap_path = f"{title}_lightgbm_shap_summary.png"
            plt.savefig(shap_path)
            plt.close()

            mlflow.log_artifact(shap_path, artifact_path="explicabilite")

            logging.info(f"Entrainement et Explicabilite termines pour {title}.")
