import json
import boto3
import requests
import pandas as pd
import time
import os
from io import StringIO
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

API_KEY  = os.getenv("GEODIS_AIR_QUALITY_API_KEY")
BASE_URL = "https://www.geodair.fr/api-ext"
HEADERS  = {"accept": "text/csv; charset=UTF-8", "apikey": API_KEY}
BUCKET   = os.environ.get("APP_S3_BUCKET", "dataviz-france-prod")

POLLUANTS   = {"03":"NO2","24":"PM2.5","39":"PM10","08":"O3","02":"NO"}
TYPE_DONNEE = "a1"

def fetch_and_parse(polluant_code, polluant_name, date_deb, date_fin):
    # Demande génération
    r = requests.get(
        f"{BASE_URL}/statistique/export",
        headers=HEADERS,
        params={"date_debut":date_deb,"date_fin":date_fin,
                "type_donnee":TYPE_DONNEE,"polluant":polluant_code},
        timeout=30
    )
    if r.status_code != 200:
        return None

    file_id = r.text.strip()

    # Téléchargement avec retry
    for _ in range(8):
        r2 = requests.get(f"{BASE_URL}/download?id={file_id}",
                          headers=HEADERS, timeout=60)
        if r2.status_code == 200 and len(r2.content) > 100:
            df = pd.read_csv(StringIO(r2.text), sep=";")
            df["Polluant"] = polluant_name
            return df
        time.sleep(3)
    return None

def lambda_handler(event, context):
    now      = datetime.now()
    date_fin = now.strftime("%d/%m/%Y %H:%M")
    date_deb = (now - timedelta(hours=2)).strftime("%d/%m/%Y %H:%M")

    all_dfs = []
    for code, name in POLLUANTS.items():
        df = fetch_and_parse(code, name, date_deb, date_fin)
        if df is not None:
            all_dfs.append(df)
        time.sleep(1)

    if not all_dfs:
        return {"statusCode": 500, "body": "Aucune donnée"}

    full_df = pd.concat(all_dfs)

    # Normaliser colonnes
    col_map = {}
    for col in full_df.columns:
        cl = col.lower()
        if "lat" in cl:  col_map[col] = "Latitude"
        if "lon" in cl:  col_map[col] = "Longitude"
        if "vale" in cl: col_map[col] = "valeur"
    full_df = full_df.rename(columns=col_map)

    # Filtrer métropole
    full_df = full_df[
        (full_df["Latitude"]  >= 41.0) & (full_df["Latitude"]  <= 51.5) &
        (full_df["Longitude"] >= -5.5) & (full_df["Longitude"] <= 10.0)
    ]

    latest = (
        full_df.groupby(["Latitude","Longitude","Polluant"])
        .agg(valeur=("valeur","last"))
        .reset_index()
    )

    csv_buffer = latest.to_csv(index=False)
    boto3.client("s3").put_object(
        Bucket=BUCKET,
        Key="monitoring/air_stations_latest.csv",
        Body=csv_buffer.encode("utf-8")
    )

    return {
        "statusCode": 200,
        "stations": len(latest),
        "polluants": latest["Polluant"].value_counts().to_dict()
    }