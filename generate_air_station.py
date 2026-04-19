import pandas as pd
import numpy as np
import boto3

df1 = pd.read_parquet("train_data/train_air_quality.parquet")
df2 = pd.read_parquet("train_data/test_air_quality.parquet")
df  = pd.concat([df1, df2]).reset_index()

# Filtrer France métropolitaine
df = df[
    (df["Latitude"]  >= 41.0) & (df["Latitude"]  <= 51.5) &
    (df["Longitude"] >= -5.5) & (df["Longitude"] <= 10.0)
]

time_col = df.columns[0]
latest = (
    df.sort_values(time_col)
    .groupby(["Latitude", "Longitude", "Polluant"])
    .agg(valeur=("valeur", "last"))
    .reset_index()
)

print(f"Stations : {len(latest)}")
print(latest["Polluant"].value_counts())

# Test Paris
lat, lon = 48.86, 2.35
dlat = np.radians(latest["Latitude"] - lat)
dlon = np.radians(latest["Longitude"] - lon)
a    = (np.sin(dlat/2)**2
        + np.cos(np.radians(lat))
        * np.cos(np.radians(latest["Latitude"]))
        * np.sin(dlon/2)**2)
latest["dist_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))
paris = latest[latest["dist_km"] <= 50]
print(f"Paris < 50km : {len(paris)}")
print(paris[["Polluant","valeur","dist_km"]].sort_values("dist_km").head(10))
latest = latest.drop(columns=["dist_km"])

latest.to_csv("air_stations_latest.csv", index=False)

boto3.client("s3", region_name="eu-west-3").upload_file(
    "air_stations_latest.csv",
    "dataviz-france-prod",
    "monitoring/air_stations_latest.csv"
)
print("Upload S3 OK")