import os
from pathlib import Path
import pandas as pd

ALL_DATA = "air_quality_data/"

if __name__ == "__main__":
    path = Path(ALL_DATA)
    print(f"Path exist: {path.exists()}")

    files = os.listdir(path)
    print(f"Number of files: {len(files)}")
    
    full_df = None
    for file in files:
        
        file_path = path / file

        df = pd.read_csv(file_path, sep=";")
        if full_df is None:
            full_df = df
        else:
            full_df = pd.concat([full_df, df])
    
    df = pd.read_excel("fr-2025-d-lcsqa-ineris-20251209.xls")
    
    cols_to_keep = ["NatlStationCode", "Longitude", "Latitude"]

    merged_df = pd.merge(full_df, df[cols_to_keep], left_on="code site", right_on="NatlStationCode", how="left")
    merged_df.to_parquet("data/air_quality.parquet")
