import meteostat as ms
from datetime import date
import json
import pandas as pd

with open('meteo/full.json', 'r', encoding="utf-8") as file:
    data = json.load(file)

FR = [e for e in data if e.get("country") == "FR"]
print(f"{len(FR)} stations françaises trouvées")

START = date(2024, 1, 1)
END   = date(2026, 4, 13)
all_df = None
for element in FR:
    station_id = element["id"]
    name = element['name']['en']
    latitude = element["location"]["latitude"]
    longitude = element["location"]["longitude"]
    elevation = element["location"]["elevation"]

    #print(f"Test station : {station_id} — {name}")
    #print(element)
    data_hourly = ms.hourly(
        ms.Station(id=station_id),
        start=START,
        end=END,
        timezone="Europe/Paris"
    )

    df = data_hourly.fetch()
    if df is None:
        #print("No df available")
        continue
    df["location"] = name
    df["longitude"] = longitude
    df["latitude"] = latitude
    df["elevation"] = elevation

    if all_df is None:
        all_df = df
    else:
        all_df = pd.concat([all_df, df])
    
all_df.to_parquet("meteo.parquet")