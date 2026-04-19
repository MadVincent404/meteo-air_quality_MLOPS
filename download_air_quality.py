# download_air_quality.py
import requests
import pandas as pd
import time
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

API_KEY  = os.getenv("GEODIS_AIR_QUALITY_API_KEY")
BASE_URL = "https://www.geodair.fr/api-ext"

HEADERS = {
    "accept": "text/csv; charset=UTF-8",
    "apikey": API_KEY
}

# ── Polluants à récupérer ─────────────────────────────────────────────────────
# Code Géod'air → nom lisible
POLLUANTS = {
    "03": "NO2",
    "24": "PM2.5",
    "39": "PM10",
    "08": "O3",
    "01": "SO2",
    "04": "CO",
    "02": "NO",
}

# Type de donnée : a1 = moyenne horaire
TYPE_DONNEE = "a1"

def get_polluant_codes() -> dict:
    """Récupère la liste des codes polluants depuis l'API."""
    r = requests.get(f"{BASE_URL}/polluant/export", headers=HEADERS, timeout=30)
    lines = r.text.strip().split("\n")
    codes = {}
    for line in lines[1:]:
        parts = line.split(";")
        if len(parts) >= 2:
            codes[parts[0]] = parts[1]
    return codes

def request_file(date_debut: str, date_fin: str, polluant_code: str) -> str | None:
    """
    Étape 3 — demande la génération du fichier.
    Retourne l'identifiant du fichier.
    date format : DD/MM/YYYY HH:MM
    """
    params = {
        "date_debut": date_debut,
        "date_fin":   date_fin,
        "type_donnee": TYPE_DONNEE,
        "polluant":   polluant_code
    }
    r = requests.get(
        f"{BASE_URL}/statistique/export",
        headers=HEADERS,
        params=params,
        timeout=30
    )
    if r.status_code == 200:
        return r.text.strip()
    print(f"Erreur génération {polluant_code} : {r.status_code} {r.text}")
    return None

def download_file(file_id: str, max_retries: int = 20) -> str | None:
    url = f"{BASE_URL}/download?id={file_id}"
    for attempt in range(max_retries):
        r = requests.get(url, headers=HEADERS, timeout=60)
        if r.status_code == 200 and len(r.content) > 100:
            # Vérifier que c'est bien un CSV et pas un message d'erreur
            if ";" in r.text[:100] or "," in r.text[:100]:
                return r.text
        print(f"  Attente fichier (tentative {attempt+1}/{max_retries}) — status {r.status_code}...")
        time.sleep(10)
    return None

def fetch_polluant(
    polluant_code: str,
    polluant_name: str,
    date_debut: str,
    date_fin: str
) -> pd.DataFrame | None:
    """Récupère les données d'un polluant pour une période."""
    print(f"→ {polluant_name} ({polluant_code})...")

    file_id = request_file(date_debut, date_fin, polluant_code)
    if not file_id:
        return None

    print(f"  File ID : {file_id}")
    content = download_file(file_id)
    if not content:
        print(f"  Échec téléchargement {polluant_name}")
        return None

    # Parser le CSV
    from io import StringIO
    try:
        df = pd.read_csv(StringIO(content), sep=";", encoding="utf-8")
    except Exception:
        try:
            df = pd.read_csv(StringIO(content), sep=",", encoding="utf-8")
        except Exception as e:
            print(f"  Erreur parsing {polluant_name} : {e}")
            return None

    df["Polluant"] = polluant_name
    print(f"  {len(df)} lignes récupérées")
    return df

def fetch_latest(radius_hours: int = 24) -> pd.DataFrame:
    """
    Récupère les dernières données pour tous les polluants.
    Par défaut : les dernières 24 heures.
    """
    from datetime import datetime, timedelta

    now       = datetime.now()
    date_fin  = now.strftime("%d/%m/%Y %H:%M")
    date_deb  = (now - timedelta(hours=radius_hours)).strftime("%d/%m/%Y %H:%M")

    print(f"Période : {date_deb} → {date_fin}")

    all_dfs = []
    for code, name in POLLUANTS.items():
        df = fetch_polluant(code, name, date_deb, date_fin)
        if df is not None:
            all_dfs.append(df)
        time.sleep(1)  # rate limiting

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)

if __name__ == "__main__":
    df = fetch_latest(radius_hours=24)
    print(f"\nTotal : {len(df)} lignes")
    print(df.columns.tolist())
    print(df.head(3))
    df.to_parquet("air_quality_latest.parquet", index=False)
    print("Sauvegardé : air_quality_latest.parquet")