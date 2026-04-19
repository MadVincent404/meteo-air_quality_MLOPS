# app/main.py
import streamlit as st
import requests
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import boto3
import pickle
import io
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Météo & Air — XGBoost vs LightGBM",
    page_icon="🌡",
    layout="centered"
)

st.markdown("""
<style>
  .stApp { background: #f5f6fa; }
  section[data-testid="stMain"] { background: #f5f6fa; }
  html, body, [class*="css"] {
    color: #111 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }
  h1, h2, h3 { color: #111 !important; }
  div[data-testid="stTextInput"] input {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 12px !important;
    color: #111 !important;
    font-size: 1.05rem !important;
    padding: 0.7rem 1rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
  }
  div[data-testid="stTextInput"] input::placeholder { color: #9ca3af !important; }
  div[data-testid="stTextInput"] input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.1) !important;
  }
  .stat-card {
    background: #ffffff; border-radius: 12px; padding: 1rem;
    text-align: center; border: 1px solid #e5e7eb;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
  }
  .stat-label {
    font-size: 0.68rem; color: #6b7280;
    text-transform: uppercase; letter-spacing: 1px;
  }
  .stat-value { font-size: 1.2rem; font-weight: 600; color: #111; margin-top: 4px; }
  .forecast-card {
    background: #ffffff; border-radius: 10px; padding: 0.8rem 0.4rem;
    text-align: center; border: 1px solid #e5e7eb;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }
  .forecast-today { border: 2px solid #6366f1 !important; background: #f5f3ff !important; }
  .day-name { font-size: 0.75rem; color: #6b7280; }
  .day-max  { font-size: 1rem; font-weight: 600; color: #111; margin-top: 4px; }
  .day-min  { font-size: 0.8rem; color: #9ca3af; }
  .model-card {
    background: #ffffff; border-radius: 12px; padding: 1rem 1.2rem;
    border: 1px solid #e5e7eb; box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    text-align: center;
  }
  .model-label { font-size: 0.68rem; color: #6b7280; text-transform: uppercase; letter-spacing: 1px; }
  .model-value { font-size: 1.8rem; font-weight: 300; color: #111; margin: 4px 0; }
  .model-badge {
    display: inline-block; border-radius: 20px;
    padding: 2px 10px; font-size: 0.7rem; font-weight: 500;
  }
  .xgb-badge { background: #ede9fe; color: #4f46e5; border: 1px solid #c4b5fd; }
  .lgbm-badge { background: #dcfce7; color: #16a34a; border: 1px solid #86efac; }
  .air-card {
    background: #ffffff; border-radius: 12px; padding: 1rem 1.2rem;
    border: 1px solid #e5e7eb; box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    margin-bottom: 0.5rem;
  }
  .air-label { font-size: 0.72rem; color: #6b7280; text-transform: uppercase; letter-spacing: 1px; }
  .air-value { font-size: 1.6rem; font-weight: 500; margin: 4px 0; }
  .air-index { font-size: 0.82rem; font-weight: 600; }
  .stSpinner > div { border-top-color: #6366f1 !important; }
  .stCaption, [data-testid="stCaptionContainer"] p { color: #6b7280 !important; }
  hr { border-color: #e5e7eb !important; }
  [data-testid="stInfo"] {
    background: #eff6ff !important; border: 1px solid #bfdbfe !important;
    color: #1e40af !important; border-radius: 10px !important;
  }
</style>
""", unsafe_allow_html=True)

S3_BUCKET = "dataviz-france-prod"
S3_REGION = "eu-west-3"

AIR_THRESHOLDS = {
    "NO2":   [(40,"Bon","#22c55e"),(90,"Modéré","#eab308"),
              (120,"Mauvais","#f97316"),(230,"Très mauvais","#ef4444"),(999,"Dangereux","#7f1d1d")],
    "PM2.5": [(10,"Bon","#22c55e"),(20,"Modéré","#eab308"),
              (25,"Mauvais","#f97316"),(75,"Très mauvais","#ef4444"),(999,"Dangereux","#7f1d1d")],
    "PM10":  [(20,"Bon","#22c55e"),(40,"Modéré","#eab308"),
              (50,"Mauvais","#f97316"),(100,"Très mauvais","#ef4444"),(999,"Dangereux","#7f1d1d")],
    "O3":    [(60,"Bon","#22c55e"),(100,"Modéré","#eab308"),
              (130,"Mauvais","#f97316"),(240,"Très mauvais","#ef4444"),(999,"Dangereux","#7f1d1d")],
}

def get_air_index(polluant, valeur):
    thresholds = AIR_THRESHOLDS.get(polluant, AIR_THRESHOLDS["PM2.5"])
    for seuil, label, color in thresholds:
        if valeur <= seuil:
            return label, color
    return "Dangereux", "#7f1d1d"

def s3():
    return boto3.client("s3", region_name=S3_REGION)

# ── Chargement des 4 modèles ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_xgb_meteo():
    try:
        obj = s3().get_object(Bucket=S3_BUCKET, Key="models/xgb_meteo.ubj")
        tmp = "/tmp/xgb_meteo.ubj"
        with open(tmp, "wb") as f: f.write(obj["Body"].read())
        m = xgb.XGBRegressor()
        m.load_model(tmp)
        return m
    except Exception as e:
        st.warning(f"XGBoost météo indisponible : {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_lgbm_meteo():
    try:
        obj = s3().get_object(Bucket=S3_BUCKET, Key="models/lgbm_meteo.pkl")
        return pickle.loads(obj["Body"].read())
    except Exception as e:
        st.warning(f"LightGBM météo indisponible : {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_xgb_air():
    try:
        obj = s3().get_object(Bucket=S3_BUCKET, Key="models/xgb_air.ubj")
        tmp = "/tmp/xgb_air.ubj"
        with open(tmp, "wb") as f: f.write(obj["Body"].read())
        m = xgb.XGBRegressor()
        m.load_model(tmp)
        return m
    except Exception as e:
        st.warning(f"XGBoost air indisponible : {e}")
        return None

@st.cache_resource(show_spinner=False)
def load_lgbm_air():
    try:
        obj = s3().get_object(Bucket=S3_BUCKET, Key="models/lgbm_air.pkl")
        return pickle.loads(obj["Body"].read())
    except Exception as e:
        st.warning(f"LightGBM air indisponible : {e}")
        return None

# ── Stations air quality ──────────────────────────────────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def load_air_stations() -> pd.DataFrame:
    try:
        obj = s3().get_object(Bucket=S3_BUCKET, Key="monitoring/air_stations_latest.csv")
        return pd.read_csv(io.BytesIO(obj["Body"].read()))
    except Exception:
        return pd.DataFrame()

# ── Géocodage ─────────────────────────────────────────────────────────────────
def geocode(query: str):
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query, "count": 5, "language": "fr", "country": "FR"},
        timeout=10
    ).json()
    results = r.get("results", [])
    return results[0] if results else None

# ── Météo Open-Meteo ──────────────────────────────────────────────────────────
def fetch_weather(lat: float, lon: float) -> dict:
    return requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon,
            "hourly": ("temperature_2m,relativehumidity_2m,precipitation,"
                       "windspeed_10m,winddirection_10m,surface_pressure,"
                       "cloudcover,direct_radiation"),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weathercode",
            "current_weather": True,
            "past_days": 2, "forecast_days": 7,
            "timezone": "Europe/Paris"
        }, timeout=10
    ).json()

def build_meteo_features(weather: dict, lat: float, lon: float) -> pd.DataFrame:
    df = pd.DataFrame(weather["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time").sort_index().rename(columns={
        "temperature_2m":"temp","relativehumidity_2m":"rhum",
        "precipitation":"prcp","windspeed_10m":"wspd",
        "winddirection_10m":"wdir","surface_pressure":"pres",
        "cloudcover":"cldc","direct_radiation":"tsun"
    })
    now = df.index[df.index <= pd.Timestamp.now()][-1]
    row = df.loc[now].copy()

    for lag in [1,2,3,4,5,6,12,18,24]:
        t = now - timedelta(hours=lag)
        row[f"temp_lag_{lag}"] = df["temp"].get(t, np.nan)
    for w in [3,8,12]:
        row[f"temp_roll_{w}"] = df["temp"].iloc[-w-1:-1].mean()

    row["annee"]        = now.year
    row["mois"]         = now.month
    row["jour"]         = now.day
    row["jour_semaine"] = now.dayofweek
    row["est_weekend"]  = int(now.dayofweek >= 5)
    row["jour_annee"]   = now.dayofyear
    row["trimestre"]    = now.quarter

    # Ajout lat/lon/elevation — requis par LightGBM
    row["latitude"]  = lat
    row["longitude"] = lon
    row["elevation"] = _get_elevation(lat, lon)

    return pd.DataFrame([row]).select_dtypes(include=[np.number])

def _get_elevation(lat: float, lon: float) -> float:
    """Récupère l'élévation depuis Open-Meteo."""
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/elevation",
            params={"latitude": lat, "longitude": lon},
            timeout=5
        ).json()
        return float(r["elevation"][0])
    except Exception:
        return 0.0

def predict_meteo(weather: dict, lat: float, lon: float) -> tuple:
    """Retourne (xgb_pred, lgbm_pred)."""
    X = build_meteo_features(weather, lat, lon)

    # XGBoost
    xgb_pred = None
    model_xgb = load_xgb_meteo()
    if model_xgb:
        try:
            cols = model_xgb.get_booster().feature_names
            Xx   = X.reindex(columns=cols, fill_value=0)
            xgb_pred = round(float(model_xgb.predict(Xx)[0]), 1)
        except Exception:
            pass

    # LightGBM
    lgbm_pred = None
    model_lgbm = load_lgbm_meteo()
    if model_lgbm:
        try:
            cols = model_lgbm.booster_.feature_name()
            Xl   = X.reindex(columns=cols, fill_value=0)
            lgbm_pred = round(float(model_lgbm.predict(Xl)[0]), 1)
        except Exception:
            pass

    return xgb_pred, lgbm_pred

# ── Features air quality depuis la station la plus proche ─────────────────────
def build_air_features(station_row: pd.Series) -> pd.DataFrame | None:
    """
    Construit les features air quality pour la prédiction.
    Utilise la valeur actuelle et les lags/rolling de la station.
    """
    try:
        valeur = float(station_row["valeur"])
        now    = pd.Timestamp.now()

        row = pd.Series({
            "valeur":        valeur,
            "annee":         now.year,
            "mois":          now.month,
            "jour":          now.day,
            "jour_semaine":  now.dayofweek,
            "est_weekend":   int(now.dayofweek >= 5),
            "jour_annee":    now.dayofyear,
            "trimestre":     now.quarter,
        })

        # Lags approximés depuis la valeur actuelle
        # (en production on chargerait l'historique de la station)
        for lag in [1,2,3,4,5,6,12,18,24]:
            row[f"valeur_lag_{lag}"] = valeur
        for w in [3,8,12]:
            row[f"valeur_roll_{w}"] = valeur

        return pd.DataFrame([row]).select_dtypes(include=[np.number])
    except Exception:
        return None

def predict_air(station_row: pd.Series) -> tuple[float | None, float | None]:
    """Retourne (xgb_pred, lgbm_pred) pour la qualité de l'air."""
    X = build_air_features(station_row)
    if X is None:
        return None, None

    # XGBoost air
    xgb_pred = None
    model_xgb = load_xgb_air()
    if model_xgb:
        try:
            cols = model_xgb.get_booster().feature_names
            Xx   = X.reindex(columns=cols, fill_value=0)
            xgb_pred = round(float(model_xgb.predict(Xx)[0]), 1)
        except Exception:
            pass

    # LightGBM air
    lgbm_pred = None
    model_lgbm = load_lgbm_air()
    if model_lgbm:
        try:
            cols = model_lgbm.feature_name()
            Xl   = X.reindex(columns=cols, fill_value=0)
            lgbm_pred = round(float(model_lgbm.predict(Xl)[0]), 1)
        except Exception:
            pass

    return xgb_pred, lgbm_pred

# ── Stations proches ──────────────────────────────────────────────────────────
def get_nearest_air(lat: float, lon: float, radius_km: float = 50) -> pd.DataFrame:
    stations = load_air_stations()
    if stations.empty:
        return pd.DataFrame()

    # Filtrer France métropolitaine — exclut DOM-TOM
    stations = stations[
        (stations["Latitude"]  >= 41.0) & (stations["Latitude"]  <= 51.5) &
        (stations["Longitude"] >= -5.5) & (stations["Longitude"] <= 10.0)
    ].copy()

    if stations.empty:
        return pd.DataFrame()

    dlat = np.radians(stations["Latitude"]  - lat)
    dlon = np.radians(stations["Longitude"] - lon)
    a    = (np.sin(dlat/2)**2
            + np.cos(np.radians(lat))
            * np.cos(np.radians(stations["Latitude"]))
            * np.sin(dlon/2)**2)
    stations["dist_km"] = 6371 * 2 * np.arcsin(np.sqrt(a))

    nearby = stations[stations["dist_km"] <= radius_km].sort_values("dist_km")
    if nearby.empty:
        return pd.DataFrame()

    return nearby.groupby("Polluant").first().reset_index()

# ── Utilitaires ───────────────────────────────────────────────────────────────
def wmo_icon(code):
    if code == 0:            return "☀️"
    if code in [1,2]:        return "🌤️"
    if code == 3:            return "☁️"
    if code in [45,48]:      return "🌫️"
    if code in range(51,56): return "🌦️"
    if code in range(61,66): return "🌧️"
    if code in range(71,76): return "❄️"
    if code in range(80,83): return "🌧️"
    if code in [95,96,99]:   return "⛈️"
    return "🌡️"

def wmo_label(code):
    return {
        0:"Ciel dégagé",1:"Peu nuageux",2:"Partiellement nuageux",
        3:"Couvert",45:"Brouillard",48:"Brouillard givrant",
        51:"Bruine légère",53:"Bruine",55:"Bruine dense",
        61:"Pluie légère",63:"Pluie",65:"Pluie forte",
        71:"Neige légère",73:"Neige",75:"Neige forte",
        80:"Averses",81:"Averses",82:"Averses fortes",
        95:"Orage",96:"Orage+grêle",99:"Orage violent"
    }.get(code, "—")

def wind_dir(deg):
    return ["N","NE","E","SE","S","SO","O","NO"][round(deg/45)%8]

# ── Interface ─────────────────────────────────────────────────────────────────
st.markdown("## Météo & Qualité de l'air")

query = st.text_input(
    "", placeholder="Rechercher une ville...",
    label_visibility="collapsed"
)

if not query:
    st.markdown(
        "<p style='text-align:center;color:#aaa;margin-top:3rem'>"
        "Entrez une ville pour afficher les prévisions</p>",
        unsafe_allow_html=True
    )
    st.stop()

with st.spinner("Recherche..."):
    location = geocode(query)

if not location:
    st.error(f"Ville introuvable : **{query}**")
    st.stop()

lat  = location["latitude"]
lon  = location["longitude"]
name = location.get("name", query)
dept = location.get("admin2", "")
reg  = location.get("admin1", "")

with st.spinner(f"Prévisions pour {name}..."):
    weather           = fetch_weather(lat, lon)
    xgb_temp, lgbm_temp = predict_meteo(weather, lat, lon)
    air_data          = get_nearest_air(lat, lon)

current  = weather["current_weather"]
wcode    = int(current["weathercode"])
wind_spd = round(current["windspeed"])
wind_deg = current["winddirection"]
raw_temp = round(current["temperature"], 1)

# Température à afficher — moyenne XGBoost/LightGBM si les deux dispo
if xgb_temp and lgbm_temp:
    temp_show = round((xgb_temp + lgbm_temp) / 2, 1)
elif xgb_temp:
    temp_show = xgb_temp
elif lgbm_temp:
    temp_show = lgbm_temp
else:
    temp_show = raw_temp

hourly_df = pd.DataFrame(weather["hourly"])
hourly_df["time"] = pd.to_datetime(hourly_df["time"])
idx      = (hourly_df["time"] - pd.Timestamp.now()).abs().argsort().iloc[0]
now_row  = hourly_df.iloc[idx]
rhum     = int(now_row["relativehumidity_2m"])
prcp_pct = round(now_row["precipitation"] * 100)
pres     = round(now_row["surface_pressure"])

# ── En-tête ville ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1])
with col_left:
    st.markdown(
        f"<p style='font-size:1.4rem;font-weight:600;color:#111;margin:0'>{name}</p>",
        unsafe_allow_html=True
    )
    loc_str = " · ".join(filter(None, [dept, reg]))
    if loc_str:
        st.markdown(
            f"<p style='color:#6b7280;font-size:0.85rem;margin:2px 0'>{loc_str}</p>",
            unsafe_allow_html=True
        )
    st.markdown(
        f"<p style='color:#9ca3af;font-size:0.82rem;margin:2px 0'>"
        f"{datetime.now().strftime('%A %d %B %Y · %H:%M')}</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<p style='font-size:4.5rem;font-weight:300;color:#111;"
        f"line-height:1;margin:1rem 0 0'>{temp_show}"
        f"<span style='font-size:2rem;color:#9ca3af'>°C</span></p>",
        unsafe_allow_html=True
    )
with col_right:
    st.markdown(
        f"<p style='text-align:right;font-size:3.5rem;margin:0'>{wmo_icon(wcode)}</p>"
        f"<p style='text-align:right;color:#6b7280;font-size:0.95rem'>{wmo_label(wcode)}</p>",
        unsafe_allow_html=True
    )

# ── Comparaison XGBoost vs LightGBM — Météo ───────────────────────────────────
st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
st.markdown("#### Température prédite")
mc1, mc2, mc3 = st.columns(3)

mc1.markdown(
    f"<div class='model-card'>"
    f"<div class='model-label'>Open-Meteo</div>"
    f"<div class='model-value'>{raw_temp}°C</div>"
    f"<span class='model-badge' style='background:#f3f4f6;color:#6b7280;"
    f"border:1px solid #e5e7eb'>Mesure actuelle</span>"
    f"</div>", unsafe_allow_html=True
)
mc2.markdown(
    f"<div class='model-card'>"
    f"<div class='model-label'>XGBoost</div>"
    f"<div class='model-value'>{xgb_temp if xgb_temp else '—'}°C</div>"
    f"<span class='model-badge xgb-badge'>XGBoost</span>"
    f"</div>", unsafe_allow_html=True
)
mc3.markdown(
    f"<div class='model-card'>"
    f"<div class='model-label'>LightGBM</div>"
    f"<div class='model-value'>{lgbm_temp if lgbm_temp else '—'}°C</div>"
    f"<span class='model-badge lgbm-badge'>LightGBM</span>"
    f"</div>", unsafe_allow_html=True
)

# ── Stats météo ───────────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:1rem'></div>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
for col, icon, label, val in zip(
    [c1,c2,c3,c4], ["💧","🌧️","💨","🔵"],
    ["Humidité","Précipitations","Vent","Pression"],
    [f"{rhum}%", f"{prcp_pct}%",
     f"{wind_spd} km/h {wind_dir(wind_deg)}", f"{pres} hPa"]
):
    col.markdown(
        f"<div class='stat-card'>"
        f"<div style='font-size:1.4rem'>{icon}</div>"
        f"<div class='stat-label'>{label}</div>"
        f"<div class='stat-value'>{val}</div>"
        f"</div>", unsafe_allow_html=True
    )

# ── Qualité de l'air ──────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
st.markdown("#### Qualité de l'air")

if air_data.empty:
    st.info("Aucune station de mesure dans un rayon de 50 km.")
else:
    PRIORITY = ["PM2.5","PM10","NO2","O3","SO2","CO","NO"]
    polluants = [p for p in PRIORITY if p in air_data["Polluant"].values]
    polluants += [p for p in air_data["Polluant"].values if p not in PRIORITY]

    for pol in polluants[:4]:
        row_air  = air_data[air_data["Polluant"] == pol].iloc[0]
        valeur   = round(float(row_air["valeur"]), 1)
        dist     = round(float(row_air["dist_km"]), 1)
        index_label, color = get_air_index(pol, valeur)

        # Prédiction XGBoost et LightGBM pour ce polluant
        xgb_air, lgbm_air = predict_air(row_air)

        ac1, ac2, ac3 = st.columns(3)

        ac1.markdown(
            f"<div class='air-card' style='background:{color}10;border-color:{color}33'>"
            f"<div class='air-label'>{pol} — Mesure actuelle</div>"
            f"<div class='air-value' style='color:{color}'>{valeur}"
            f"<span style='font-size:0.9rem;color:#9ca3af'> µg/m³</span></div>"
            f"<div class='air-index' style='color:{color}'>{index_label}</div>"
            f"<div style='font-size:0.7rem;color:#9ca3af;margin-top:4px'>Station à {dist} km</div>"
            f"</div>", unsafe_allow_html=True
        )
        ac2.markdown(
            f"<div class='air-card'>"
            f"<div class='air-label'>{pol} — XGBoost</div>"
            f"<div class='air-value' style='color:#4f46e5'>"
            f"{xgb_air if xgb_air else '—'}"
            f"<span style='font-size:0.9rem;color:#9ca3af'> µg/m³</span></div>"
            f"<span class='model-badge xgb-badge'>XGBoost</span>"
            f"</div>", unsafe_allow_html=True
        )
        ac3.markdown(
            f"<div class='air-card'>"
            f"<div class='air-label'>{pol} — LightGBM</div>"
            f"<div class='air-value' style='color:#16a34a'>"
            f"{lgbm_air if lgbm_air else '—'}"
            f"<span style='font-size:0.9rem;color:#9ca3af'> µg/m³</span></div>"
            f"<span class='model-badge lgbm-badge'>LightGBM</span>"
            f"</div>", unsafe_allow_html=True
        )

# ── Prévisions 7 jours ────────────────────────────────────────────────────────
st.markdown("<div style='margin-top:1.5rem'></div>", unsafe_allow_html=True)
st.markdown("#### Prévisions 7 jours")
daily    = weather["daily"]
n_days   = min(7, len(daily["time"]))
cols_day = st.columns(n_days)
day_fr   = ["Lun","Mar","Mer","Jeu","Ven","Sam","Dim"]

for i, col in enumerate(cols_day):
    date  = pd.to_datetime(daily["time"][i])
    tmax  = round(daily["temperature_2m_max"][i], 1)
    tmin  = round(daily["temperature_2m_min"][i], 1)
    wc    = int(daily["weathercode"][i])
    cls   = "forecast-card forecast-today" if i == 0 else "forecast-card"
    label = "Auj." if i == 0 else day_fr[date.weekday()]
    col.markdown(
        f"<div class='{cls}'>"
        f"<div class='day-name'>{label}</div>"
        f"<div style='font-size:1.3rem;margin:4px 0'>{wmo_icon(wc)}</div>"
        f"<div class='day-max'>{tmax}°</div>"
        f"<div class='day-min'>{tmin}°</div>"
        f"</div>", unsafe_allow_html=True
    )