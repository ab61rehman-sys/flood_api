# api.py — Flood Prediction API v2
# Aligned to flood_prediction_pipeline_v5 model (29 features)
# Deploy on Render  |  FastAPI + GradientBoosting + SHAP + LIME

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

app = FastAPI(title="UK Flood Prediction API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE          = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH    = os.path.join(BASE, "flood_model.pkl")
SCALER_PATH   = os.path.join(BASE, "flood_scaler.pkl")
LE_PATH       = os.path.join(BASE, "flood_label_encoder.pkl")
FEATURES_PATH = os.path.join(BASE, "feature_order.json")
BG_PATH       = os.path.join(BASE, "background_data.npy")
META_PATH     = os.path.join(BASE, "model_metadata.json")

model = scaler = le = shap_explainer = lime_explainer = None
FEATURES = []
meta = {}

try:
    model  = joblib.load(MODEL_PATH);  print(f"✅ Model:  {type(model).__name__}")
except Exception as e: print(f"❌ Model: {e}")
try:
    scaler = joblib.load(SCALER_PATH); print("✅ Scaler loaded")
except Exception as e: print(f"❌ Scaler: {e}")
try:
    le     = joblib.load(LE_PATH);     print(f"✅ LabelEncoder: {list(le.classes_)}")
except Exception as e: print(f"❌ LE: {e}")
try:
    with open(FEATURES_PATH) as f: FEATURES = json.load(f)
    print(f"✅ Features: {len(FEATURES)}")
except Exception as e: print(f"❌ Features: {e}")
try:
    with open(META_PATH) as f: meta = json.load(f)
except Exception: pass

if SHAP_AVAILABLE and model is not None:
    try: shap_explainer = shap.TreeExplainer(model); print("✅ SHAP ready")
    except Exception as e: print(f"⚠️  SHAP: {e}")

if LIME_AVAILABLE and os.path.exists(BG_PATH):
    try:
        bg = np.load(BG_PATH)
        lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            bg, feature_names=FEATURES,
            class_names=list(le.classes_) if le else [],
            mode="classification", discretize_continuous=True)
        print("✅ LIME ready")
    except Exception as e: print(f"⚠️  LIME: {e}")

# ── 29 Feature names (exact order from pipeline) ──────────────────────────────
# easting, northing, latitude, longitude
# wx_temp_mean, wx_temp_max, wx_temp_min
# wx_precipitation_sum, wx_rain_sum, wx_snowfall_sum
# wx_wind_speed_max, wx_wind_gusts_max, wx_humidity_mean, wx_soil_moisture_mean
# pub_month, pub_year, pub_quarter
# suitability_County to Town, suitability_Street to Parcels of land, suitability_Town to Street
# pub_season_Autumn, pub_season_Spring, pub_season_Summer, pub_season_Winter
# wx_temp_range, wx_rain_intensity, wx_precip_log, wx_snow_log, wx_wind_chill_proxy

DISPLAY_NAMES = {
    "easting":"Easting","northing":"Northing","latitude":"Latitude","longitude":"Longitude",
    "wx_temp_mean":"Mean Temperature","wx_temp_max":"Max Temperature","wx_temp_min":"Min Temperature",
    "wx_precipitation_sum":"Total Precipitation","wx_rain_sum":"Rainfall",
    "wx_snowfall_sum":"Snowfall","wx_wind_speed_max":"Max Wind Speed",
    "wx_wind_gusts_max":"Wind Gusts","wx_humidity_mean":"Relative Humidity",
    "wx_soil_moisture_mean":"Soil Moisture","pub_month":"Month","pub_year":"Year",
    "pub_quarter":"Quarter",
    "suitability_County to Town":"Suitability: County→Town",
    "suitability_Street to Parcels of land":"Suitability: Street→Parcel",
    "suitability_Town to Street":"Suitability: Town→Street",
    "pub_season_Autumn":"Season: Autumn","pub_season_Spring":"Season: Spring",
    "pub_season_Summer":"Season: Summer","pub_season_Winter":"Season: Winter",
    "wx_temp_range":"Temperature Range","wx_rain_intensity":"Rain Intensity",
    "wx_precip_log":"Precipitation (log)","wx_snow_log":"Snowfall (log)",
    "wx_wind_chill_proxy":"Wind Chill Index",
}

PLAIN_ENGLISH = {
    "wx_precipitation_sum": ("total precipitation","mm","increases surface runoff"),
    "wx_rain_sum":          ("rainfall","mm","raises river levels"),
    "wx_snowfall_sum":      ("snowfall","cm","adds snowmelt risk"),
    "wx_soil_moisture_mean":("soil moisture","m³/m³","saturated soil cannot absorb more rain"),
    "wx_wind_speed_max":    ("max wind speed","km/h","intensifies storm conditions"),
    "wx_wind_gusts_max":    ("wind gusts","km/h","drives storm surge"),
    "wx_humidity_mean":     ("relative humidity","%","indicates high atmospheric moisture"),
    "wx_temp_max":          ("max temperature","°C","affects evaporation rate"),
    "wx_temp_min":          ("min temperature","°C","cold temps increase snowmelt risk"),
    "wx_precip_log":        ("log precipitation","","captures heavy rainfall intensity"),
    "wx_rain_intensity":    ("rain intensity ratio","","sustained rain overwhelms drainage"),
    "wx_temp_range":        ("temperature range","°C","large swing signals unstable weather"),
    "wx_wind_chill_proxy":  ("wind chill index","","cold wind causes ground freeze/thaw"),
    "latitude":             ("latitude","°","northern areas have different flood patterns"),
    "longitude":            ("longitude","°","western areas receive more Atlantic rainfall"),
}

def plain_english(feat, sv, fv):
    ctx = PLAIN_ENGLISH.get(feat)
    if not ctx: return None
    label, unit, reason = ctx
    direction = "increases" if sv > 0 else "reduces"
    val_str = f"{fv*100:.0f}%" if "soil_moisture" in feat else (f"{fv:.2f} {unit}" if unit else f"{fv:.3f}")
    return f"{label.capitalize()} of {val_str} {direction} flood risk ({reason})"

def build_df(days):
    rows = []
    for d in days:
        now    = datetime.utcnow()
        month  = d.pub_month or now.month
        sm     = {12:"Winter",1:"Winter",2:"Winter",3:"Spring",4:"Spring",5:"Spring",
                  6:"Summer",7:"Summer",8:"Summer",9:"Autumn",10:"Autumn",11:"Autumn"}
        season = sm[month]
        tmax, tmin = d.wx_temp_max, d.wx_temp_min
        precip, rain = d.wx_precipitation_sum, d.wx_rain_sum
        rows.append({
            "easting":  d.easting or 415000, "northing": d.northing or 433000,
            "latitude": d.latitude or 53.80, "longitude": d.longitude or -1.55,
            "wx_temp_mean": (tmax+tmin)/2, "wx_temp_max": tmax, "wx_temp_min": tmin,
            "wx_precipitation_sum": precip, "wx_rain_sum": rain,
            "wx_snowfall_sum": d.wx_snowfall_sum,
            "wx_wind_speed_max": d.wx_wind_speed_max,
            "wx_wind_gusts_max": d.wx_wind_gusts_max,
            "wx_humidity_mean": d.wx_humidity_mean,
            "wx_soil_moisture_mean": d.wx_soil_moisture_mean,
            "pub_month": month, "pub_year": d.pub_year or now.year,
            "pub_quarter": (month-1)//3+1,
            "suitability_County to Town": 1,
            "suitability_Street to Parcels of land": 0,
            "suitability_Town to Street": 0,
            "pub_season_Autumn": 1 if season=="Autumn" else 0,
            "pub_season_Spring": 1 if season=="Spring" else 0,
            "pub_season_Summer": 1 if season=="Summer" else 0,
            "pub_season_Winter": 1 if season=="Winter" else 0,
            "wx_temp_range":    tmax - tmin,
            "wx_rain_intensity": (rain/precip) if precip > 0 else 0.0,
            "wx_precip_log":    np.log1p(precip),
            "wx_snow_log":      np.log1p(d.wx_snowfall_sum),
            "wx_wind_chill_proxy": d.wx_wind_speed_max * max(0, 10-tmin),
        })
    df = pd.DataFrame(rows).reindex(columns=FEATURES, fill_value=0)
    return df

def scale_df(df):
    return scaler.transform(df) if scaler else df.values

def risk_label(p):
    return "High Risk" if p>=0.75 else "Moderate Risk" if p>=0.50 else "Low Risk" if p>=0.25 else "Very Low Risk"

def risk_colour(p):
    return "#ef4444" if p>=0.75 else "#f59e0b" if p>=0.50 else "#3b82f6" if p>=0.25 else "#22c55e"

class ForecastDay(BaseModel):
    wx_temp_max:           float
    wx_temp_min:           float
    wx_precipitation_sum:  float
    wx_rain_sum:           float
    wx_snowfall_sum:       float = 0.0
    wx_wind_speed_max:     float
    wx_wind_gusts_max:     float
    wx_humidity_mean:      float = 80.0
    wx_soil_moisture_mean: float = 0.35
    latitude:    Optional[float] = None
    longitude:   Optional[float] = None
    easting:     Optional[float] = None
    northing:    Optional[float] = None
    pub_month:   Optional[int]   = None
    pub_year:    Optional[int]   = None

class PredictionRequest(BaseModel):
    days: List[ForecastDay]

@app.get("/")
def root():
    return {"status":"running","model":meta.get("model_name","unknown"),
            "model_loaded":model is not None,"scaler_loaded":scaler is not None,
            "n_features":len(FEATURES),"classes":list(le.classes_) if le else [],
            "test_accuracy":meta.get("test_accuracy"),"test_f1":meta.get("test_f1_weighted"),
            "shap_available":shap_explainer is not None,"lime_available":lime_explainer is not None}

@app.post("/predict")
def predict(req: PredictionRequest):
    if model is None: raise HTTPException(503, "Model not loaded")
    try:
        df = build_df(req.days); X = scale_df(df)
        probs = model.predict_proba(X); preds = model.predict(X)
        cl = list(le.classes_) if le else []
        results = []
        for i, (pred, pr) in enumerate(zip(preds, probs)):
            pm = float(pr[cl.index("Medium")]) if "Medium" in cl else 0
            ph = float(pr[cl.index("High")])   if "High"   in cl else 0
            fp = round(pm+ph, 4)
            results.append({
                "day": i+1,
                "prediction":  le.classes_[pred] if le else str(pred),
                "flood_prob":  fp, "probability": fp,
                "all_probs":   {c: round(float(p),4) for c,p in zip(cl, pr)},
                "risk_level":  risk_label(fp), "risk_colour": risk_colour(fp),
                "is_flood_alert": fp >= 0.50,
            })
        return {"predictions": results}
    except Exception as e: raise HTTPException(500, str(e))

@app.post("/explain")
def explain(req: PredictionRequest):
    if model is None: raise HTTPException(503, "Model not loaded")
    if shap_explainer is None: raise HTTPException(503, "SHAP not available — pip install shap")
    try:
        df = build_df(req.days); X = scale_df(df)
        Xdf = pd.DataFrame(X, columns=FEATURES)
        probs = model.predict_proba(X); preds = model.predict(X)
        sv = shap_explainer.shap_values(Xdf)
        ev = shap_explainer.expected_value
        is_list = isinstance(sv, list)
        explanations = []
        for i in range(len(req.days)):
            pred_idx = int(preds[i])
            row_sv  = sv[pred_idx][i] if is_list else sv[i]
            base    = float(ev[pred_idx] if hasattr(ev,'__len__') else ev)
            row_val = Xdf.iloc[i]
            feats = sorted([{
                "feature":feat,"display_name":DISPLAY_NAMES.get(feat,feat),
                "value":round(float(row_val[feat]),4),
                "shap_value":round(float(row_sv[j]),4),
                "abs_shap":round(abs(float(row_sv[j])),4),
                "direction":"positive" if row_sv[j]>0 else "negative",
                "explanation":plain_english(feat,float(row_sv[j]),float(row_val[feat])),
            } for j,feat in enumerate(FEATURES)], key=lambda x: x["abs_shap"], reverse=True)
            cl = list(le.classes_) if le else []
            pm = float(probs[i][cl.index("Medium")]) if "Medium" in cl else 0
            ph = float(probs[i][cl.index("High")])   if "High"   in cl else 0
            explanations.append({
                "day":i+1,"prediction":le.classes_[preds[i]] if le else str(preds[i]),
                "flood_prob":round(pm+ph,4),"base_value":base,
                "all_probs":{c:round(float(p),4) for c,p in zip(cl,probs[i])},
                "feature_shap":feats,"top_features":feats[:10],
                "bullets":[f["explanation"] for f in feats if f["explanation"]][:5],
            })
        return {"method":"SHAP TreeExplainer","explanations":explanations}
    except Exception as e: raise HTTPException(500, str(e))

@app.post("/explain/lime")
def explain_lime(req: PredictionRequest):
    if model is None: raise HTTPException(503, "Model not loaded")
    if not LIME_AVAILABLE: raise HTTPException(503, "pip install lime")
    if lime_explainer is None: raise HTTPException(503, "background_data.npy missing")
    try:
        df = build_df(req.days); X = scale_df(df)
        preds = model.predict(X); results = []
        for i in range(len(req.days)):
            pid = int(preds[i])
            exp = lime_explainer.explain_instance(
                X[i], model.predict_proba, num_features=12, num_samples=1500, labels=(pid,))
            pr = model.predict_proba(X[i:i+1])[0]
            cl = list(le.classes_) if le else []
            pm = float(pr[cl.index("Medium")]) if "Medium" in cl else 0
            ph = float(pr[cl.index("High")])   if "High"   in cl else 0
            results.append({
                "day":i+1,"prediction":le.classes_[preds[i]] if le else str(preds[i]),
                "flood_prob":round(pm+ph,4),
                "lime_weights":[{"rule":r,"weight":round(float(w),4),
                                 "direction":"positive" if w>0 else "negative"}
                                for r,w in exp.as_list(label=pid)],
                "intercept":round(float(exp.intercept[pid]),4),
            })
        return {"method":"LIME LimeTabularExplainer","explanations":results}
    except Exception as e: raise HTTPException(500, str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=10000, reload=True)
