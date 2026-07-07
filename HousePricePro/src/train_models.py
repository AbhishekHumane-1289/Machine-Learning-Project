"""
Trains one regression pipeline per supported country/market and saves:
  - models/{country}_model.joblib   (full sklearn Pipeline: preprocessing + regressor)
  - models/{country}_metrics.json   (MAE, RMSE, R2 on a held-out test split)
  - models/{country}_meta.json      (feature schema used by the Streamlit app)

Run from the project root:  python src/train_models.py
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COUNTRIES = {
    "usa": {
        "data": "data/usa_clean.csv",
        "target": "median_house_value",
        "categorical": ["region", "ocean_proximity"],
        "numeric": [
            "housing_median_age", "median_income", "rooms_per_household",
            "bedrooms_per_room", "population_per_household",
        ],
        "currency": "USD",
        "model": RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1),
    },
    "india": {
        "data": "data/india_clean.csv",
        "target": "price_lakhs",
        "categorical": ["location", "area_type"],
        "numeric": ["total_sqft", "bhk", "bath", "balcony"],
        "currency": "INR_LAKHS",
        "model": RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
    },
    "uk": {
        "data": "data/uk_clean.csv",
        "target": "price",
        "categorical": ["city", "property_type"],
        "numeric": ["area_sqft", "bedrooms", "bathrooms", "age_years", "garage_spaces"],
        "currency": "GBP",
        "model": GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.06, random_state=42),
    },
    "canada": {
        "data": "data/canada_clean.csv",
        "target": "price",
        "categorical": ["city", "property_type"],
        "numeric": ["area_sqft", "bedrooms", "bathrooms", "age_years", "garage_spaces"],
        "currency": "CAD",
        "model": GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.06, random_state=42),
    },
    "australia": {
        "data": "data/australia_clean.csv",
        "target": "price",
        "categorical": ["city", "property_type"],
        "numeric": ["area_sqft", "bedrooms", "bathrooms", "age_years", "garage_spaces"],
        "currency": "AUD",
        "model": GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.06, random_state=42),
    },
}


def build_pipeline(categorical, numeric, model):
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train_country(key, cfg):
    df = pd.read_csv(cfg["data"])
    features = cfg["categorical"] + cfg["numeric"]
    X = df[features]
    y = df[cfg["target"]]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline(cfg["categorical"], cfg["numeric"], cfg["model"])

    start = time.time()
    pipeline.fit(X_train, y_train)
    train_time = time.time() - start

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    joblib.dump(pipeline, f"models/{key}_model.joblib")

    metrics = {
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "r2": round(float(r2), 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_time_seconds": round(train_time, 2),
        "currency": cfg["currency"],
    }
    with open(f"models/{key}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    meta = {
        "categorical": cfg["categorical"],
        "numeric": cfg["numeric"],
        "target": cfg["target"],
        "currency": cfg["currency"],
        "categorical_values": {c: sorted(df[c].dropna().unique().tolist()) for c in cfg["categorical"]},
        "numeric_ranges": {
            n: [float(df[n].min()), float(df[n].max()), float(df[n].median())]
            for n in cfg["numeric"]
        },
    }
    with open(f"models/{key}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[{key}] MAE={mae:,.2f}  RMSE={rmse:,.2f}  R2={r2:.4f}  "
          f"(train={len(X_train)}, test={len(X_test)}, {train_time:.1f}s)")


if __name__ == "__main__":
    for key, cfg in COUNTRIES.items():
        train_country(key, cfg)
