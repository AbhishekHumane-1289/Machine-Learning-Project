import json
import os

import joblib
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data")

COUNTRY_CONFIG = {
    "india": {
        "label": "India",
        "flag": "🇮🇳",
        "currency_symbol": "₹",
        "currency_name": "INR (Lakhs)",
        "data_file": "india_clean.csv",
        "data_note": "Real housing listings from Bengaluru (public Kaggle dataset).",
        "price_scale": 100_000,  # stored target is in Lakhs -> multiply by 1,00,000 for rupees
    },
    "usa": {
        "label": "United States",
        "flag": "🇺🇸",
        "currency_symbol": "$",
        "currency_name": "USD",
        "data_file": "usa_clean.csv",
        "data_note": "Real California census block-group housing data (StatLib / Kaggle).",
        "price_scale": 1,
    },
    "uk": {
        "label": "United Kingdom",
        "flag": "🇬🇧",
        "currency_symbol": "£",
        "currency_name": "GBP",
        "data_file": "uk_clean.csv",
        "data_note": "Synthetic data calibrated to public city-level £/sqft benchmarks (demo data).",
        "price_scale": 1,
    },
    "canada": {
        "label": "Canada",
        "flag": "🇨🇦",
        "currency_symbol": "$",
        "currency_name": "CAD",
        "data_file": "canada_clean.csv",
        "data_note": "Synthetic data calibrated to public city-level CAD/sqft benchmarks (demo data).",
        "price_scale": 1,
    },
    "australia": {
        "label": "Australia",
        "flag": "🇦🇺",
        "currency_symbol": "$",
        "currency_name": "AUD",
        "data_file": "australia_clean.csv",
        "data_note": "Synthetic data calibrated to public city-level AUD/sqft benchmarks (demo data).",
        "price_scale": 1,
    },
}


@st.cache_resource(show_spinner=False)
def load_model(country_key):
    path = os.path.join(MODELS_DIR, f"{country_key}_model.joblib")
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_meta(country_key):
    path = os.path.join(MODELS_DIR, f"{country_key}_meta.json")
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metrics(country_key):
    path = os.path.join(MODELS_DIR, f"{country_key}_metrics.json")
    with open(path) as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_dataset(country_key):
    cfg = COUNTRY_CONFIG[country_key]
    path = os.path.join(DATA_DIR, cfg["data_file"])
    return pd.read_csv(path)


def format_price(value, country_key):
    cfg = COUNTRY_CONFIG[country_key]
    symbol = cfg["currency_symbol"]

    if country_key == "india":
        rupees = value * cfg["price_scale"]
        if rupees >= 1_00_00_000:  # 1 crore
            return f"{symbol}{rupees / 1_00_00_000:,.2f} Cr  ({symbol}{value:,.1f} Lakhs)"
        return f"{symbol}{rupees / 1_00_000:,.2f} Lakhs"

    return f"{symbol}{value:,.0f}"
