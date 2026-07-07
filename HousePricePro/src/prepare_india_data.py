"""
Cleans the raw Bengaluru (India) housing dataset into a modeling-ready CSV.

Source: real-world Bengaluru housing listings dataset (Kaggle: bengaluru-house-price-data),
mirrored here from a public GitHub project for reproducibility.
"""
import re
import numpy as np
import pandas as pd

RAW_PATH = "data/india_raw.csv"
OUT_PATH = "data/india_clean.csv"


def parse_sqft(value):
    """Handle values like '1133 - 1384', '34.46Sq. Meter', '4125Perch' etc."""
    if pd.isna(value):
        return np.nan
    value = str(value).strip()

    # Range like "1133 - 1384" -> average
    if "-" in value:
        parts = value.split("-")
        try:
            nums = [float(p.strip()) for p in parts]
            return sum(nums) / len(nums)
        except ValueError:
            pass

    # Extract leading number
    match = re.match(r"^([0-9.]+)", value)
    if not match:
        return np.nan
    num = float(match.group(1))

    if "Sq. Meter" in value:
        return num * 10.7639
    if "Sq. Yards" in value:
        return num * 9.0
    if "Perch" in value:
        return num * 272.25
    if "Acres" in value:
        return num * 43560.0
    if "Cents" in value:
        return num * 435.6
    if "Guntha" in value:
        return num * 1089.0
    if "Grounds" in value:
        return num * 2400.35
    return num


def parse_bhk(value):
    if pd.isna(value):
        return np.nan
    match = re.match(r"^(\d+)", str(value).strip())
    return int(match.group(1)) if match else np.nan


def clean():
    df = pd.read_csv(RAW_PATH)

    df["bhk"] = df["size"].apply(parse_bhk)
    df["total_sqft"] = df["total_sqft"].apply(parse_sqft)

    df = df.dropna(subset=["total_sqft", "bhk", "bath", "price", "location"])

    # Remove obvious data-entry errors: sqft-per-bedroom below ~250 sqft is unrealistic
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]
    df = df[df["sqft_per_bhk"] >= 250]

    df["balcony"] = df["balcony"].fillna(0)
    df["area_type"] = df["area_type"].fillna("Super built-up  Area").str.strip()

    df["location"] = df["location"].astype(str).str.strip()
    location_counts = df["location"].value_counts()
    frequent_locations = location_counts[location_counts >= 10].index
    df["location"] = df["location"].apply(lambda x: x if x in frequent_locations else "Other")

    # Price in the source file is in INR Lakhs already
    df = df.rename(columns={"price": "price_lakhs"})

    # Remove extreme price outliers (top/bottom 0.5%) to stabilize the model
    low, high = df["price_lakhs"].quantile([0.005, 0.995])
    df = df[(df["price_lakhs"] >= low) & (df["price_lakhs"] <= high)]

    # Remove absurd price-per-sqft outliers (common data-quality issue in this dataset)
    df["price_per_sqft"] = (df["price_lakhs"] * 100000) / df["total_sqft"]
    p_low, p_high = df["price_per_sqft"].quantile([0.01, 0.99])
    df = df[(df["price_per_sqft"] >= p_low) & (df["price_per_sqft"] <= p_high)]

    keep_cols = ["location", "area_type", "total_sqft", "bhk", "bath", "balcony", "price_lakhs"]
    df = df[keep_cols].reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned India dataset: {df.shape} -> {OUT_PATH}")
    print(df.head())
    print("\nTop locations:", df['location'].value_counts().head(10).to_dict())


if __name__ == "__main__":
    clean()
