"""
Cleans the California Housing dataset (real-world, StatLib/Kaggle 'housing.csv') and
maps raw coordinates to human-friendly region names so the app doesn't need latitude/
longitude inputs from the user.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/usa_raw.csv"
OUT_PATH = "data/usa_clean.csv"

# Approximate representative regions used across the original California housing data
REGIONS = {
    "Bay Area (San Francisco / Oakland)": (37.7, -122.2),
    "Los Angeles Metro": (34.0, -118.3),
    "San Diego": (32.8, -117.1),
    "Sacramento Valley": (38.6, -121.4),
    "Central Valley (Fresno / Bakersfield)": (36.7, -119.7),
    "Inland Empire (Riverside / San Bernardino)": (34.0, -117.3),
}


def nearest_region(lat, lon):
    best_region, best_dist = None, float("inf")
    for name, (r_lat, r_lon) in REGIONS.items():
        dist = (lat - r_lat) ** 2 + (lon - r_lon) ** 2
        if dist < best_dist:
            best_dist, best_region = dist, name
    return best_region


def clean():
    df = pd.read_csv(RAW_PATH)
    df = df.dropna(subset=["total_bedrooms"])

    df["region"] = df.apply(lambda r: nearest_region(r["latitude"], r["longitude"]), axis=1)
    df["ocean_proximity"] = df["ocean_proximity"].str.strip().str.title()

    # Derived, human-friendly features
    df["rooms_per_household"] = df["total_rooms"] / df["households"].replace(0, np.nan)
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"].replace(0, np.nan)
    df["population_per_household"] = df["population"] / df["households"].replace(0, np.nan)

    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # Trim extreme outliers in the target for a more stable model
    low, high = df["median_house_value"].quantile([0.005, 0.995])
    df = df[(df["median_house_value"] >= low) & (df["median_house_value"] <= high)]

    keep_cols = [
        "region", "ocean_proximity", "housing_median_age", "total_rooms",
        "total_bedrooms", "population", "households", "median_income",
        "rooms_per_household", "bedrooms_per_room", "population_per_household",
        "median_house_value",
    ]
    df = df[keep_cols].reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned USA dataset: {df.shape} -> {OUT_PATH}")
    print(df["region"].value_counts())


if __name__ == "__main__":
    clean()
