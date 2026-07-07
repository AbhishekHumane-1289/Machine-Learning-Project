"""
Generates realistic, statistically-calibrated housing datasets for markets where no
permissively-licensed, property-level open dataset was available in this environment
(UK, Canada, Australia).

Each city is calibrated to an approximate real-world average price-per-square-foot
benchmark (public sources: Rightmove/Nationwide HPI for UK, CREA/local board stats for
Canada, CoreLogic/Domain for Australia, roughly reflecting 2024-2025 market levels).
Property-level records are then simulated around those benchmarks with realistic noise,
so the data is NOT scraped real listings, but is representative enough for a portfolio
/ educational pricing model. This is disclosed in the README.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

PROPERTY_TYPES = {
    "uk": ["Flat/Apartment", "Terraced", "Semi-Detached", "Detached"],
    "canada": ["Condo", "Townhouse", "Semi-Detached", "Detached"],
    "australia": ["Apartment", "Townhouse", "Semi-Detached", "Detached House"],
}

TYPE_MULTIPLIER = {
    "Flat/Apartment": 0.85, "Condo": 0.85, "Apartment": 0.85,
    "Terraced": 1.0, "Townhouse": 1.05,
    "Semi-Detached": 1.1,
    "Detached": 1.3, "Detached House": 1.3,
}

# Approx price-per-sqft benchmarks in local currency (GBP / CAD / AUD)
CITY_BENCHMARKS = {
    "uk": {
        "London": 680, "Cambridge": 480, "Bristol": 380, "Edinburgh": 340,
        "Manchester": 300, "Birmingham": 270, "Leeds": 260, "Liverpool": 210,
    },
    "canada": {
        "Vancouver": 950, "Toronto": 820, "Ottawa": 430, "Montreal": 400,
        "Calgary": 330, "Edmonton": 280, "Winnipeg": 230,
    },
    "australia": {
        "Sydney": 780, "Melbourne": 560, "Canberra": 520, "Brisbane": 460,
        "Perth": 400, "Adelaide": 370, "Hobart": 340,
    },
}


def generate_country(country_key, n=6000):
    cities = list(CITY_BENCHMARKS[country_key].keys())
    types = PROPERTY_TYPES[country_key]

    city = RNG.choice(cities, size=n)
    property_type = RNG.choice(types, size=n, p=_type_weights(types))
    bedrooms = RNG.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.08, 0.22, 0.32, 0.24, 0.10, 0.04])
    bathrooms = np.clip(np.round(bedrooms * RNG.uniform(0.5, 0.9, size=n)), 1, 5)
    age_years = RNG.integers(0, 100, size=n)
    garage_spaces = RNG.choice([0, 1, 2, 3], size=n, p=[0.25, 0.40, 0.28, 0.07])

    base_area = 250 + bedrooms * 220
    area_sqft = np.round(base_area * RNG.uniform(0.8, 1.3, size=n))

    price_per_sqft = np.array([CITY_BENCHMARKS[country_key][c] for c in city], dtype=float)
    type_mult = np.array([TYPE_MULTIPLIER[t] for t in property_type])

    age_factor = 1.0 - np.clip(age_years, 0, 80) / 80 * 0.18  # newer homes worth a bit more
    garage_bonus = 1.0 + garage_spaces * 0.02
    noise = RNG.normal(1.0, 0.10, size=n)

    price = area_sqft * price_per_sqft * type_mult * age_factor * garage_bonus * noise
    price = np.round(np.clip(price, 40_000, None), -2)

    df = pd.DataFrame({
        "city": city,
        "property_type": property_type,
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms.astype(int),
        "age_years": age_years,
        "garage_spaces": garage_spaces,
        "price": price,
    })
    return df


def _type_weights(types):
    weights = {
        "Flat/Apartment": 0.30, "Condo": 0.30, "Apartment": 0.30,
        "Terraced": 0.28, "Townhouse": 0.24,
        "Semi-Detached": 0.24,
        "Detached": 0.18, "Detached House": 0.18,
    }
    w = np.array([weights[t] for t in types], dtype=float)
    return w / w.sum()


if __name__ == "__main__":
    for key in ["uk", "canada", "australia"]:
        df = generate_country(key)
        out_path = f"data/{key}_clean.csv"
        df.to_csv(out_path, index=False)
        print(f"Saved {key} dataset: {df.shape} -> {out_path}")
        print(df.groupby("city")["price"].mean().round(0))
        print()
