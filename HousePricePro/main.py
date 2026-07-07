"""
Quick CLI demo: predict a house price for a chosen market without launching the
Streamlit app. Useful for sanity-checking a trained model.

Usage:
    python main.py india
    python main.py usa
    python main.py uk
    python main.py canada
    python main.py australia
"""
import json
import sys

import joblib
import pandas as pd

SAMPLE_INPUTS = {
    "india": {
        "location": "Whitefield", "area_type": "Super built-up  Area",
        "total_sqft": 1200, "bhk": 3, "bath": 2, "balcony": 1,
    },
    "usa": {
        "region": "Bay Area (San Francisco / Oakland)", "ocean_proximity": "Near Bay",
        "housing_median_age": 25, "median_income": 6.5, "rooms_per_household": 5.5,
        "bedrooms_per_room": 0.22, "population_per_household": 2.9,
    },
    "uk": {
        "city": "London", "property_type": "Terraced", "area_sqft": 1000,
        "bedrooms": 3, "bathrooms": 2, "age_years": 15, "garage_spaces": 1,
    },
    "canada": {
        "city": "Toronto", "property_type": "Condo", "area_sqft": 900,
        "bedrooms": 2, "bathrooms": 2, "age_years": 10, "garage_spaces": 1,
    },
    "australia": {
        "city": "Sydney", "property_type": "Apartment", "area_sqft": 850,
        "bedrooms": 2, "bathrooms": 1, "age_years": 20, "garage_spaces": 1,
    },
}


def main():
    country = sys.argv[1] if len(sys.argv) > 1 else "india"
    if country not in SAMPLE_INPUTS:
        print(f"Unknown market '{country}'. Choose from: {list(SAMPLE_INPUTS)}")
        sys.exit(1)

    model = joblib.load(f"models/{country}_model.joblib")
    meta = json.load(open(f"models/{country}_meta.json"))
    inputs = SAMPLE_INPUTS[country]

    features = meta["categorical"] + meta["numeric"]
    row = pd.DataFrame([{k: inputs[k] for k in features}])
    prediction = model.predict(row)[0]

    print(f"Market: {country}")
    print(f"Sample input: {inputs}")
    print(f"Predicted price: {prediction:,.2f} {meta['currency']}")


if __name__ == "__main__":
    main()
