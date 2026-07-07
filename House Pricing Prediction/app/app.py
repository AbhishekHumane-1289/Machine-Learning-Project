import os

import numpy as np
import pickle
import streamlit as st

# Load model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "linear_regression.pkl")
model = pickle.load(open(MODEL_PATH, "rb"))

# LabelEncoder mapping from training data
OCEAN_PROXIMITY_MAP = {
    "<1H OCEAN": 0,
    "INLAND": 1,
    "ISLAND": 2,
    "NEAR BAY": 3,
    "NEAR OCEAN": 4,
}

st.title("🏠 House Price Prediction")

st.write("Enter house details below:")

ocean_proximity = st.selectbox(
    "Ocean Proximity",
    ["Near Ocean", "Far Ocean"],
)
median_income_ruppees = st.number_input(
    "Income (₹)",
    min_value=0.0,
    max_value=5000000.0,
    value=500000.0,
    step=10000.0,
    format="%.0f",
)
total_rooms_input = st.number_input(
    "Total Rooms (0-20)",
    min_value=0.0,
    max_value=20.0,
    value=10.0,
    format="%.1f",
)
total_bedrooms_input = st.number_input(
    "Total Bedrooms (0-20)",
    min_value=0.0,
    max_value=20.0,
    value=5.0,
    format="%.1f",
)
population = st.number_input(
    "Population",
    min_value=0.0,
    max_value=50000.0,
    value=1000.0,
    format="%.1f",
)
housing_median_age = st.number_input(
    "Housing Age",
    min_value=0.0,
    max_value=150.0,
    value=30.0,
    format="%.1f",
)

if st.button("Predict Price"):
    encoded_ocean_proximity = 4 if ocean_proximity == "Near Ocean" else 1
    median_income = min(max(median_income_ruppees, 0.0), 5000000.0) / 333333.3333
    total_rooms = total_rooms_input * 130.0
    total_bedrooms = total_bedrooms_input * 26.0
    households = max(total_bedrooms / 1.1, 1.0)
    if ocean_proximity == "Near Ocean":
        longitude, latitude = -119.33, 34.74
    else:
        longitude, latitude = -119.60, 35.76
    features = np.array(
        [[
            longitude,
            latitude,
            min(max(housing_median_age, 0.0), 150.0),
            total_rooms,
            total_bedrooms,
            population,
            households,
            median_income,
            encoded_ocean_proximity,
        ]]
    )

    prediction = model.predict(features)
    prediction = max(prediction[0], 0.0)

    st.success(f"Estimated House Price: ₹ {prediction:,.2f}")