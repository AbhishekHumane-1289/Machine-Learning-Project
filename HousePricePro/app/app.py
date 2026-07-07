import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import (
    COUNTRY_CONFIG, load_model, load_meta, load_metrics, load_dataset, format_price,
)

st.set_page_config(
    page_title="HousePricePro | Global Real Estate Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- styling ---
CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css")
with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------------------- sidebar -----
with st.sidebar:
    st.markdown("### 🏠 HousePricePro")
    st.caption("Global house price prediction, market by market.")

    country_key = st.selectbox(
        "Choose a market",
        options=list(COUNTRY_CONFIG.keys()),
        format_func=lambda k: f"{COUNTRY_CONFIG[k]['flag']}  {COUNTRY_CONFIG[k]['label']}",
    )
    cfg = COUNTRY_CONFIG[country_key]

    st.divider()
    st.markdown("#### About this market's data")
    is_real = country_key in ("india", "usa")
    badge_class = "real" if is_real else "synthetic"
    badge_text = "Real dataset" if is_real else "Synthetic (demo)"
    st.markdown(
        f'<span class="hpp-badge {badge_class}">{badge_text}</span>',
        unsafe_allow_html=True,
    )
    st.caption(cfg["data_note"])

    st.divider()
    st.markdown("#### Model performance")
    metrics = load_metrics(country_key)
    st.metric("R² score", f"{metrics['r2']:.3f}")
    st.metric("Mean Absolute Error", format_price(metrics["mae"], country_key))
    st.caption(f"Trained on {metrics['n_train']:,} homes · tested on {metrics['n_test']:,}")

# --------------------------------------------------------------- header ----
st.markdown(
    f"""
    <div class="hpp-hero">
        <h1>{cfg['flag']} {cfg['label']} House Price Predictor</h1>
        <p>Machine-learning powered price estimates for the {cfg['label']} residential market.
        Currency: {cfg['currency_name']}.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_predict, tab_insights, tab_model, tab_about = st.tabs(
    ["🔮 Predict a Price", "📊 Market Insights", "🧠 Model Performance", "ℹ️ About"]
)

meta = load_meta(country_key)
model = load_model(country_key)
df = load_dataset(country_key)

# =============================================================== PREDICT ===
with tab_predict:
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown('<div class="hpp-card">', unsafe_allow_html=True)
        st.subheader("Property details")

        inputs = {}

        if country_key == "india":
            c1, c2 = st.columns(2)
            with c1:
                inputs["location"] = st.selectbox("Locality (Bengaluru)", meta["categorical_values"]["location"])
                inputs["bhk"] = st.slider("Bedrooms (BHK)", 1, 8, 3)
                inputs["bath"] = st.slider("Bathrooms", 1, 8, 2)
            with c2:
                inputs["area_type"] = st.selectbox("Area type", meta["categorical_values"]["area_type"])
                inputs["total_sqft"] = st.number_input("Total area (sq. ft.)", 250, 10000, 1200, step=50)
                inputs["balcony"] = st.slider("Balconies", 0, 3, 1)

        elif country_key == "usa":
            c1, c2 = st.columns(2)
            with c1:
                inputs["region"] = st.selectbox("Region", meta["categorical_values"]["region"])
                inputs["ocean_proximity"] = st.selectbox("Ocean proximity", meta["categorical_values"]["ocean_proximity"])
                inputs["housing_median_age"] = st.slider("Median home age in area (years)", 1, 55, 25)
            with c2:
                annual_income = st.number_input(
                    "Median household annual income ($)", 5_000, 300_000, 65_000, step=1_000,
                )
                inputs["median_income"] = annual_income / 10_000
                inputs["rooms_per_household"] = st.slider("Average rooms per household", 1.0, 15.0, 5.5, step=0.1)
                inputs["bedrooms_per_room"] = st.slider("Bedrooms as a fraction of rooms", 0.1, 0.8, 0.22, step=0.01)
                inputs["population_per_household"] = st.slider("Average people per household", 1.0, 8.0, 2.9, step=0.1)

        else:  # uk, canada, australia share the same schema
            c1, c2 = st.columns(2)
            with c1:
                inputs["city"] = st.selectbox("City", meta["categorical_values"]["city"])
                inputs["property_type"] = st.selectbox("Property type", meta["categorical_values"]["property_type"])
                inputs["bedrooms"] = st.slider("Bedrooms", 1, 6, 3)
            with c2:
                inputs["area_sqft"] = st.number_input("Area (sq. ft.)", 300, 6000, 1000, step=50)
                inputs["bathrooms"] = st.slider("Bathrooms", 1, 5, 2)
                inputs["age_years"] = st.slider("Property age (years)", 0, 100, 15)
                inputs["garage_spaces"] = st.slider("Garage / parking spaces", 0, 3, 1)

        st.markdown("</div>", unsafe_allow_html=True)
        predict_clicked = st.button("Predict Price", use_container_width=True)

    with right:
        if predict_clicked:
            features = meta["categorical"] + meta["numeric"]
            row = pd.DataFrame([{k: inputs[k] for k in features}])
            prediction = float(model.predict(row)[0])
            prediction = max(prediction, 0)

            st.markdown(
                f"""
                <div class="hpp-result-card">
                    <div class="label">Estimated price</div>
                    <div class="price">{format_price(prediction, country_key)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            mae = metrics["mae"]
            low_est, high_est = max(prediction - mae, 0), prediction + mae
            st.caption(
                f"Typical margin of error for this model: ± {format_price(mae, country_key)} "
                f"→ realistic range {format_price(low_est, country_key)} – {format_price(high_est, country_key)}"
            )

            # Compare to market average for the same city/location
            group_col = "location" if country_key == "india" else ("region" if country_key == "usa" else "city")
            target_col = meta["target"]
            group_avg = df.groupby(group_col)[target_col].mean()
            selected_group = inputs.get(group_col)
            if selected_group in group_avg.index:
                area_avg = group_avg.loc[selected_group]
                delta_pct = (prediction - area_avg) / area_avg * 100 if area_avg else 0
                st.markdown("#### How this compares")
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown(
                        f'<div class="hpp-metric"><div class="value">{format_price(area_avg, country_key)}</div>'
                        f'<div class="label">Avg. price in {selected_group}</div></div>',
                        unsafe_allow_html=True,
                    )
                with m2:
                    arrow = "▲" if delta_pct >= 0 else "▼"
                    st.markdown(
                        f'<div class="hpp-metric"><div class="value">{arrow} {abs(delta_pct):.1f}%</div>'
                        f'<div class="label">vs. area average</div></div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Fill in the property details and click **Predict Price** to see an estimate.")

# ============================================================== INSIGHTS ===
with tab_insights:
    st.subheader(f"Market insights — {cfg['label']}")

    group_col = "location" if country_key == "india" else ("region" if country_key == "usa" else "city")
    target_col = meta["target"]

    top_groups = df[group_col].value_counts().head(15).index
    plot_df = df[df[group_col].isin(top_groups)]

    col1, col2 = st.columns(2)
    with col1:
        avg_by_group = plot_df.groupby(group_col)[target_col].mean().sort_values(ascending=False).reset_index()
        fig1 = px.bar(
            avg_by_group, x=target_col, y=group_col, orientation="h",
            title=f"Average price by {'locality' if country_key=='india' else ('region' if country_key=='usa' else 'city')}",
            color=target_col, color_continuous_scale="Tealgrn",
        )
        fig1.update_layout(showlegend=False, yaxis_title="", xaxis_title=f"Avg. price ({cfg['currency_name']})")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.histogram(
            df, x=target_col, nbins=40, title="Price distribution across the dataset",
            color_discrete_sequence=["#2c5364"],
        )
        fig2.update_layout(xaxis_title=f"Price ({cfg['currency_name']})", yaxis_title="Number of homes")
        st.plotly_chart(fig2, use_container_width=True)

    if country_key in ("india",):
        fig3 = px.scatter(
            df.sample(min(3000, len(df)), random_state=1), x="total_sqft", y="price_lakhs",
            color="bhk", title="Price vs. Area, coloured by BHK",
            labels={"total_sqft": "Total sq.ft.", "price_lakhs": "Price (Lakhs)"},
        )
        st.plotly_chart(fig3, use_container_width=True)
    elif country_key in ("uk", "canada", "australia"):
        fig3 = px.scatter(
            df.sample(min(3000, len(df)), random_state=1), x="area_sqft", y="price",
            color="property_type", title="Price vs. Area, by property type",
            labels={"area_sqft": "Area (sq.ft.)", "price": f"Price ({cfg['currency_name']})"},
        )
        st.plotly_chart(fig3, use_container_width=True)
    elif country_key == "usa":
        fig3 = px.scatter(
            df.sample(min(3000, len(df)), random_state=1), x="median_income", y="median_house_value",
            color="ocean_proximity", title="Price vs. Median Income, by ocean proximity",
            labels={"median_income": "Median income (x$10,000)", "median_house_value": "Median house value ($)"},
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.caption(f"Dataset size: {len(df):,} records. {cfg['data_note']}")

# ============================================================ MODEL PERF ===
with tab_model:
    st.subheader(f"Model performance — {cfg['label']}")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="hpp-metric"><div class="value">{metrics["r2"]:.3f}</div>'
            f'<div class="label">R² Score</div></div>', unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="hpp-metric"><div class="value">{format_price(metrics["mae"], country_key)}</div>'
            f'<div class="label">MAE</div></div>', unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="hpp-metric"><div class="value">{format_price(metrics["rmse"], country_key)}</div>'
            f'<div class="label">RMSE</div></div>', unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="hpp-metric"><div class="value">{metrics["n_train"] + metrics["n_test"]:,}</div>'
            f'<div class="label">Total records</div></div>', unsafe_allow_html=True,
        )

    st.markdown("&nbsp;")
    st.markdown(
        """
        **What these mean:**
        - **R² Score** — the proportion of price variation the model explains (closer to 1.0 is better).
        - **MAE** (Mean Absolute Error) — the average size of a prediction error, in local currency.
        - **RMSE** (Root Mean Squared Error) — similar to MAE but penalises larger errors more heavily.
        """
    )

    st.markdown("#### Algorithm used")
    algo = "Random Forest Regressor" if country_key in ("usa", "india") else "Gradient Boosting Regressor"
    st.write(
        f"This market uses a **{algo}**, trained inside a scikit-learn pipeline "
        f"that one-hot encodes categorical fields (city/location/type) and standardises numeric fields "
        f"before fitting the ensemble model."
    )

    st.markdown("#### Feature importance")
    try:
        pre = model.named_steps["preprocessor"]
        reg = model.named_steps["model"]
        feature_names = pre.get_feature_names_out()
        importances = reg.feature_importances_
        imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False).head(15)
        fig = px.bar(
            imp_df.sort_values("importance"), x="importance", y="feature", orientation="h",
            color="importance", color_continuous_scale="Blues",
        )
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="Relative importance")
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        st.caption("Feature importance is not available for this model type.")

# =================================================================== ABOUT ==
with tab_about:
    st.subheader("About HousePricePro")
    st.markdown(
        """
        **HousePricePro** is a multi-market house price prediction tool. Pick a country in the
        sidebar and the app swaps in a model, dataset, and input form tailored to that market.

        #### Supported markets
        | Market | Data source | Currency |
        |---|---|---|
        | 🇮🇳 India | Real Bengaluru housing listings (public dataset) | INR (Lakhs) |
        | 🇺🇸 USA | Real California census housing data (public dataset) | USD |
        | 🇬🇧 UK | Synthetic, calibrated to public city price/sqft benchmarks | GBP |
        | 🇨🇦 Canada | Synthetic, calibrated to public city price/sqft benchmarks | CAD |
        | 🇦🇺 Australia | Synthetic, calibrated to public city price/sqft benchmarks | AUD |

        > **Why synthetic data for some markets?** No freely redistributable, property-level
        > dataset for the UK/Canada/Australia was available in this project's environment. Rather
        > than skip those markets, we generated data statistically calibrated to well-known public
        > price-per-square-foot benchmarks for each city, so the demo behaves realistically. These
        > three markets are for demonstration purposes — swap in a real licensed dataset (e.g. HM
        > Land Registry for the UK) for production use.

        #### Tech stack
        - **scikit-learn** — Random Forest / Gradient Boosting regression pipelines
        - **pandas / numpy** — data cleaning and feature engineering
        - **Streamlit** — interactive web app
        - **Plotly** — interactive charts

        #### Disclaimer
        Predictions are estimates for educational/demo purposes only and should not be used as the
        sole basis for a real financial or real-estate decision.
        """
    )

st.markdown('<div class="hpp-footer">HousePricePro · Built with Streamlit & scikit-learn</div>', unsafe_allow_html=True)
