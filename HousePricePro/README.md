# 🏠 HousePricePro — Global House Price Predictor

A machine-learning web app that predicts house prices across **five countries**
(India, USA, UK, Canada, Australia), each with its own trained model, dataset,
currency formatting, and tailored input form.

This project is a rebuild of a single-market (US) Streamlit demo into a
multi-market, production-styled application.

---

## ✨ What's new vs. the original project

| | Before | Now |
|---|---|---|
| Markets | USA only (and a mislabeled ₹ UI bolted onto US data) | India, USA, UK, Canada, Australia — real per-market models |
| UI | Bare default Streamlit form | Custom-styled, tabbed app: Predict / Market Insights / Model Performance / About |
| Model | Single Linear Regression | Random Forest / Gradient Boosting pipelines, one per market, with proper preprocessing |
| Data quality | No outlier handling, hacky unit conversions | Cleaned, deduplicated, outlier-trimmed, real currency-per-market handling |
| Insights | None | Interactive Plotly charts: price by city/locality, price distribution, feature importance |
| Transparency | None | Each market's model shows R², MAE, RMSE, and states whether its data is real or synthetic |

---

## 🌍 Supported markets & data sources

| Market | Data source | Records | Currency | Data type |
|---|---|---|---|---|
| 🇮🇳 India | Real Bengaluru housing listings (public Kaggle dataset) | ~12,300 | INR (Lakhs) | **Real** |
| 🇺🇸 USA | Real California census block-group housing data (StatLib / Kaggle) | ~20,300 | USD | **Real** |
| 🇬🇧 UK | Synthetic, calibrated to public city £/sqft benchmarks | 6,000 | GBP | Synthetic (demo) |
| 🇨🇦 Canada | Synthetic, calibrated to public city CAD/sqft benchmarks | 6,000 | CAD | Synthetic (demo) |
| 🇦🇺 Australia | Synthetic, calibrated to public city AUD/sqft benchmarks | 6,000 | AUD | Synthetic (demo) |

**Why synthetic data for UK/Canada/Australia?** No freely redistributable,
property-level dataset for those markets was available in this project's
environment. Instead of skipping those markets, `src/generate_synthetic_data.py`
generates property records statistically calibrated to well-known public
city-level price-per-square-foot benchmarks (Rightmove/Nationwide-style figures
for the UK, CREA-style figures for Canada, CoreLogic/Domain-style figures for
Australia). This keeps the app fully functional and realistic for a demo/
portfolio project. **Swap in a licensed real dataset** (e.g. HM Land Registry
Price Paid Data for the UK) before using this for anything beyond a demo.

**Note on the USA and India datasets:** both are genuine public datasets, but
the USA data is the classic 1990 California census dataset (values reflect
1990s prices, not current 2025 market prices) and the India data is a single
city (Bengaluru) rather than all of India. Both are widely used, well-known
benchmark datasets for teaching regression — good for learning the workflow,
not for real appraisals.

---

## 🗂 Project structure

```
HousePricePro/
├── app/
│   ├── app.py              # Streamlit app (multi-market UI)
│   ├── utils.py             # model/data loading, currency formatting
│   └── assets/style.css     # custom UI styling
├── data/
│   ├── usa_raw.csv / usa_clean.csv
│   ├── india_raw.csv / india_clean.csv
│   ├── uk_clean.csv
│   ├── canada_clean.csv
│   └── australia_clean.csv
├── models/
│   ├── {market}_model.joblib   # trained sklearn Pipeline
│   ├── {market}_metrics.json   # MAE / RMSE / R2
│   └── {market}_meta.json      # feature schema used by the app
├── src/
│   ├── prepare_usa_data.py
│   ├── prepare_india_data.py
│   ├── generate_synthetic_data.py
│   └── train_models.py
├── notebooks/
│   └── analysis.ipynb
├── main.py                  # CLI demo, no UI needed
├── requirements.txt
└── README.md
```

---

## 🚀 Running the project

Activate Virtual Env : venv\Scripts\activate.bat
Deactivate Virtual Env : .venv\Scripts\deactivate.bat

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the app:

```bash
streamlit run app/app.py
```

Or try a quick CLI prediction without the UI:

```bash
python main.py india
python main.py usa
python main.py uk
python main.py canada
python main.py australia
```

### Re-generating data & retraining models

The cleaned datasets and trained models are already included, but you can
rebuild everything from scratch:

```bash
python src/prepare_usa_data.py
python src/prepare_india_data.py
python src/generate_synthetic_data.py
python src/train_models.py
```

---

## 🧠 Machine learning approach

Each market has its own `scikit-learn` **Pipeline**:

1. **ColumnTransformer**
   - `OneHotEncoder` for categorical fields (city/locality, property type, etc.)
   - `StandardScaler` for numeric fields
2. **Regressor**
   - India & USA (real, noisier data): `RandomForestRegressor`
   - UK, Canada, Australia (synthetic, smoother data): `GradientBoostingRegressor`

Models are evaluated with an 80/20 train/test split using **MAE**, **RMSE**,
and **R²**, all visible in the app's "Model Performance" tab together with a
feature-importance chart.

| Market | R² | MAE |
|---|---|---|
| India | ~0.76 | ~₹24.7 Lakhs |
| USA | ~0.76 | ~$38,100 |
| UK | ~0.95 | ~£30,600 |
| Canada | ~0.96 | ~$40,300 |
| Australia | ~0.94 | ~$39,900 |

(Real-world datasets score lower R² than the synthetic ones — that's expected,
since real listings have noise, missing context, and outliers that a formula-
generated dataset doesn't.)

---

## 🎨 UI highlights

- Country selector with per-market currency, dataset, and metrics shown live
- Dedicated input form per market (BHK/locality for India, region/ocean
  proximity for the USA, city/property type for UK/Canada/Australia)
- Predicted price shown with a realistic ± margin-of-error range
- Comparison against the average price for the selected city/locality
- Market Insights tab: average price by city/locality, price distribution,
  price-vs-area scatter plots
- Model Performance tab: R², MAE, RMSE, and feature importances

---

## 🛣 Future improvements

- Swap in real licensed datasets for UK/Canada/Australia
- Add more Indian cities beyond Bengaluru (Mumbai, Delhi NCR, Pune, Hyderabad)
- Hyperparameter tuning (GridSearch/Optuna) per market
- Cloud deployment (Streamlit Community Cloud / Docker)
- User accounts & saved valuation history

---

## Author

Abhishek Humane — rebuilt into a multi-market, production-styled app.
