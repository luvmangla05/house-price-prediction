"""
House Price Prediction — Streamlit App

Loads the Ridge model trained in the notebook and predicts SalePrice from a
small, user-friendly form. Under the hood, the form values overwrite a
"default row" (median/mode of the training set for every one of the 79 raw
Kaggle columns), so the final input to preprocess() has the same shape and
columns as training data — no missing columns, no guesswork.

CRITICAL: preprocessing here uses the exact same src/preprocessing.py module
used in the training notebook, so cleaning/encoding logic is never duplicated
and can't drift out of sync between training and inference.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from src.preprocessing import preprocess

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")


# ---------------------------------------------------------------------------
# Load model + supporting artifacts (cached so they load once, not per interaction)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_artifacts():
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    model = joblib.load(os.path.join(model_dir, 'house_price_model.joblib'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.joblib'))
    train_columns = joblib.load(os.path.join(model_dir, 'train_columns.joblib'))
    default_row = joblib.load(os.path.join(model_dir, 'default_row.joblib'))
    return model, scaler, train_columns, default_row


model, scaler, train_columns, default_row = load_artifacts()

NEIGHBORHOODS = ['Blmngtn', 'Blueste', 'BrDale', 'BrkSide', 'ClearCr', 'CollgCr',
                  'Crawfor', 'Edwards', 'Gilbert', 'IDOTRR', 'MeadowV', 'Mitchel',
                  'NAmes', 'NPkVill', 'NWAmes', 'NoRidge', 'NridgHt', 'OldTown',
                  'SWISU', 'Sawyer', 'SawyerW', 'Somerst', 'StoneBr', 'Timber', 'Veenker']
HOUSE_STYLES = ['1Story', '1.5Fin', '1.5Unf', '2Story', '2.5Fin', '2.5Unf', 'SFoyer', 'SLvl']
FOUNDATIONS = ['PConc', 'CBlock', 'BrkTil', 'Slab', 'Stone', 'Wood']
QUALITY_LABELS = ['Po', 'Fa', 'TA', 'Gd', 'Ex']  # Poor -> Excellent


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🏠 House Price Predictor")
st.caption("Ames Housing dataset · Ridge Regression · Aptcoder AI/ML Internship — Track A")

st.write(
    "Fill in the key details of a house below. Any field not shown is filled "
    "with a sensible default (the median/most common value from the training "
    "data), so the model always receives a complete, correctly-shaped input."
)

with st.form("house_form"):
    st.subheader("Location & Lot")
    col1, col2 = st.columns(2)
    with col1:
        neighborhood = st.selectbox("Neighborhood", NEIGHBORHOODS, index=NEIGHBORHOODS.index('NAmes'))
        lot_area = st.number_input("Lot Area (sq ft)", min_value=500, max_value=50000, value=9600, step=100)
    with col2:
        lot_frontage = st.number_input("Lot Frontage (linear ft)", min_value=0, max_value=300, value=70, step=1)
        house_style = st.selectbox("House Style", HOUSE_STYLES, index=HOUSE_STYLES.index('1Story'))

    st.subheader("Size & Layout")
    col1, col2 = st.columns(2)
    with col1:
        first_flr_sf = st.number_input("1st Floor SF", min_value=200, max_value=6000, value=1200, step=50)
        second_flr_sf = st.number_input("2nd Floor SF (0 if none)", min_value=0, max_value=4000, value=0, step=50)
        total_bsmt_sf = st.number_input("Total Basement SF (0 if none)", min_value=0, max_value=4000, value=800, step=50)
    with col2:
        full_bath = st.number_input("Full Bathrooms (above grade)", min_value=0, max_value=5, value=2, step=1)
        half_bath = st.number_input("Half Bathrooms (above grade)", min_value=0, max_value=3, value=1, step=1)
        bedrooms = st.number_input("Bedrooms (above grade)", min_value=0, max_value=10, value=3, step=1)

    st.subheader("Quality & Age")
    col1, col2 = st.columns(2)
    with col1:
        overall_qual = st.slider("Overall Material & Finish Quality (1=Poor, 10=Excellent)", 1, 10, 6)
        overall_cond = st.slider("Overall Condition (1=Poor, 10=Excellent)", 1, 10, 5)
        kitchen_qual = st.selectbox("Kitchen Quality", QUALITY_LABELS, index=QUALITY_LABELS.index('TA'))
    with col2:
        year_built = st.number_input("Year Built", min_value=1870, max_value=2026, value=1975, step=1)
        year_sold = st.number_input("Year Sold", min_value=2006, max_value=2026, value=2010, step=1)
        foundation = st.selectbox("Foundation Type", FOUNDATIONS, index=FOUNDATIONS.index('PConc'))

    st.subheader("Garage")
    col1, col2 = st.columns(2)
    with col1:
        garage_cars = st.number_input("Garage Capacity (cars)", min_value=0, max_value=5, value=2, step=1)
    with col2:
        has_garage = st.checkbox("Has a garage?", value=True)

    submitted = st.form_submit_button("Predict Sale Price", use_container_width=True)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

if submitted:
    # Start from the default row (median/mode for all 79 raw columns),
    # then overwrite with what the user actually told us.
    house = default_row.copy()

    house.update({
        'Neighborhood': neighborhood,
        'LotArea': float(lot_area),
        'LotFrontage': float(lot_frontage),
        'HouseStyle': house_style,
        '1stFlrSF': float(first_flr_sf),
        '2ndFlrSF': float(second_flr_sf),
        'TotalBsmtSF': float(total_bsmt_sf),
        'FullBath': int(full_bath),
        'HalfBath': int(half_bath),
        'BedroomAbvGr': int(bedrooms),
        'OverallQual': int(overall_qual),
        'OverallCond': int(overall_cond),
        'KitchenQual': kitchen_qual,
        'YearBuilt': int(year_built),
        'YearRemodAdd': int(year_built),  # assume no remodel info given -> same as built
        'YrSold': int(year_sold),
        'Foundation': foundation,
        'GarageCars': int(garage_cars) if has_garage else 0,
        'GarageType': default_row['GarageType'] if has_garage else 'None',
        'GarageYrBlt': float(year_built) if has_garage else np.nan,
        'GrLivArea': float(first_flr_sf + second_flr_sf),
    })

    # Build a single-row DataFrame in the same raw column order as training data
    input_df = pd.DataFrame([house])

    # Run through the EXACT same pipeline used in training (src/preprocessing.py),
    # then scale with the SAME StandardScaler fitted during training. Ridge's
    # penalty is scale-sensitive — skipping this step would silently produce a
    # working-but-wrong model that barely responds to large-scale features like
    # square footage. See notebook Section 3 for the full explanation.
    X_input = preprocess(input_df, train_columns=train_columns)
    X_input_scaled = scaler.transform(X_input)

    # Model was trained on log1p(SalePrice) -> invert with expm1
    pred_log = model.predict(X_input_scaled)[0]
    pred_price = np.expm1(pred_log)

    st.success(f"### Predicted Sale Price: ${pred_price:,.0f}")
    st.caption(
        "This estimate comes from a Ridge Regression model (R² ≈ 0.90 on held-out "
        "test data) trained on the Ames Housing dataset. Fields not shown in the "
        "form above were filled with training-set medians/modes."
    )

    with st.expander("See the exact input sent to the model"):
        st.dataframe(input_df.T.rename(columns={0: 'value'}))
