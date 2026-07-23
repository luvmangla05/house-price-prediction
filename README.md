# House Price Prediction — Ames Housing Dataset

Deployed Link: https://real-estate-cost.streamlit.app/ 
<br>
Predicts house sale prices using Ridge Regression, trained on the Kaggle
"House Prices - Advanced Regression Techniques" (Ames, Iowa) dataset.
Built for the Aptcoder AI/ML Internship — Track A (Tabular Prediction, Regression).

## Screenshots 
<img width="1080" height="1920" alt="Screenshot (366)" src="https://github.com/user-attachments/assets/24de1d5d-c116-44ce-8ecc-26c41df55fd7" />

## Architecture

```
notebooks/01_eda_and_modeling.ipynb   # EDA, cleaning, feature engineering, training
src/preprocessing.py                  # SHARED cleaning/encoding logic
app/streamlit_app.py                  # Web form -> prediction
models/                               # Saved model, scaler, column layout
```

**Key design decision:** `src/preprocessing.py` is imported by both the notebook
(training) and the app (inference), so raw input is always cleaned and encoded
identically in both places. This avoids train/serve skew — a common real-world bug
where preprocessing logic drifts apart between training and deployment.

### Pipeline
1. **Missing values** — structural NaNs (e.g. "no pool") filled with `None`/`0`;
   genuine gaps (e.g. `LotFrontage`) filled with per-neighborhood median.
2. **Feature engineering** — `TotalSF`, `HouseAge`, `GarageAge`, `TotalBath`, etc.
3. **Encoding** — ordinal encoding for ranked quality columns, one-hot for the rest.
4. **Modeling** — Linear Regression baseline vs Ridge/Lasso (GridSearchCV, 5-fold CV).
   Final model: **Ridge**, trained on **scaled** features (R² ≈ 0.90 on held-out test).
5. **Inference** — user form input is aligned to the training column layout, scaled
   with the same fitted `StandardScaler`, then predicted on.

## Setup

```bash
pip install -r requirements.txt
```

Download `train.csv` from the
[Kaggle competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
and place it in `data/raw/`.

## Run

**Notebook:**
```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```
Run all cells top to bottom — this regenerates `models/house_price_model.joblib`,
`scaler.joblib`, `train_columns.joblib`.

**App:**
```bash
streamlit run app/streamlit_app.py
```

## Results

| Model | R² (test) |
|---|---|
| Linear Regression (baseline) | 0.785 |
| Ridge (tuned, scaled) | **0.892** |
| Lasso (tuned, scaled) | 0.894 |

## Notes

- Target (`SalePrice`) is log-transformed during training (right-skewed
  distribution) and inverse-transformed back to dollars for predictions.
- Ridge/Lasso require scaled features — an earlier unscaled version passed R²
  checks but barely responded to real feature changes; see notebook Section 3.
