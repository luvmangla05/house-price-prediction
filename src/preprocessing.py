"""
Shared preprocessing module for House Price Prediction.

This module is imported by BOTH the training notebook and the Streamlit app,
so that raw data is cleaned, engineered, and encoded IDENTICALLY in training
and inference. If this logic lived in two places, they'd eventually drift
apart and predictions would quietly become wrong (train/serve skew).

Pipeline order:
    1. handle_missing_values()   -> fix NaNs (structural vs genuine gaps)
    2. engineer_features()       -> create new columns from existing ones
    3. encode_features()         -> ordinal encode quality cols, one-hot encode rest
"""

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Column groups (decisions made during Section 1 EDA — see notebook for evidence)
# ---------------------------------------------------------------------------

# Columns where NaN means "this feature doesn't exist" -> fill with "None"
NONE_FILL_CATEGORICAL = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType',
]

# Numeric columns where NaN means "this feature doesn't exist" -> fill with 0
ZERO_FILL_NUMERIC = [
    'MasVnrArea', 'GarageArea', 'GarageCars',
    'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
    'BsmtFullBath', 'BsmtHalfBath',
]

# Ordinal quality/condition scale used by many columns: Po < Fa < TA < Gd < Ex
# "None" (feature doesn't exist) ranks lowest, below Po.
QUALITY_MAP = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
QUALITY_ORDINAL_COLS = [
    'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC',
    'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC',
]

# Other genuinely-ordinal (ranked) categorical columns, each with its own scale
BSMT_EXPOSURE_MAP = {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4}
BSMT_FINTYPE_MAP = {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
GARAGE_FINISH_MAP = {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3}
LOT_SHAPE_MAP = {'IR3': 0, 'IR2': 1, 'IR1': 2, 'Reg': 3}
LAND_SLOPE_MAP = {'Sev': 0, 'Mod': 1, 'Gtl': 2}
PAVED_DRIVE_MAP = {'N': 0, 'P': 1, 'Y': 2}

ORDINAL_MAPS = {
    'BsmtExposure': BSMT_EXPOSURE_MAP,
    'BsmtFinType1': BSMT_FINTYPE_MAP,
    'BsmtFinType2': BSMT_FINTYPE_MAP,
    'GarageFinish': GARAGE_FINISH_MAP,
    'LotShape': LOT_SHAPE_MAP,
    'LandSlope': LAND_SLOPE_MAP,
    'PavedDrive': PAVED_DRIVE_MAP,
}
for _col in QUALITY_ORDINAL_COLS:
    ORDINAL_MAPS[_col] = QUALITY_MAP

# Columns to drop entirely (Id is just a row index, not predictive)
DROP_COLS = ['Id']

# Redundant columns dropped AFTER feature engineering, based on correlation
# analysis (>0.8 with another feature we're keeping). See notebook Section 2
# for the actual correlation numbers behind each choice.
#   - YearBuilt / YearRemodAdd -> superseded by HouseAge / YearsSinceRemodel
#   - PoolArea / PoolQC        -> superseded by HasPool (pools are rare, ~0.5% of houses)
#   - GarageCond               -> near-duplicate of GarageQual
#   - Fireplaces / HasFireplace-> superseded by FireplaceQu (captures presence + quality)
#   - GrLivArea/1stFlrSF/TotalBsmtSF -> superseded by TotalSF (their sum)
#   - GarageArea               -> superseded by GarageCars (simpler, less noisy signal)
#   - Has2ndFloor               -> redundant with 2ndFlrSF (already 0 when absent)
REDUNDANT_COLS = [
    'YearBuilt', 'YearRemodAdd',
    'PoolArea', 'PoolQC',
    'GarageCond',
    'Fireplaces', 'HasFireplace',
    'GrLivArea', '1stFlrSF', 'TotalBsmtSF',
    'GarageArea',
    'Has2ndFloor',
    'HasGarage',  # duplicates info already captured by one-hot GarageType_None
]


# ---------------------------------------------------------------------------
# Step 1: Missing values
# ---------------------------------------------------------------------------

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix NaNs based on the Section 1 EDA findings:
      - Structural NaNs (feature doesn't exist) -> "None" / 0
      - Genuine gaps -> median (per-Neighborhood for LotFrontage) / mode
      - GarageYrBlt -> left as NaN here; handled in engineer_features()
        by deriving HasGarage / GarageAge instead of using raw year.
    """
    df = df.copy()

    # Structural: categorical "doesn't exist" -> None
    for col in NONE_FILL_CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].fillna('None')

    # Structural: numeric "doesn't exist" -> 0
    for col in ZERO_FILL_NUMERIC:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Genuine gap: LotFrontage -> median per Neighborhood
    # (falls back to global median for any neighborhood with no data at all)
    if 'LotFrontage' in df.columns:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda s: s.fillna(s.median())
        )
        df['LotFrontage'] = df['LotFrontage'].fillna(df['LotFrontage'].median())

    # Genuine gap: Electrical -> mode
    if 'Electrical' in df.columns:
        df['Electrical'] = df['Electrical'].fillna(df['Electrical'].mode()[0])

    # Any remaining leftover NaNs (e.g. in test set edge cases like Functional,
    # SaleType, Utilities, KitchenQual, Exterior1st/2nd that can be missing in
    # Kaggle's test.csv even though not in train.csv): fill sensibly by dtype
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'None')
            else:
                df[col] = df[col].fillna(df[col].median())

    return df


# ---------------------------------------------------------------------------
# Step 2: Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from existing columns. Also resolves GarageYrBlt
    (numeric NaN for "no garage") by converting it into HasGarage + GarageAge
    instead of imputing a fake year.
    """
    df = df.copy()

    # Total square footage: basement + 1st floor + 2nd floor
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']

    # House age at time of sale, and years since last remodel
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']
    df['YearsSinceRemodel'] = df['YrSold'] - df['YearRemodAdd']
    # Guard against negative ages from data entry quirks (e.g. sold same year built = 0, fine;
    # but clip just in case of any oddities)
    df['HouseAge'] = df['HouseAge'].clip(lower=0)
    df['YearsSinceRemodel'] = df['YearsSinceRemodel'].clip(lower=0)

    # Garage: presence flag + age (avoids imputing a fake GarageYrBlt for "no garage")
    df['HasGarage'] = (df['GarageType'] != 'None').astype(int)
    garage_age = df['YrSold'] - df['GarageYrBlt']
    garage_age = garage_age.where(df['HasGarage'] == 1, 0)  # no garage -> age 0
    garage_age = garage_age.clip(lower=0)
    df['GarageAge'] = garage_age.fillna(0)
    df = df.drop(columns=['GarageYrBlt'])

    # Total bathrooms (full baths count as 1, half baths count as 0.5)
    df['TotalBath'] = (
        df['FullBath'] + 0.5 * df['HalfBath']
        + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    )

    # Simple presence flags — often more predictive than raw sq ft for rare features
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['Has2ndFloor'] = (df['2ndFlrSF'] > 0).astype(int)
    df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)

    # Total porch area (combine several small porch-type columns)
    df['TotalPorchSF'] = (
        df['OpenPorchSF'] + df['EnclosedPorch']
        + df['3SsnPorch'] + df['ScreenPorch']
    )

    return df


# ---------------------------------------------------------------------------
# Step 3: Encoding
# ---------------------------------------------------------------------------

def encode_features(df: pd.DataFrame, train_columns: list = None):
    """
    Encode categorical columns:
      - Ordinal columns (real rank order, e.g. quality scales) -> integer maps
      - Remaining categorical columns -> one-hot encoding

    train_columns: if provided (list of column names from the TRAINING set after
    encoding), the output is reindexed to match exactly — filling any missing
    one-hot columns with 0 and dropping any unexpected ones. This is essential
    for the Streamlit app: a single user-submitted row will one-hot encode into
    far fewer columns than the full training set, so we must align it to the
    exact same column layout the model was trained on.
    """
    df = df.copy()

    # Ordinal encode
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            # Any unmapped/unexpected category (e.g. unseen at inference) -> 0 (lowest)
            df[col] = df[col].fillna(0)

    # Drop non-predictive and redundant (highly correlated) columns
    for col in DROP_COLS + REDUNDANT_COLS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # One-hot encode remaining object (categorical) columns
    remaining_categorical = df.select_dtypes(include='object').columns.tolist()
    df = pd.get_dummies(df, columns=remaining_categorical, drop_first=True)

    # get_dummies produces bool columns; cast to int for clean numeric dtypes
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    # Align to training column layout (critical for single-row inference)
    if train_columns is not None:
        df = df.reindex(columns=train_columns, fill_value=0)

    return df


# ---------------------------------------------------------------------------
# Convenience: full pipeline
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, train_columns: list = None) -> pd.DataFrame:
    """Run the full pipeline: missing values -> feature engineering -> encoding."""
    df = handle_missing_values(df)
    df = engineer_features(df)
    df = encode_features(df, train_columns=train_columns)
    return df
