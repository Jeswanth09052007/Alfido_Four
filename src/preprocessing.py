import numpy as np
import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"], errors="coerce")
        data["sale_year"] = data["date"].dt.year
        data["sale_month"] = data["date"].dt.month
    for col in ["sqft_living", "sqft_lot", "sqft_above", "sqft_basement"]:
        if col in data.columns:
            data[f"log_{col}"] = np.log1p(data[col].clip(lower=0))
    if {"sqft_living", "bedrooms"}.issubset(data.columns):
        data["sqft_per_bedroom"] = data["sqft_living"] / data["bedrooms"].replace(0, np.nan)
    if {"sqft_living", "bathrooms"}.issubset(data.columns):
        data["sqft_per_bathroom"] = data["sqft_living"] / data["bathrooms"].replace(0, np.nan)
    if "yr_renovated" in data.columns:
        data["was_renovated"] = (data["yr_renovated"].fillna(0) > 0).astype(int)
    if {"yr_built", "sale_year"}.issubset(data.columns):
        data["house_age"] = data["sale_year"] - data["yr_built"]
    if {"floors", "bedrooms", "bathrooms"}.issubset(data.columns):
        data["room_score"] = data["bedrooms"] + data["bathrooms"] + data["floors"]
    drop_cols = [c for c in ["price", "log_price", "date", "street", "country"] if c in data.columns]
    return data.drop(columns=drop_cols).replace([np.inf, -np.inf], np.nan)
