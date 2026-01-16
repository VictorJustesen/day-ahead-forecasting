import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

input_file = "master_thesis_data.csv"
output_file = "model_ready_data.csv"

start_date = "2020-01-01"
end_date = "2024-10-01"

target_cols = ["Price_EUR_DK1", "Price_EUR_DK2"]
drop_cols = ["Minutes5DK", "PriceArea", "Forecast_Load_DE_Legacy"]


def load_data():
    print(f"Loading {input_file}")
    df = pd.read_csv(input_file, parse_dates=["HourUTC"], index_col="HourUTC")
    df.sort_index(inplace=True)

    cols_to_drop = [c for c in drop_cols if c in df.columns]
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)

    actual_cols = [c for c in df.columns if "Actual" in c or "actual" in c.lower()]
    if actual_cols:
        df.drop(columns=actual_cols, inplace=True)

    mask = (df.index >= start_date) & (df.index < end_date)
    df = df.loc[mask]

    return df


def smart_interpolaton(df):
    trans_cols = [c for c in df.columns if "Capacity" in c]
    if trans_cols:
        df[trans_cols] = df[trans_cols].fillna(0.0)

    df = df.interpolate(method="linear", limit=6)
    return df


def clean_nans(df):
    df.dropna(inplace=True)
    return df


def create_time_features(df):
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["day_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df.index.month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df.index.month - 1) / 12)
    return df


def remove_physics_errors(df):
    forecast_cols = [
        c
        for c in df.columns
        if any(x in c for x in ["Predicted", "Forecast", "Solar", "Wind"])
    ]

    for col in forecast_cols:
        if col in df.columns and (df[col] < 0).any():
            df[col] = df[col].clip(lower=0)

    return df


def scale_features(df):
    cols_to_exclude = target_cols + [c for c in df.columns if "Imbalance" in c]
    features = [c for c in df.columns if c not in cols_to_exclude]

    scaler = StandardScaler()

    if features:
        df[features] = scaler.fit_transform(df[features])
        joblib.dump(scaler, "feature_scaler.pkl")

    return df


if __name__ == "__main__":
    df = load_data()
    df = smart_interpolaton(df)
    df = remove_physics_errors(df)
    df = clean_nans(df)
    df = create_time_features(df)
    df = scale_features(df)

    df.to_csv(output_file)
    print(f"Saved to {output_file}")
    print(f"Shape: {df.shape}")
