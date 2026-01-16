import pandas as pd
import numpy as np
import warnings
import pytz
import holidays

warnings.filterwarnings("ignore")

input_file = "model_ready_data.csv"
output_file = "feature_engineered_data.csv"
areas = ["DK1", "DK2", "DE", "NO2", "SE4"]


def add_holidays_and_dst(df):
    years = df.index.year.unique().tolist()

    dk_holidays = holidays.DK(years=years)
    de_holidays = holidays.DE(years=years)
    se_holidays = holidays.SE(years=years)
    no_holidays = holidays.NO(years=years)

    df["is_holiday_dk"] = df.index.isin(dk_holidays).astype(int)
    df["is_holiday_de"] = df.index.isin(de_holidays).astype(int)
    df["is_holiday_se"] = df.index.isin(se_holidays).astype(int)
    df["is_holiday_no"] = df.index.isin(no_holidays).astype(int)

    days_until = []
    for date in df.index.normalize():
        for days in range(1, 8):
            if (date + pd.Timedelta(days=days)) in dk_holidays:
                days_until.append(days)
                break
        else:
            days_until.append(8)
    df["days_until_holiday_dk"] = days_until

    cph_tz = pytz.timzone("Europe/Copenhagen")

    dst_vals = []
    for ts in df.index:
        local_time = pytz.utc.localize(ts).astimezone(cph_tz)
        dst_vals.append(int(local_time.dst().total_seconds() != 0))
    df["is_dst"] = dst_vals

    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    return df


def add_residuial_load(df):
    for area in areas:
        load_col = f"Forecast_Load_{area}"

        solar_col = f"{area}_Solar_Predicted"
        wind_off_col = f"{area}_Offshore_Wind_Predicted"
        wind_on_col = f"{area}_Onshore_Wind_Predicted"

        required = [load_col, solar_col, wind_off_col, wind_on_col]
        missing = [c for c in required if c not in df.columns]

        if missing:
            continue

        ren_gen = (
            df[solar_col].fillna(0)
            + df[wind_off_col].fillna(0)
            + df[wind_on_col].fillna(0)
        )
        df[f"Residual_Load_{area}"] = df[load_col] - ren_gen
        df[f"Solar_Ratio_{area}"] = df[solar_col] / df[load_col].replace(0, 1)

        total_wind = df[wind_off_col].fillna(0) + df[wind_on_col].fillna(0)
        df[f"Wind_Ratio_{area}"] = total_wind / df[load_col].replace(0, 1)

    return df


def add_lags_and_spreads(df):
    price_cols = [c for c in df.columns if "Price_EUR" in c]

    for col in price_cols:
        df[f"{col}_lag24"] = df[col].shift(24)
        df[f"{col}_lag48"] = df[col].shift(48)
        df[f"{col}_lag168"] = df[col].shift(168)

    if "Price_EUR_DE_lag24" in df.columns:
        if "Price_EUR_DK1_lag24" in df.columns:
            df["Spread_DE_DK1_lag24"] = (
                df["Price_EUR_DE_lag24"] - df["Price_EUR_DK1_lag24"]
            )
        if "Price_EUR_DK2_lag24" in df.columns:
            df["Spread_DE_DK2_lag24"] = (
                df["Price_EUR_DE_lag24"] - df["Price_EUR_DK2_lag24"]
            )

    if "Price_EUR_SE4_lag24" in df.columns and "Price_EUR_DK2_lag24" in df.columns:
        df["Spread_SE4_DK2_lag24"] = (
            df["Price_EUR_SE4_lag24"] - df["Price_EUR_DK2_lag24"]
        )

    gen_cols = [c for c in df.columns if "_Predicted" in c or "_Actual" in c]
    for col in gen_cols:
        df[f"{col}_lag24"] = df[col].shift(24)
        df[f"{col}_lag168"] = df[col].shift(168)

    return df


def add_gradients(df):
    wind_solar_cols = [
        c
        for c in df.columns
        if any(x in c for x in ["Wind_Predicted", "Solar_Predicted"])
        and "lag" not in c
        and "grad" not in c
    ]

    for col in wind_solar_cols:
        df[f"{col}_grad1"] = df[col].diff(1)
        df[f"{col}_grad3"] = df[col].diff(3)

    return df


if __name__ == "__main__":
    print(f"Loading {input_file}")
    df = pd.read_csv(input_file, parse_dates=["HourUTC"], index_col="HourUTC")

    df = add_holidays_and_dst(df)
    df = add_residuial_load(df)
    df = add_lags_and_spreads(df)
    df = add_gradients(df)

    df.dropna(inplace=True)

    df.to_csv(output_file)
    print(f"Saved to {output_file}")
    print(f"Shape: {df.shape}")
