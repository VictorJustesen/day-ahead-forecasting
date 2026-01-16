import pandas as pd
import numpy as np
import xgboost as xgb
import warnings

warnings.simplefilter(action="ignore", category=pd.errors.PerformanceWarning)
warnings.simplefilter(action="ignore", category=FutureWarning)

weather_file = "historical_weather_combined_2020_2024.csv"
generation_file = "processed_generation_DK_SE_NO_DE.csv"

allowed_types = ["Onshore Wind", "Offshore Wind", "Solar"]

model_params = {
    "n_estimators": 3000,
    "learning_rate": 0.025,
    "max_depth": 7,
    "min_child_weight": 3,
    "n_jobs": -1,
    "early_stopping_rounds": 50,
}


class CapasityManager:
    @staticmethod
    def get_official_de_onshore(dates):
        xp = [
            pd.Timestamp("2020-01-01").value,
            pd.Timestamp("2021-01-01").value,
            pd.Timestamp("2022-01-01").value,
            pd.Timestamp("2023-01-01").value,
            pd.Timestamp("2023-12-31").value,
        ]
        fp = [54000, 55800, 58000, 61000, 61500]
        return np.interp(dates.astype(np.int64), xp, fp)

    @staticmethod
    def get_official_de_solar(dates):
        xp = [
            pd.Timestamp("2020-01-01").value,
            pd.Timestamp("2021-01-01").value,
            pd.Timestamp("2022-01-01").value,
            pd.Timestamp("2023-01-01").value,
            pd.Timestamp("2023-12-31").value,
        ]
        fp = [54000, 59000, 67000, 82000, 85000]
        return np.interp(dates.astype(np.int64), xp, fp)

    @staticmethod
    def estimate_smart_capacity(series, window_days=90):
        roll_cap = series.rolling(
            window=24 * window_days, min_periods=24 * 7, center=True
        ).quantile(0.99)
        roll_cap = roll_cap.ffill().bfill()
        smart_cap = roll_cap.cummax()
        if smart_cap.iloc[0] < 10:
            smart_cap = smart_cap.replace(to_replace=0, method="bfill")
        return smart_cap

    def get_capacity(self, df, zone, tech):
        if zone == "DE" and tech == "Onshore Wind":
            return self.get_official_de_onshore(df["HourUTC"])
        elif zone == "DE" and tech == "Solar":
            return self.get_official_de_solar(df["HourUTC"])
        else:
            return self.estimate_smart_capacity(df["ActualGeneration"])


def prepare_features(df_w, zone, tech):
    df_feat = df_w.copy()
    feature_cols = []

    zone_prefix = f"{zone}_"
    zone_cols = [c for c in df_w.columns if c.startswith(zone_prefix)]

    if not zone_cols and zone == "DE":
        zone_cols = [c for c in df_w.columns if c.startswith("DE_")]

    if "Wind" in tech:
        wind_cols = [c for c in zone_cols if "Wind_100m" in c]
        dir_cols = [c for c in zone_cols if "Direction" in c]

        if wind_cols:
            df_feat["wind_avg"] = df_feat[wind_cols].mean(axis=1)

            cubed_winds = df_feat[wind_cols] ** 3
            df_feat["power_proxy"] = cubed_winds.mean(axis=1)

            feature_cols.extend(["power_proxy", "wind_avg"])

            df_feat["wind_lag1"] = df_feat["wind_avg"].shift(1)
            df_feat["wind_lag12"] = df_feat["wind_avg"].shift(12)
            df_feat["wind_lag24"] = df_feat["wind_avg"].shift(24)

            feature_cols.extend(["wind_lag1", "wind_lag12", "wind_lag24"])
            feature_cols.extend(wind_cols)

            if dir_cols:
                df_feat["dir_avg"] = df_feat[dir_cols].mean(axis=1)
                rads = np.deg2rad(df_feat["dir_avg"])
                df_feat["wind_u"] = -df_feat["wind_avg"] * np.sin(rads)
                df_feat["wind_v"] = -df_feat["wind_avg"] * np.cos(rads)
                feature_cols.extend(["wind_u", "wind_v"])

    elif "Solar" in tech:
        rad_cols = [c for c in zone_cols if "Solar_Rad" in c]
        temp_cols = [c for c in zone_cols if "Temp_2m" in c]

        if rad_cols:
            df_feat["rad_avg"] = df_feat[rad_cols].mean(axis=1)
            df_feat["rad_lag1"] = df_feat["rad_avg"].shift(1)
            df_feat["rad_lag24"] = df_feat["rad_avg"].shift(24)

            feature_cols.extend(["rad_avg", "rad_lag1", "rad_lag24"])
            feature_cols.extend(rad_cols)

        if temp_cols:
            df_feat["temp_avg"] = df_feat[temp_cols].mean(axis=1)
            df_feat["temp_lag24"] = df_feat["temp_avg"].shift(24)
            feature_cols.extend(["temp_avg", "temp_lag24"])

    df_feat["hour_sin"] = np.sin(2 * np.pi * df_feat["HourUTC"].dt.hour / 24)
    df_feat["hour_cos"] = np.cos(2 * np.pi * df_feat["HourUTC"].dt.hour / 24)
    df_feat["day_sin"] = np.sin(2 * np.pi * df_feat["HourUTC"].dt.dayofyear / 365)
    df_feat["day_cos"] = np.cos(2 * np.pi * df_feat["HourUTC"].dt.dayofyear / 365)

    feature_cols.extend(["hour_sin", "hour_cos", "day_sin", "day_cos"])

    df_feat = df_feat.bfill()
    df_feat = df_feat.ffill()

    return df_feat, feature_cols


def run_pipeline():
    print("Loading weather data")
    df_w = pd.read_csv(weather_file, sep=";")
    df_w["HourUTC"] = pd.to_datetime(df_w["HourUTC"])

    wind_cols_all = [c for c in df_w.columns if "Wind_100m" in c]
    if wind_cols_all:
        sample_mean = df_w[wind_cols_all].mean().mean()
        if sample_mean > 15:
            print(f"Converting wind from km/h to m/s (mean: {sample_mean:.1f})")
            df_w[wind_cols_all] = df_w[wind_cols_all] / 3.6

    print("Loading generation data")
    df_g = pd.read_csv(generation_file, sep=";")
    df_g["HourUTC"] = pd.to_datetime(df_g["HourUTC"], utc=True).dt.tz_convert(None)

    df_g = df_g[df_g["ForecastType"].isin(allowed_types)].copy()

    targets = df_g[["PriceArea", "ForecastType"]].drop_duplicates().values
    print(f"Processing {len(targets)} targets")

    cap_manager = CapasityManager()
    summary_results = []
    all_preds = []

    for zone, tech in targets:
        print(f"{zone} - {tech}")

        mask = (df_g["PriceArea"] == zone) & (df_g["ForecastType"] == tech)
        df_target = df_g[mask].copy()

        if df_target["ActualGeneration"].dtype == object:
            df_target["ActualGeneration"] = (
                df_target["ActualGeneration"].str.replace(",", ".").astype(float)
            )

        df_target = (
            df_target.set_index("HourUTC")[["ActualGeneration"]]
            .resample("1h")
            .mean()
            .reset_index()
        )
        df_target.dropna(subset=["ActualGeneration"], inplace=True)

        if len(df_target) < 1000:
            print("Skip")
            continue

        df_target.sort_values("HourUTC", inplace=True)
        df_target["InstalledCapacity"] = cap_manager.get_capacity(df_target, zone, tech)

        df_target = df_target[df_target["InstalledCapacity"] > 1]
        df_target["LoadFactor"] = (
            df_target["ActualGeneration"] / df_target["InstalledCapacity"]
        )
        df_target["LoadFactor"] = df_target["LoadFactor"].clip(0, 1.1)

        df_features, feature_names = prepare_features(df_w, zone, tech)

        df_model = pd.merge(
            df_features,
            df_target[
                ["HourUTC", "LoadFactor", "InstalledCapacity", "ActualGeneration"]
            ],
            on="HourUTC",
            how="inner",
        )
        df_model.dropna(subset=feature_names + ["LoadFactor"], inplace=True)

        if df_model.empty:
            print("Skip")
            continue

        print(f"Training {len(df_model)} hours")

        X = df_model[feature_names]
        y = df_model["LoadFactor"]

        train_mask = df_model["HourUTC"] < pd.Timestamp("2024-01-01")
        test_mask = df_model["HourUTC"] >= pd.Timestamp("2024-01-01")

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        if len(X_train) < 1000 or len(X_test) < 100:
            print("Skip")
            continue

        model = xgb.XGBRegressor(**model_params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        pred_lf_all = model.predict(X)
        pred_lf_all = np.clip(pred_lf_all, 0, 1.1)

        pred_mw_all = pred_lf_all * df_model["InstalledCapacity"]
        actual_mw_all = df_model["ActualGeneration"]

        mae = np.abs(actual_mw_all - pred_mw_all).mean()

        print(f"MAE: {mae:.2f} MW")

        summary_results.append({"Zone": zone, "Tech": tech, "MAE": mae})

        output_df = pd.DataFrame(
            {
                "HourUTC": df_model["HourUTC"],
                "Zone": zone,
                "Technology": tech,
                "Actual_MW": actual_mw_all,
                "Predicted_MW": pred_mw_all,
            }
        )

        all_preds.append(output_df)

    print("Summary")
    if summary_results:
        summary_df = pd.DataFrame(summary_results)
        print(summary_df)

        if all_preds:
            master_df = pd.concat(all_preds, ignore_index=True)
            master_df = master_df.sort_values(
                ["Zone", "Technology", "HourUTC"]
            ).reset_index(drop=True)
            master_df.to_csv("master_generation_forecast_2020_2024.csv", index=False)
            print(f"Saved master_generation_forecast_2020_2024.csv")


if __name__ == "__main__":
    run_pipeline()
