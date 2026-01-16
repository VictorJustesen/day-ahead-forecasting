import pandas as pd

drop_cols = {
    "Transmission": [
        "ScheduledExchangeDayAhead",
        "ScheduledExchangeIntraday",
        "PhysicalExchangeNonvalidated",
        "PhysicalExchangeSettlement",
        "CongestionIncomeDKK",
        "CongestionIncomeEUR",
        "HomePriceDKK",
        "HomePriceEUR",
        "ConnectedPriceDKK",
        "ConnectedPriceEUR",
    ],
    "RegulatingBalance": [
        "mFRRUpActBal",
        "mFRRDownActBal",
        "mFRRUpActSpec",
        "mFRRDownActSpec",
        "ImbalancePriceDKK",
        "BalancingPowerPriceUpDKK",
        "BalancingPowerPriceDownDKK",
    ],
    "ProductionConsumption": [
        "LocalPowerMWh",
        "CommercialPowerMWh",
        "LocalPowerSelfConMWh",
        "GridLossTransmissionMWh",
        "GridLossInterconnectorsMWh",
        "GridLossDistributionMWh",
        "PowerToHeatMWh",
        "GrossConsumptionMWh",
    ],
}


def normalize_index(df):
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "HourUTC"
    return df


def load_csv(file_path, dataset_type=None):
    print(f"Loading {file_path}")

    with open(file_path, "r") as f:
        first_line = f.readline()
    sep = ";" if ";" in first_line else ","
    decimal = "," if ";" in first_line else "."

    df = pd.read_csv(file_path, sep=sep, decimal=decimal, skipinitialspace=True)

    time_cols = ["HourUTC", "HourDK", "DateTime", "TimeUTC", "Minutes5UTC", "Date"]
    found_time = None
    for col in time_cols:
        if col in df.columns:
            found_time = col
            break

    if found_time:
        df[found_time] = pd.to_datetime(df[found_time], errors="coerce")
        df.set_index(found_time, inplace=True)
        df = normalize_index(df)
    else:
        return None

    if dataset_type and dataset_type in drop_cols:
        bad_cols = [c for c in drop_cols[dataset_type] if c in df.columns]
        if bad_cols:
            df.drop(columns=bad_cols, inplace=True)

    return df


def process_transmission(file_path):
    df = load_csv(file_path, "Transmission")
    if df is None:
        return None

    if "PriceArea" in df.columns:
        df = df[df["PriceArea"].isin(["DK1", "DK2"])]

    df_pivot = df.pivot_table(
        index="HourUTC",
        columns=["PriceArea", "ConnectedArea"],
        values=["ImportCapacity", "ExportCapacity"],
        aggfunc="mean",
    )
    df_pivot.columns = [
        f"{val}_{p_area}_{c_area}" for val, p_area, c_area in df_pivot.columns
    ]
    return df_pivot


def process_prices(file_paths):
    if isinstance(file_paths, str):
        file_paths = [file_paths]

    all_dfs = []
    for fp in file_paths:
        df = load_csv(fp)
        if df is not None:
            all_dfs.append(df)

    if not all_dfs:
        return None

    df = pd.concat(all_dfs)
    target_areas = ["DK1", "DK2", "DE", "SE4", "NO2"]

    if "PriceArea" in df.columns:
        df = df[df["PriceArea"].isin(target_areas)]

    price_col = (
        "DayAheadPriceEUR" if "DayAheadPriceEUR" in df.columns else "SpotPriceEUR"
    )

    df_pivot = df.pivot_table(index="HourUTC", columns="PriceArea", values=price_col)
    df_pivot.columns = [f"Price_EUR_{col}" for col in df_pivot.columns]
    return df_pivot


def process_imbalance(file_path):
    df = load_csv(file_path, "RegulatingBalance")
    if df is None:
        return None

    if "PriceArea" in df.columns:
        df = df[df["PriceArea"].isin(["DK1", "DK2"])]

    df_pivot = df.pivot_table(
        index="HourUTC", columns="PriceArea", values="ImbalancePriceEUR"
    )
    df_pivot.columns = [f"ImbalancePrice_EUR_{col}" for col in df_pivot.columns]
    return df_pivot


def load_generation_forecasts(file_path):
    print(f"Loading {file_path}")
    df_gen = pd.read_csv(file_path, parse_dates=["HourUTC"])

    df_pred = df_gen.pivot_table(
        index="HourUTC",
        columns=["Zone", "Technology"],
        values="Predicted_MW",
        aggfunc="first",
    )
    df_pred.columns = [
        f'{zone}_{tech.replace(" ", "_")}_Predicted' for zone, tech in df_pred.columns
    ]
    df_pred = normalize_index(df_pred)

    return df_pred


if __name__ == "__main__":
    files = {
        "Generation": "/Users/victor/School/sem7/energy/master_generation_forecast_2020_2024.csv",
        "Transmission": "/Users/victor/School/sem7/energy/Transmissionlines.csv",
        "Load_Forecast": "/Users/victor/School/sem7/energy/forecast_load.csv",
        "Imbalance": "/Users/victor/School/sem7/energy/RegulatingBalancePowerdata-2.csv",
        "Prices": [
            "/Users/victor/School/sem7/energy/dk1.csv",
            "/Users/victor/School/sem7/energy/dk2.csv",
            "/Users/victor/School/sem7/energy/de.csv",
            "/Users/victor/School/sem7/energy/se4.csv",
            "/Users/victor/School/sem7/energy/no2.csv",
        ],
    }

    data = {}

    data["Generation"] = load_generation_forecasts(files["Generation"])
    data["Prices"] = process_prices(files["Prices"])
    data["Transmission"] = process_transmission(files["Transmission"])
    data["Load"] = load_csv(files["Load_Forecast"], "ProductionConsumption")
    data["Imbalance"] = process_imbalance(files["Imbalance"])

    print("Merging data")
    master_df = data["Prices"]

    for name, df in data.items():
        if name != "Prices" and df is not None:
            master_df = master_df.join(df, how="outer")

    master_df.sort_index(inplace=True)
    master_df.to_csv("master_thesis_data.csv")

    print(f"Saved master_thesis_data.csv")
    print(f"Shape: {master_df.shape}")
