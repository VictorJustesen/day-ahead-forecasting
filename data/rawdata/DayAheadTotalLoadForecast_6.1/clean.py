import pandas as pd
import glob


def process_load_forecasts():
    files = glob.glob("*DayAheadTotalLoadForecast*.csv")

    print(f"Found {len(files)} files")

    target_zones = [
        "DK1",
        "DK2",
        "NO2",
        "NO2_NO",
        "SE3",
        "SE4",
        "DE",
        "DE_LU",
        "DE_AT_LU",
    ]
    all_data = []

    for f in files:
        print(f"Reading {f}")
        df = pd.read_csv(f, sep="\t", decimal=".")
        if len(df.columns) < 3:
            df = pd.read_csv(f, sep=",", decimal=".")

        df.columns = df.columns.str.strip()

        if "MapCode" in df.columns:
            df["MapCode"] = df["MapCode"].astype(str).str.strip()
            df_filtered = df[df["MapCode"].isin(target_zones)].copy()

            if not df_filtered.empty:
                all_data.append(df_filtered)

    print("Combining data")
    full_df = pd.concat(all_data, ignore_index=True)

    full_df["DateTime"] = pd.to_datetime(full_df["DateTime"], errors="coerce")
    full_df = full_df.dropna(subset=["DateTime"])

    full_df["MapCode"] = full_df["MapCode"].replace(
        {"DE_LU": "DE", "DE_AT_LU": "DE", "NO2_NO": "NO2"}
    )

    print("Pivoting")
    pivot_df = full_df.pivot_table(
        index="DateTime", columns="MapCode", values="TotalLoadValue", aggfunc="mean"
    )

    pivot_df = pivot_df.resample("1h").mean()

    new_columns = {col: f"Forecast_Load_{col}" for col in pivot_df.columns}
    pivot_df = pivot_df.rename(columns=new_columns)

    pivot_df = pivot_df.interpolate(method="linear", limit=3)
    pivot_df.index.name = "HourUTC"

    return pivot_df


if __name__ == "__main__":
    df_load = process_load_forecasts()

    output_file = "forecast_load.csv"
    df_load.to_csv(output_file)

    print(f"Saved to {output_file}")
    print(f"Shape: {df_load.shape}")
