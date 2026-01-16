import pandas as pd
import glob
import os
from datetime import datetime, timedelta

zone_mapping = {
    "10YDK-1--------W": "DK1",
    "10YDK-2--------M": "DK2",
    "10YNO-2--------T": "NO2",
    "10Y1001A1001A47J": "SE4",
    "10Y1001A1001A83F": "DE",
    "10YCB-GERMANY--8": "DE",
    "10Y1001A1001A63L": "DE",
    "10YDE-RWENET---I": "DE",
    "10YDE-EON------1": "DE",
    "10YDE-VE-------2": "DE",
    "10YDE-ENBW-----N": "DE",
}

type_mapping = {
    "Solar": "Solar",
    "B16": "Solar",
    "Wind Onshore": "Onshore Wind",
    "B19": "Onshore Wind",
    "Wind Offshore": "Offshore Wind",
    "B18": "Offshore Wind",
}

input_folder = "./"
output_file = "processed_generation_DK_SE_NO_DE.csv"


def parse_timestamp(mtu_str):
    try:
        start_str = mtu_str.split(" - ")[0]
        return pd.to_datetime(start_str, dayfirst=True)
    except Exception:
        return pd.NaT


def float_to_comma(x):
    return f"{x:.6f}".replace(".", ",")


def process_files():
    files = glob.glob(os.path.join(input_folder, "*.*"))
    files = [f for f in files if f.endswith(".csv") or f.endswith(".txt")]

    total = len(files)
    print(f"Found {total} files")

    first_chunk = True

    for i, file_path in enumerate(files):
        print(f"{i+1}/{total}: {os.path.basename(file_path)}")

        try:
            df = pd.read_csv(file_path, sep="\t", engine="python")
            if df.shape[1] < 2:
                df = pd.read_csv(file_path, sep=",")

            cols = df.columns
            map_col = next((c for c in cols if "MapCode" in c or "Area" in c), None)
            type_col = next((c for c in cols if "ProductionType" in c), None)
            val_col = next(
                (c for c in cols if "Actual" in c or "Generation" in c), None
            )
            time_col = next((c for c in cols if "MTU" in c or "Time" in c), None)

            if not (map_col and type_col and val_col and time_col):
                print("  Skip: missing columns")
                continue

            present_codes = set(df[map_col].unique())
            keep_codes = []

            de_country = "10Y1001A1001A83F"
            de_bidding = "10YCB-GERMANY--8"
            de_tsos = [
                "10Y1001A1001A63L",
                "10YDE-RWENET---I",
                "10YDE-EON------1",
                "10YDE-VE-------2",
                "10YDE-ENBW-----N",
            ]

            if de_country in present_codes:
                keep_codes.append(de_country)
            elif de_bidding in present_codes:
                keep_codes.append(de_bidding)
            else:
                tsos_present = [c for c in de_tsos if c in present_codes]
                keep_codes.extend(tsos_present)

            nordics = [
                "10YDK-1--------W",
                "10YDK-2--------M",
                "10YNO-2--------T",
                "10Y1001A1001A47J",
            ]
            keep_codes.extend([c for c in nordics if c in present_codes])

            df = df[df[map_col].isin(keep_codes)].copy()

            if df.empty:
                print("  Skip: no relevant data")
                continue

            df["PriceArea"] = df[map_col].map(zone_mapping)
            df = df[df[type_col].isin(type_mapping.keys())].copy()
            if df.empty:
                continue

            df["ForecastType"] = df[type_col].map(type_mapping)

            if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
                df[time_col] = (
                    df[time_col].astype(str).str.replace(r" \(UTC\)", "", regex=True)
                )
                df["HourUTC"] = df[time_col].apply(parse_timestamp)
            else:
                df["HourUTC"] = df[time_col]

            if df[val_col].dtype == object:
                df["ActualGeneration"] = (
                    df[val_col]
                    .astype(str)
                    .str.replace(".", "")
                    .str.replace(",", ".")
                    .astype(float)
                )
            else:
                df["ActualGeneration"] = df[val_col]

            df_agg = df.groupby(
                ["HourUTC", "PriceArea", "ForecastType"], as_index=False
            )["ActualGeneration"].sum()

            df_agg["HourUTC_Obj"] = pd.to_datetime(df_agg["HourUTC"]).dt.tz_localize(
                "UTC"
            )
            df_agg["HourDK_Obj"] = df_agg["HourUTC_Obj"].dt.tz_convert(
                "Europe/Copenhagen"
            )

            df_agg["HourUTC_Str"] = df_agg["HourUTC_Obj"].dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            df_agg["HourDK_Str"] = df_agg["HourDK_Obj"].dt.strftime("%Y-%m-%d %H:%M:%S")

            now = datetime.utcnow()
            df_agg["TimestampUTC"] = now.strftime("%Y-%m-%d %H:%M:%S")
            df_agg["TimestampDK"] = (now + timedelta(hours=1)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            final_df = df_agg[
                [
                    "HourUTC_Str",
                    "HourDK_Str",
                    "PriceArea",
                    "ForecastType",
                    "ActualGeneration",
                    "TimestampUTC",
                    "TimestampDK",
                ]
            ].copy()

            final_df.rename(
                columns={"HourUTC_Str": "HourUTC", "HourDK_Str": "HourDK"}, inplace=True
            )

            final_df["ActualGeneration"] = final_df["ActualGeneration"].apply(
                float_to_comma
            )

            if first_chunk:
                final_df.to_csv(output_file, sep=";", index=False, mode="w")
                first_chunk = False
            else:
                final_df.to_csv(
                    output_file, sep=";", index=False, mode="a", header=False
                )

            print(f"  Appended {len(final_df)} rows")
            del df, df_agg, final_df

        except Exception as e:
            print(f"  Error: {e}")

    print(f"Saved to {output_file}")


if __name__ == "__main__":
    if not os.path.exists(input_folder):
        os.makedirs(input_folder)
        print(f"Created {input_folder}")
    else:
        process_files()
