import openmeteo_requests
import requests_cache
import pandas as pd
from retry_requests import retry
import time

locations = {
    "DE_Offshore_1": {"lat": 54.00, "lon": 6.50},
    "DE_Onshore_1": {"lat": 53.4, "lon": 6.9},
    "DE_Onshore_2": {"lat": 54.6, "lon": 14.0},
    "DE_Onshore_3": {"lat": 53.28, "lon": 13.96},
    "DE_Onshore_4": {"lat": 53.25, "lon": 12.05},
    "DE_Onshore_5": {"lat": 52.55, "lon": 12.92},
    "DE_Onshore_6": {"lat": 50.66, "lon": 8.04},
    "DE_Sun_1": {"lat": 48.15, "lon": 9.38},
    "DE_Sun_2": {"lat": 48.66, "lon": 11.23},
    "DE_Sun_3": {"lat": 48.82, "lon": 12.76},
    "DE_Sun_4": {"lat": 51.18, "lon": 12.40},
    "DE_Sun_5": {"lat": 52.65, "lon": 13.68},
    "DK1_Onshore_1": {"lat": 56.10, "lon": 8.50},
    "DK1_Sun_1": {"lat": 55.40, "lon": 9.40},
    "DK2_Sun_1": {"lat": 55.60, "lon": 12.00},
    "DK2_Onshore_1": {"lat": 54.70, "lon": 11.50},
    "DK2_Sun_2": {"lat": 55.10, "lon": 14.90},
    "NO2_Sun_1": {"lat": 58.65, "lon": 6.10},
    "NO2_Onshore_1": {"lat": 59.10, "lon": 7.50},
    "NO2_Offshore_1": {"lat": 58.25, "lon": 6.70},
    "SE4_Offshore_1": {"lat": 55.30, "lon": 13.15},
    "SE4_Onshore_1": {"lat": 56.50, "lon": 14.50},
    "SE4_Sun_1": {"lat": 55.80, "lon": 13.00},
}

start_date = "2020-01-01"
end_date = "2024-12-31"

gfs_api_url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
era5_api_url = "https://archive-api.open-meteo.com/v1/archive"
output_file = "historical_weather_combined_2020_2024.csv"

cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
retry_session = retry(cache_session, retries=5, backoff_factor=1.0)
openmeteo = openmeteo_requests.Client(session=retry_session)

switch_date = pd.Timestamp("2021-04-01")


def get_params(lat, lon, start, end, model_type):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": [
            "temperature_2m",
            "wind_speed_100m",
            "shortwave_radiation",
            "wind_direction_100m",
        ],
        "timezone": "UTC",
    }

    if model_type == "gfs":
        params["models"] = "gfs_seamless"

    return params


def process_response(response, name):
    hourly = response.Hourly()
    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", origin="unix"),
            periods=hourly.Variables(0).ValuesAsNumpy().shape[0],
            freq=pd.Timedelta(seconds=hourly.Interval()),
        )
    }

    hourly_data["Temp_2m"] = hourly.Variables(0).ValuesAsNumpy()
    hourly_data["Wind_100m"] = hourly.Variables(1).ValuesAsNumpy()
    hourly_data["Solar_Rad"] = hourly.Variables(2).ValuesAsNumpy()
    hourly_data["Wind_Direction"] = hourly.Variables(3).ValuesAsNumpy()

    df = pd.DataFrame(data=hourly_data)
    df["HubName"] = name

    if "DK1" in name:
        df["Zone"] = "DK1"
    elif "DK2" in name:
        df["Zone"] = "DK2"
    elif "NO2" in name:
        df["Zone"] = "NO2"
    elif "SE4" in name:
        df["Zone"] = "SE4"
    elif "DE" in name:
        df["Zone"] = "DE"

    return df


def fetch_weather():
    all_data = []

    start_dt = pd.Timestamp(start_date)
    end_dt = pd.Timestamp(end_date)

    print(f"Fetching {start_dt.date()} to {end_dt.date()}")
    print(f"Locations: {len(locations)}")

    for name, coords in locations.items():
        print(f"Processing {name}")
        location_dfs = []

        if start_dt < switch_date:
            phase_end = min(end_dt, switch_date - pd.Timedelta(days=1))
            params = get_params(
                coords["lat"], coords["lon"], start_dt, phase_end, "era5"
            )

            try:
                responses = openmeteo.weather_api(era5_api_url, params=params)
                location_dfs.append(process_response(responses[0], name))
            except Exception as e:
                print(f"ERA5 failed")

        if end_dt >= switch_date:
            phase_start = max(start_dt, switch_date)
            params = get_params(
                coords["lat"], coords["lon"], phase_start, end_dt, "gfs"
            )

            try:
                responses = openmeteo.weather_api(gfs_api_url, params=params)
                location_dfs.append(process_response(responses[0], name))
            except Exception as e:
                print(f"GFS failed")

        if location_dfs:
            all_data.append(pd.concat(location_dfs))

        time.sleep(6)

    if not all_data:
        print("No data fetched")
        return

    print("Agregating data")
    full_df = pd.concat(all_data)

    numeric_cols = ["Temp_2m", "Wind_100m", "Solar_Rad", "Wind_Direction"]

    pivoted_df = full_df.pivot(index="date", columns="HubName", values=numeric_cols)
    pivoted_df.columns = [f"{col[1]}_{col[0]}" for col in pivoted_df.columns]
    pivoted_df.reset_index(inplace=True)
    pivoted_df.rename(columns={"date": "HourUTC"}, inplace=True)

    pivoted_df.to_csv(output_file, index=False, sep=";")
    print(f"Saved to {output_file}")
    print(f"Shape: {pivoted_df.shape}")


if __name__ == "__main__":
    fetch_weather()
