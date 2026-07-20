"""
generate_sample_data.py
------------------------
Builds a synthetic dataset that mirrors the structure of the US Accidents
dataset (Kaggle, by Sobhan Moosavi), used here for Prodigy InfoTech's
traffic accident analysis task.

IMPORTANT: Swap in the real dataset before final submission:
https://github.com/Prodigy-InfoTech/data-science-datasets (Task 5 folder)
or https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

Official dataset columns include (subset used here):
ID, Severity, Start_Time, End_Time, Start_Lat, Start_Lng, City, County,
State, Temperature(F), Humidity(%), Pressure(in), Visibility(mi),
Wind_Speed(mph), Precipitation(in), Weather_Condition, Amenity, Bump,
Crossing, Give_Way, Junction, No_Exit, Railway, Roundabout, Station,
Stop, Traffic_Calming, Traffic_Signal, Turning_Loop, Sunrise_Sunset

traffic_accident_analysis.py runs unchanged against the real file since
the column names line up exactly.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RANDOM_SEED = 42
NUM_RECORDS = 8000

rng = np.random.default_rng(RANDOM_SEED)

# Cities with approximate real coordinates, weighted so a handful of
# metro areas dominate the counts (mirrors the real dataset's skew
# toward a small number of high-traffic cities)
CITY_TABLE = [
    ("Miami", "FL", 25.7617, -80.1918, 0.16),
    ("Los Angeles", "CA", 34.0522, -118.2437, 0.14),
    ("Houston", "TX", 29.7604, -95.3698, 0.11),
    ("Charlotte", "NC", 35.2271, -80.8431, 0.09),
    ("Orlando", "FL", 28.5383, -81.3792, 0.08),
    ("Dallas", "TX", 32.7767, -96.7970, 0.08),
    ("Austin", "TX", 30.2672, -97.7431, 0.07),
    ("Atlanta", "GA", 33.7490, -84.3880, 0.07),
    ("Phoenix", "AZ", 33.4484, -112.0740, 0.06),
    ("Sacramento", "CA", 38.5816, -121.4944, 0.05),
    ("Nashville", "TN", 36.1627, -86.7816, 0.04),
    ("Star Junction", "PA", 40.0787, -79.7217, 0.03),
    ("Stromsburg", "NE", 41.1147, -97.5975, 0.02),
]


def weighted_hour_distribution():
    """Morning/evening commute peaks, quiet overnight hours."""
    weights = np.array([
        1, 1, 1, 1, 2, 4, 8, 12, 14, 8, 6, 6,   # 0-11
        7, 6, 6, 7, 10, 14, 13, 8, 6, 4, 3, 2,  # 12-23
    ], dtype=float)
    return weights / weights.sum()


def build_dataframe():
    city_names = [row[0] for row in CITY_TABLE]
    city_probs = [row[4] for row in CITY_TABLE]
    city_lookup = {row[0]: row for row in CITY_TABLE}
    city_pick = rng.choice(city_names, size=NUM_RECORDS, p=city_probs)

    weather_conditions = ["Clear", "Fair", "Cloudy", "Rain", "Light Rain", "Fog",
                           "Snow", "Thunderstorm", "Overcast", "Haze"]
    weather_probs = [0.20, 0.22, 0.18, 0.12, 0.08, 0.05, 0.04, 0.04, 0.05, 0.02]

    severity = rng.choice([1, 2, 3, 4], size=NUM_RECORDS, p=[0.06, 0.68, 0.22, 0.04])

    hours = rng.choice(range(24), size=NUM_RECORDS, p=weighted_hour_distribution())

    start_date = datetime(2022, 1, 1)
    day_offset = rng.integers(0, 730, NUM_RECORDS)
    minute_offset = rng.integers(0, 60, NUM_RECORDS)
    start_times = [
        start_date + timedelta(days=int(d), hours=int(h), minutes=int(m))
        for d, h, m in zip(day_offset, hours, minute_offset)
    ]

    weather = rng.choice(weather_conditions, size=NUM_RECORDS, p=weather_probs)
    temperature = np.clip(rng.normal(65, 18, NUM_RECORDS), -10, 110).round(1)
    humidity = np.clip(rng.normal(60, 20, NUM_RECORDS), 5, 100).round(1)

    visibility = np.clip(rng.normal(9, 2.5, NUM_RECORDS), 0.1, 10).round(1)
    low_vis_mask = np.isin(weather, ["Fog", "Snow", "Thunderstorm"])
    visibility = np.where(
        low_vis_mask,
        np.clip(visibility - rng.uniform(3, 7, NUM_RECORDS), 0.1, 10).round(1),
        visibility,
    )

    wind_speed = np.clip(rng.exponential(8, NUM_RECORDS), 0, 60).round(1)
    rain_mask = np.isin(weather, ["Rain", "Light Rain", "Thunderstorm", "Snow"])
    precipitation = np.where(
        rain_mask,
        np.clip(rng.exponential(0.15, NUM_RECORDS), 0, 3).round(2),
        0.0,
    )

    # Road / POI flags (booleans, matching the real dataset's columns)
    crossing = rng.random(NUM_RECORDS) < 0.15
    junction = rng.random(NUM_RECORDS) < 0.12
    traffic_signal = rng.random(NUM_RECORDS) < 0.22
    station = rng.random(NUM_RECORDS) < 0.03
    stop = rng.random(NUM_RECORDS) < 0.05
    bump = rng.random(NUM_RECORDS) < 0.01

    sunrise_sunset = np.where((hours >= 7) & (hours <= 18), "Day", "Night")

    rows = []
    for i in range(NUM_RECORDS):
        city, state, base_lat, base_lng, _ = city_lookup[city_pick[i]]
        lat = base_lat + rng.normal(0, 0.15)
        lng = base_lng + rng.normal(0, 0.15)
        rows.append((
            f"A-{100000 + i}", severity[i], start_times[i], city, state,
            round(lat, 5), round(lng, 5),
            temperature[i], humidity[i], visibility[i], wind_speed[i],
            precipitation[i], weather[i],
            crossing[i], junction[i], traffic_signal[i], station[i], stop[i], bump[i],
            sunrise_sunset[i],
        ))

    columns = [
        "ID", "Severity", "Start_Time", "City", "State", "Start_Lat", "Start_Lng",
        "Temperature(F)", "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)",
        "Precipitation(in)", "Weather_Condition",
        "Crossing", "Junction", "Traffic_Signal", "Station", "Stop", "Bump",
        "Sunrise_Sunset",
    ]
    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    accidents_df = build_dataframe()
    accidents_df.to_csv("us_accidents.csv", index=False)

    print("Saved us_accidents.csv:", accidents_df.shape)
    print("\nSeverity distribution:")
    print(accidents_df["Severity"].value_counts(normalize=True).mul(100).round(1))
