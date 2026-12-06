"""Shared paths, dates and constants."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

TRIPS_RAW = RAW / "trips"
WEATHER_RAW = RAW / "weather"
STATIONS_RAW = RAW / "stations"

TZ = "America/New_York"

# Bluebikes monthly trip files to download (inclusive).
FIRST_MONTH = "2024-01"
LAST_MONTH = "2026-10"

# Modeling period: the day-ahead forecast archive is complete from 2024-01-19 12:00,
# so the first full day with forecasts is 2024-01-20.
START = pd.Timestamp("2024-01-20")
TRAIN_END = pd.Timestamp("2026-03-31 23:00")
VAL_START = pd.Timestamp("2026-04-01")
VAL_END = pd.Timestamp("2026-06-30 23:00")
TEST_START = pd.Timestamp("2026-07-01")
END = pd.Timestamp("2026-10-31 23:00")

# Rolling-origin months (each retrained on all data before the month).
ROLLING_MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02",
                  "2026-03", "2026-04", "2026-05", "2026-06"]

# Location used for weather (central Cambridge/Boston).
LAT, LON = 42.36, -71.09
WEATHER_VARS = ["temperature_2m", "precipitation", "snowfall",
                "wind_speed_10m", "cloud_cover"]

SEEDS = [0, 1, 2]


def months(first: str = FIRST_MONTH, last: str = LAST_MONTH) -> list[str]:
    """List of 'YYYYMM' strings from first to last inclusive."""
    return [p.strftime("%Y%m") for p in pd.period_range(first, last, freq="M")]
