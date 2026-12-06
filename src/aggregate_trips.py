"""Step 2a: raw trips -> pickups per station per hour (one month at a time).

Usage:  uv run python -m src.aggregate_trips
Outputs (data/processed/):
  pickups.parquet          station_id, hour (local, naive), pickups
  stations_from_trips.parquet  station_id, name, lat, lon, first_hour, last_hour, trips
  cleaning_report.json     rows read / removed per reason, per month
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

from src.config import PROCESSED, TRIPS_RAW, months

USECOLS = ["started_at", "ended_at", "start_station_id", "start_station_name",
           "start_lat", "start_lng"]
MIN_SECONDS, MAX_SECONDS = 60, 24 * 3600
EXPECTED_HEADER = ["ride_id", "rideable_type", "started_at", "ended_at",
                   "start_station_name", "start_station_id", "end_station_name",
                   "end_station_id", "start_lat", "start_lng", "end_lat",
                   "end_lng", "member_casual"]


def month_path(yyyymm: str) -> Path:
    matches = sorted(TRIPS_RAW.glob(f"{yyyymm}-bluebikes-tripdata*"))
    matches = [m for m in matches if not m.name.endswith(".part")]
    if not matches:
        raise FileNotFoundError(f"Missing trip file for {yyyymm}; run src.download_data")
    return matches[0]


def read_month(path: Path) -> pd.DataFrame:
    """Read one monthly file (zip with one CSV inside, or plain CSV); check the header."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist()
                     if n.endswith(".csv") and not n.startswith("__MACOSX")]
            if len(names) != 1:
                raise ValueError(f"{path.name}: expected 1 CSV inside, found {names}")
            with z.open(names[0]) as f:
                header = pd.read_csv(f, nrows=0).columns.tolist()
            with z.open(names[0]) as f:
                df = pd.read_csv(f, usecols=USECOLS, dtype={"start_station_id": "string",
                                                            "start_station_name": "string"})
    else:
        header = pd.read_csv(path, nrows=0).columns.tolist()
        df = pd.read_csv(path, usecols=USECOLS, dtype={"start_station_id": "string",
                                                       "start_station_name": "string"})
    if header != EXPECTED_HEADER:
        raise ValueError(f"{path.name}: unexpected columns {header}")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Parse times, drop unusable rows; return cleaned frame and counts per reason."""
    report = {"rows": len(df)}
    df["started_at"] = pd.to_datetime(df["started_at"], format="ISO8601", errors="coerce")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="ISO8601", errors="coerce")
    bad_time = df["started_at"].isna() | df["ended_at"].isna()
    no_station = df["start_station_id"].isna() | (df["start_station_id"].str.strip() == "")
    dur = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    too_short = dur < MIN_SECONDS
    too_long = dur > MAX_SECONDS
    report["bad_timestamp"] = int(bad_time.sum())
    report["no_start_station"] = int((no_station & ~bad_time).sum())
    report["under_1_min"] = int((too_short & ~bad_time & ~no_station).sum())
    report["over_24_h"] = int((too_long & ~bad_time & ~no_station).sum())
    keep = ~(bad_time | no_station | too_short | too_long)
    df = df.loc[keep].copy()
    report["kept"] = len(df)
    return df, report


def main() -> int:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    counts, meta, reports = [], [], {}
    for ym in months():
        raw = read_month(month_path(ym))
        df, rep = clean(raw)
        del raw
        # Keep only trips that start in this file's month (files can contain a few spill-over rows).
        in_month = df["started_at"].dt.strftime("%Y%m") == ym
        rep["outside_month"] = int((~in_month).sum())
        df = df.loc[in_month]
        reports[ym] = rep
        df["hour"] = df["started_at"].dt.floor("h")
        counts.append(df.groupby(["start_station_id", "hour"]).size()
                      .rename("pickups").reset_index())
        meta.append(df.groupby("start_station_id").agg(
            name=("start_station_name", "last"), lat=("start_lat", "median"),
            lon=("start_lng", "median"), first_hour=("hour", "min"),
            last_hour=("hour", "max"), trips=("hour", "size")).reset_index())
        print(f"{ym}: {rep['rows']:>8,} rows, {len(df):>8,} kept, "
              f"{df['start_station_id'].nunique()} stations")
        del df

    pickups = pd.concat(counts, ignore_index=True).rename(columns={"start_station_id": "station_id"})
    # A trip spilling into a neighbouring file would be counted twice; re-aggregate to be safe.
    pickups = pickups.groupby(["station_id", "hour"], as_index=False)["pickups"].sum()
    pickups["pickups"] = pickups["pickups"].astype("int16")
    pickups.to_parquet(PROCESSED / "pickups.parquet", index=False)

    m = pd.concat(meta, ignore_index=True).rename(columns={"start_station_id": "station_id"})
    stations = m.sort_values("last_hour").groupby("station_id").agg(
        name=("name", "last"), lat=("lat", "median"), lon=("lon", "median"),
        first_hour=("first_hour", "min"), last_hour=("last_hour", "max"),
        trips=("trips", "sum")).reset_index()
    stations.to_parquet(PROCESSED / "stations_from_trips.parquet", index=False)

    (PROCESSED / "cleaning_report.json").write_text(json.dumps(reports, indent=1))
    tot = {k: sum(r.get(k, 0) for r in reports.values()) for k in next(iter(reports.values()))}
    tot["outside_month"] = sum(r["outside_month"] for r in reports.values())
    print("TOTAL", tot)
    print(f"station-hours with pickups: {len(pickups):,}; stations: {len(stations)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
