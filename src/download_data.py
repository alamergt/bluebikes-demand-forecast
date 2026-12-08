"""Step 1: download raw data (trips, station info, weather).

Usage:  uv run python -m src.download_data [--live-stations]
Files already downloaded with the right size are skipped, so the script can be rerun safely.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

from src.config import (LAT, LON, STATIONS_RAW, TRIPS_RAW, WEATHER_RAW,
                        WEATHER_VARS, months)

BUCKET = "https://s3.amazonaws.com/hubway-data/"
GBFS_STATIONS = "https://gbfs.bluebikes.com/gbfs/en/station_information.json"
PREVIOUS_RUNS = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"


def get(url: str, *, params: dict | None = None, stream: bool = False,
        retries: int = 4, timeout: int = 120) -> requests.Response:
    """GET with retries and exponential backoff; raises after the last attempt."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, stream=stream, timeout=timeout)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries - 1:
                raise
            wait = 5 * 2 ** attempt
            print(f"  retry {attempt + 1} after error: {e} (waiting {wait}s)")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_bucket() -> dict[str, int]:
    """Map of trip-file key -> size for all Bluebikes monthly files (paginated listing)."""
    files: dict[str, int] = {}
    token = None
    while True:
        params = {"list-type": "2"}
        if token:
            params["continuation-token"] = token
        xml = get(BUCKET, params=params).text
        for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", xml):
            if "bluebikes-tripdata" in key:
                files[key] = int(size)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return files
        token = m.group(1)


def find_month_file(files: dict[str, int], yyyymm: str) -> str:
    """The bucket uses inconsistent names (.zip, .csv.zip, plain .csv); pick the one for this month."""
    candidates = [k for k in files if k.startswith(f"{yyyymm}-bluebikes-tripdata")]
    if not candidates:
        raise FileNotFoundError(f"No trip file for {yyyymm} in the bucket")
    # Prefer a zip if both exist (smaller download, same content).
    candidates.sort(key=lambda k: (not k.endswith(".zip"), k))
    return candidates[0]


def download_trips() -> None:
    TRIPS_RAW.mkdir(parents=True, exist_ok=True)
    files = list_bucket()
    total = 0
    for ym in months():
        key = find_month_file(files, ym)
        dest = TRIPS_RAW / key
        size = files[key]
        total += size
        if dest.exists() and dest.stat().st_size == size:
            print(f"  {key}: already downloaded")
            continue
        print(f"  {key}: downloading {size / 1e6:.0f} MB")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with get(BUCKET + key, stream=True) as r, open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        if tmp.stat().st_size != size:
            tmp.unlink()
            raise IOError(f"{key}: size mismatch after download")
        tmp.replace(dest)
    print(f"Trips: {len(months())} monthly files, {total / 1e6:.0f} MB")


SNAPSHOT = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "station_information_2026-12-06.json"


def download_stations(live: bool = False) -> None:
    """Station feed. By default uses the committed snapshot taken on 2026-12-06 (the one the
    published results were built with), so reruns reproduce the same station features.
    With --live-stations, fetches today's feed instead (results may then differ slightly)."""
    STATIONS_RAW.mkdir(parents=True, exist_ok=True)
    if live:
        data = get(GBFS_STATIONS).json()
        source = "the live feed"
    else:
        data = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        source = f"snapshot {SNAPSHOT.name}"
    (STATIONS_RAW / "station_information.json").write_text(json.dumps(data))
    print(f"Stations: {len(data['data']['stations'])} from {source}")


def download_weather() -> None:
    """Day-ahead forecasts (issued the day before) and observed weather, hourly, in UTC."""
    WEATHER_RAW.mkdir(parents=True, exist_ok=True)
    start, end = "2024-01-01", "2026-11-01"
    common = {"latitude": LAT, "longitude": LON, "start_date": start,
              "end_date": end, "timezone": "GMT"}
    fc = get(PREVIOUS_RUNS, params={**common, "hourly": ",".join(
        f"{v}_previous_day1" for v in WEATHER_VARS)}).json()
    (WEATHER_RAW / "forecast_previous_day1.json").write_text(json.dumps(fc))
    obs = get(ARCHIVE, params={**common, "hourly": ",".join(WEATHER_VARS)}).json()
    (WEATHER_RAW / "observed.json").write_text(json.dumps(obs))
    print(f"Weather: {len(fc['hourly']['time'])} forecast hours, "
          f"{len(obs['hourly']['time'])} observed hours")


def main() -> int:
    print("Downloading trips"); download_trips()
    print("Downloading stations"); download_stations(live="--live-stations" in sys.argv)
    print("Downloading weather"); download_weather()
    return 0


if __name__ == "__main__":
    sys.exit(main())
