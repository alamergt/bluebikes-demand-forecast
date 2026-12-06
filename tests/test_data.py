"""Unit tests: raw-file handling, cleaning, calendars, daylight saving."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import aggregate_trips as agg
from src.build_dataset import haversine_m, shift_days
from src.calendar_data import day_calendar
from src.download_data import find_month_file

HEADER = ",".join(agg.EXPECTED_HEADER)


def trip_row(start, end, station="A1"):
    return f"x,classic_bike,{start},{end},Name,{station},End,B1,42.3,-71.1,42.3,-71.1,member"


def test_find_month_file_handles_inconsistent_names():
    files = {"202510-bluebikes-tripdata.zip": 1, "202511-bluebikes-tripdata.csv.zip": 1,
             "202609-bluebikes-tripdata.csv": 1}
    assert find_month_file(files, "202510") == "202510-bluebikes-tripdata.zip"
    assert find_month_file(files, "202511") == "202511-bluebikes-tripdata.csv.zip"
    assert find_month_file(files, "202609") == "202609-bluebikes-tripdata.csv"
    with pytest.raises(FileNotFoundError):
        find_month_file(files, "202612")


def test_read_month_zip_and_csv(tmp_path):
    body = HEADER + "\n" + trip_row("2026-09-01 08:00:00", "2026-09-01 08:10:00") + "\n"
    z = tmp_path / "202609-bluebikes-tripdata.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("202609-bluebikes-tripdata.csv", body)
    c = tmp_path / "202609-bluebikes-tripdata.csv"
    c.write_text(body)
    assert len(agg.read_month(z)) == 1
    assert len(agg.read_month(c)) == 1


def test_read_month_rejects_unexpected_columns(tmp_path):
    c = tmp_path / "bad.csv"
    c.write_text("a,b,started_at,ended_at,start_station_id,start_station_name,start_lat,start_lng\n")
    with pytest.raises(ValueError):
        agg.read_month(c)


def test_read_month_rejects_zip_with_several_csvs(tmp_path):
    z = tmp_path / "x.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.csv", HEADER + "\n")
        f.writestr("b.csv", HEADER + "\n")
    with pytest.raises(ValueError):
        agg.read_month(z)


def test_clean_removes_bad_trips_and_counts_reasons():
    rows = [
        trip_row("2026-09-01 08:00:00", "2026-09-01 08:10:00"),          # kept
        trip_row("2026-09-01 08:00:00", "2026-09-01 08:00:30"),          # < 1 min
        trip_row("2026-09-01 08:00:00", "2026-09-03 08:00:00"),          # > 24 h
        trip_row("2026-09-01 08:00:00", "2026-09-01 08:10:00", ""),      # no station
        trip_row("not-a-date", "2026-09-01 08:10:00"),                    # bad timestamp
    ]
    df = pd.read_csv(io.StringIO(HEADER + "\n" + "\n".join(rows)), usecols=agg.USECOLS,
                     dtype={"start_station_id": "string", "start_station_name": "string"})
    out, rep = agg.clean(df)
    assert len(out) == 1
    assert rep == {"rows": 5, "bad_timestamp": 1, "no_start_station": 1, "under_1_min": 1,
                   "over_24_h": 1, "kept": 1}


def test_shift_days_never_looks_forward():
    a = np.arange(10, dtype="float32").reshape(1, 10, 1)
    out = shift_days(a, 3)
    assert np.isnan(out[0, :3, 0]).all()
    assert (out[0, 3:, 0] == a[0, :7, 0]).all()


def test_haversine_known_distance():
    # ~1 degree of latitude is ~111 km
    assert abs(haversine_m(42.0, -71.0, 43.0, -71.0) - 111_195) < 200


def test_calendar_flags():
    days = pd.DatetimeIndex(["2026-09-01", "2026-09-02", "2026-09-07", "2026-09-09", "2026-07-15"])
    cal = day_calendar(days)
    assert not cal.loc["2026-09-01", "harvard_term"] and cal.loc["2026-09-02", "harvard_term"]
    assert not cal.loc["2026-09-07", "mit_term"] and cal.loc["2026-09-09", "mit_term"]
    assert cal.loc["2026-09-07", "holiday"]          # Labor Day
    assert not cal.loc["2026-07-15"].any()


def test_spring_forward_hour_does_not_exist():
    with pytest.raises(Exception):
        pd.Timestamp("2026-03-08 02:30").tz_localize("America/New_York", nonexistent="raise")
