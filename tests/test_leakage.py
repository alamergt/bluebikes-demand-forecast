"""Day-ahead leakage tests on the real processed data (skipped if not built yet)."""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED, START

pytestmark = pytest.mark.skipif(not (PROCESSED / "dataset.parquet").exists(),
                                reason="run src.build_dataset first")


@pytest.fixture(scope="module")
def data():
    g = np.load(PROCESSED / "grid.npz")
    df = pd.read_parquet(PROCESSED / "dataset.parquet",
                         columns=["station", "date", "hour", "y", "lag24", "lag168", "avg4w",
                                  "day_lag1", "sys_lag1"])
    sample = df.sample(20_000, random_state=0)
    return g, sample


def test_rows_start_at_first_forecast_day(data):
    _, s = data
    assert s.date.min() >= START


def test_label_matches_grid(data):
    g, s = data
    days = pd.DatetimeIndex(g["days"])
    d = (s.date - days[0]).dt.days.to_numpy()
    assert (g["Y"][s.station, d, s.hour] == s.y).all()


@pytest.mark.parametrize("col,lag_days", [("lag24", 1), ("lag168", 7)])
def test_lags_come_from_earlier_days(data, col, lag_days):
    g, s = data
    days = pd.DatetimeIndex(g["days"])
    d = (s.date - days[0]).dt.days.to_numpy() - lag_days
    expected = g["Y"][s.station, d, s.hour].astype("float32")
    was_active = g["active"][s.station, d] & g["valid"][d, s.hour]
    expected = np.where(was_active, expected, np.nan)
    assert np.allclose(s[col].to_numpy(), expected, equal_nan=True)


def test_day_total_is_yesterday_not_today(data):
    g, s = data
    days = pd.DatetimeIndex(g["days"])
    d = (s.date - days[0]).dt.days.to_numpy()
    yesterday = g["Y"][s.station, d - 1].sum(axis=1)
    today = g["Y"][s.station, d].sum(axis=1)
    ok = ~np.isnan(s.day_lag1.to_numpy())
    assert np.allclose(s.day_lag1.to_numpy()[ok], yesterday[ok])
    assert not np.allclose(s.day_lag1.to_numpy()[ok], today[ok])


def test_system_total_is_yesterday(data):
    g, s = data
    days = pd.DatetimeIndex(g["days"])
    d = (s.date - days[0]).dt.days.to_numpy()
    sys_daily = np.where(g["active"], g["Y"].sum(axis=2), 0).sum(axis=0)
    assert np.allclose(s.sys_lag1.to_numpy(), sys_daily[d - 1])


def test_lookahead_rows_flags_days_active_only_from_the_future():
    from src.leak_check import lookahead_rows
    # one station, 8 days: first pickup on day 5; the d±3 rule marks days 2–7 active
    has = np.array([[False, False, False, False, False, True, False, False]])
    active = np.array([[False, False, True, True, True, True, True, True]])
    flag = lookahead_rows(has, active, window=3)
    # days 2–5 have no pickup in the 3 previous days -> flagged; days 6–7 follow a real pickup
    assert flag.tolist() == [[False, False, True, True, True, True, False, False]]
