"""Unit tests: baselines (training-only, zeros counted, new-station fallback) and metrics."""
import numpy as np
import pandas as pd
import pytest

from src.baselines import fit_hist_mean, nearest_with_history, predict
from src.metrics import bootstrap_diff, groups, mae, poisson_deviance, r2_vs, top_k_hit_rate


def toy():
    """Two stations, Tuesdays at 08:00; station 1 only appears in the evaluation period."""
    dates = pd.to_datetime(["2026-06-02", "2026-06-09", "2026-06-16", "2026-07-07", "2026-07-07"])
    df = pd.DataFrame({"station": [0, 0, 0, 0, 1], "date": dates, "hour": 8, "dow": 1,
                       "weekend": 0, "y": [4, 0, 2, 100, 7],
                       "lag168": [np.nan, 4, 0, 2, np.nan]})
    stations = pd.DataFrame({"lat": [42.36, 42.37], "lon": [-71.09, -71.10]})
    fit = (df.date < "2026-07-01").to_numpy()
    return df, stations, fit


def test_hist_mean_uses_fit_rows_only_and_counts_zeros():
    df, stations, fit = toy()
    M = fit_hist_mean(df.loc[fit], 2)
    assert M[0, 1, 8] == pytest.approx(2.0)          # (4 + 0 + 2) / 3, the zero counts, 100 ignored
    assert np.isnan(M[1]).all()


def test_new_station_falls_back_to_nearest_with_history():
    df, stations, fit = toy()
    p = predict(df, fit, stations)
    assert p["new_station"].tolist() == [False, False, False, False, True]
    assert p["hist_mean"][4] == pytest.approx(2.0)   # station 1 borrows station 0's mean
    assert p["last_week"][3] == 2                    # copies last week
    assert p["last_week"][4] == pytest.approx(2.0)   # no last week -> falls back to the mean


def test_nearest_with_history_requires_some_history():
    stations = pd.DataFrame({"lat": [42.0], "lon": [-71.0]})
    with pytest.raises(ValueError):
        nearest_with_history(stations, np.array([False]))


def test_metrics_values():
    y = np.array([0, 2, 4.0])
    p = np.array([0, 2, 4.0])
    assert mae(y, p) == 0
    assert poisson_deviance(y, p) == pytest.approx(0, abs=0.03)   # floor 0.01 on the zero prediction
    assert mae(y, np.zeros(3)) == 2
    assert r2_vs(y, p, np.full(3, 2.0)) == 1.0
    assert r2_vs(y, np.full(3, 2.0), np.full(3, 2.0)) == 0.0


def test_top_k_hit_rate():
    dates = np.repeat(pd.to_datetime(["2026-07-01", "2026-07-02"]), 4)
    y = np.array([5, 4, 1, 0, 9, 8, 0, 1])
    perfect = top_k_hit_rate(dates, y, y.astype(float), k=2)
    reversed_ = top_k_hit_rate(dates, y, -y.astype(float), k=2)
    assert perfect == 1.0 and reversed_ == 0.0


def test_bootstrap_ci_contains_point_and_detects_clear_gain():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.date_range("2026-07-01", periods=30), 50)
    y = rng.poisson(3, size=len(dates)).astype(float)
    good, bad = y + rng.normal(0, 0.5, len(y)), y + rng.normal(0, 2, len(y))
    point, lo, hi = bootstrap_diff(dates, y, good, bad, n_boot=300)
    assert lo <= point <= hi and hi < 0


def test_groups_defined_from_fit_rows_only():
    df, stations, fit = toy()
    g = groups(df, df.loc[fit])
    assert g["new_stations"].tolist() == [False, False, False, False, True]
    assert g["peak"].all()    # weekday 08:00


def test_busy_hour_confusion():
    from src.busy_hours import confusion
    y = np.array([0, 6, 7, 1, 5])
    p = np.array([5.5, 6.0, 1.0, 0.0, np.nan])   # FP, TP, FN, TN, FN (missing prediction = quiet)
    r = confusion(y, p)
    assert (r["TP"], r["FP"], r["FN"], r["TN"]) == (1, 1, 2, 1)
    assert r["precision"] == pytest.approx(0.5)
    assert r["recall"] == pytest.approx(1 / 3)
    assert r["accuracy"] == pytest.approx(0.4)
