"""Non-AI baselines.

(a) last_week: same station, same hour, 7 days earlier.
(b) hist_mean: station x hour x day-of-week mean over the fitting period (zeros included).
(c) recent_4w: same station, hour and weekday, averaged over the 4 weeks before the target day
    (added after the test-period Check 4 showed (b) is season-blind; see DECISIONS.md D27).
Stations with no history in the fitting period use the nearest station that has history.
If last week's value is missing (station not active then), last_week falls back to hist_mean.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.build_dataset import haversine_m


def nearest_with_history(stations: pd.DataFrame, has_history: np.ndarray) -> np.ndarray:
    """For each station index, the index of the nearest station that has history (itself if it does)."""
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    cand = np.flatnonzero(has_history)
    if len(cand) == 0:
        raise ValueError("no station has history in the fitting period")
    d = haversine_m(lat[:, None], lon[:, None], lat[cand][None, :], lon[cand][None, :])
    out = cand[d.argmin(axis=1)]
    out[has_history] = np.flatnonzero(has_history)
    return out


def fit_hist_mean(fit: pd.DataFrame, n_stations: int) -> np.ndarray:
    """Table M[station, dow, hour] of mean pickups over the fitting rows (NaN where no rows)."""
    tot = np.zeros((n_stations, 7, 24))
    cnt = np.zeros((n_stations, 7, 24))
    s, w, h = fit["station"].to_numpy(), fit["dow"].to_numpy(), fit["hour"].to_numpy()
    np.add.at(tot, (s, w, h), fit["y"].to_numpy())
    np.add.at(cnt, (s, w, h), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def predict(df: pd.DataFrame, fit_mask: np.ndarray, stations: pd.DataFrame) -> dict[str, np.ndarray]:
    """Baseline predictions for all rows of df, with the mean table fitted on df[fit_mask] only."""
    S = len(stations)
    M = fit_hist_mean(df.loc[fit_mask, ["station", "dow", "hour", "y"]], S)
    has_hist = ~np.isnan(M).all(axis=(1, 2))
    near = nearest_with_history(stations, has_hist)
    s = near[df["station"].to_numpy()]
    w, h = df["dow"].to_numpy(), df["hour"].to_numpy()
    hist = M[s, w, h]
    # A cell can be empty even for a station with history (e.g. seasonal station, rare hour):
    # fall back to that station's hour mean over all weekdays, then to 0.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows = stations without history
        hour_mean = np.nanmean(M, axis=1)  # [S, 24]
    hist = np.where(np.isnan(hist), hour_mean[s, h], hist)
    hist = np.nan_to_num(hist, nan=0.0)
    last = df["lag168"].to_numpy(dtype="float64")
    last = np.where(np.isnan(last), hist, last)
    out = {"last_week": last, "hist_mean": hist}
    if "avg4w" in df:
        # (c) recent_4w: same station/hour/weekday over the last 4 weeks (added after Check 4, D27)
        r4 = df["avg4w"].to_numpy(dtype="float64")
        out["recent_4w"] = np.where(np.isnan(r4), hist, r4)
    return {**out, "station_used": s,
            "new_station": ~has_hist[df["station"].to_numpy()]}
