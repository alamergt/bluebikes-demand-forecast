"""Step 2b: hourly pickups + features -> modeling dataset (one row per active station-hour).

Usage:  uv run python -m src.build_dataset
Day-ahead rule: every feature for day D uses only data up to midnight before D.

Outputs (data/processed/):
  grid.npz          dense arrays Y[station, day, hour] (pickups), active[station, day], valid[day, hour], days
  stations.parquet  station index, id, name, lat, lon, capacity, cap_missing, n_nearby_500m
  dataset.parquet   one row per active station-hour from START to END, with features
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.calendar_data import day_calendar
from src.config import END, PROCESSED, RAW, START, STATIONS_RAW, TZ, WEATHER_RAW, WEATHER_VARS

MERGE_IDS = {"B32066": "B32060"}  # same station name, 9 trips; treated as the same station (D18)
ACTIVE_WINDOW = 3                 # station active on day d if any pickup within d±3 days (D17)
NEARBY_M = 500


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def build_stations() -> pd.DataFrame:
    s = pd.read_parquet(PROCESSED / "stations_from_trips.parquet")
    s["station_id"] = s["station_id"].replace(MERGE_IDS)
    s = s.groupby("station_id").agg(name=("name", "first"), lat=("lat", "median"),
                                    lon=("lon", "median"), trips=("trips", "sum")).reset_index()
    gbfs = pd.DataFrame(json.loads((STATIONS_RAW / "station_information.json").read_text())
                        ["data"]["stations"])[["short_name", "capacity"]]
    s = s.merge(gbfs.rename(columns={"short_name": "station_id"}), on="station_id", how="left")
    s["cap_missing"] = s["capacity"].isna().astype("int8")
    s["capacity"] = s["capacity"].fillna(s["capacity"].median()).astype("float32")
    d = haversine_m(s.lat.values[:, None], s.lon.values[:, None],
                    s.lat.values[None, :], s.lon.values[None, :])
    s["n_nearby_500m"] = ((d < NEARBY_M).sum(axis=1) - 1).astype("int16")
    s = s.sort_values("station_id").reset_index(drop=True)
    s.insert(0, "station", np.arange(len(s), dtype="int16"))
    return s


def local_hourly(times_utc: list[str], values: dict[str, list]) -> pd.DataFrame:
    """UTC hourly series -> local naive (date, hour); the repeated autumn hour is averaged."""
    t = pd.to_datetime(times_utc).tz_localize("UTC").tz_convert(TZ).tz_localize(None)
    df = pd.DataFrame(values, index=t).astype("float32")
    return df.groupby(df.index).mean()


def load_weather(days: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    out = {}
    fc = json.loads((WEATHER_RAW / "forecast_previous_day1.json").read_text())["hourly"]
    obs = json.loads((WEATHER_RAW / "observed.json").read_text())["hourly"]
    fc_df = local_hourly(fc["time"], {v: fc[f"{v}_previous_day1"] for v in WEATHER_VARS})
    obs_df = local_hourly(obs["time"], {v: obs[v] for v in WEATHER_VARS})
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
    for prefix, df in (("fc", fc_df), ("obs", obs_df)):
        df = df.reindex(idx)
        for v in WEATHER_VARS:
            out[f"{prefix}_{v}"] = df[v].to_numpy().reshape(len(days), 24)
    return out


def shift_days(a: np.ndarray, k: int) -> np.ndarray:
    """out[:, d] = a[:, d - k] along axis 1 (NaN where unavailable)."""
    out = np.full_like(a, np.nan)
    out[:, k:] = a[:, :-k]
    return out


def main() -> int:
    stations = build_stations()
    sid = dict(zip(stations.station_id, stations.station))
    S = len(stations)

    p = pd.read_parquet(PROCESSED / "pickups.parquet")
    p["station_id"] = p["station_id"].replace(MERGE_IDS)
    p = p.groupby(["station_id", "hour"], as_index=False)["pickups"].sum()
    days = pd.date_range(p["hour"].min().normalize(), END.normalize(), freq="D")
    D = len(days)

    Y = np.zeros((S, D, 24), dtype="float32")
    s_idx = p["station_id"].map(sid).to_numpy()
    d_idx = ((p["hour"].dt.normalize() - days[0]).dt.days).to_numpy()
    h_idx = p["hour"].dt.hour.to_numpy()
    np.add.at(Y, (s_idx, d_idx, h_idx), p["pickups"].to_numpy())

    # Hours that exist on the local clock (the spring-forward 02:00 hour does not).
    valid = np.ones((D, 24), dtype=bool)
    for i, d in enumerate(days):
        for h in range(24):
            try:
                pd.Timestamp(d + pd.Timedelta(hours=h)).tz_localize(TZ, nonexistent="raise",
                                                                     ambiguous=True)
            except Exception:
                valid[i, h] = False

    has_trip = Y.sum(axis=2) > 0                                    # [S, D]
    k = ACTIVE_WINDOW
    padded = np.pad(has_trip, ((0, 0), (k, k)))
    active = np.zeros_like(has_trip)
    for off in range(2 * k + 1):
        active |= padded[:, off:off + D]

    cell_ok = active[:, :, None] & valid[None, :, :]
    Yn = np.where(cell_ok, Y, np.nan).astype("float32")             # NaN = station not active
    np.savez_compressed(PROCESSED / "grid.npz", Y=Y, active=active, valid=valid,
                        days=days.values.astype("datetime64[D]"))

    # ---------- day-ahead features (all strictly from days before D) ----------
    def lag_mean(a: np.ndarray, lags) -> np.ndarray:
        """Mean over the given day lags, ignoring inactive (NaN) days; memory-light running sum."""
        tot = np.zeros_like(a)
        cnt = np.zeros(a.shape, dtype="int8")
        for j in lags:
            sh = shift_days(a, j)
            ok = ~np.isnan(sh)
            tot[ok] += sh[ok]
            cnt += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, tot / cnt, np.nan).astype("float32")

    feats: dict[str, np.ndarray] = {}
    feats["lag24"] = shift_days(Yn, 1)                     # same hour yesterday
    feats["lag168"] = shift_days(Yn, 7)                    # same hour last week
    feats["avg4w"] = lag_mean(Yn, (7, 14, 21, 28))         # same hour, same weekday, last 4 weeks
    feats["hour_mean28"] = lag_mean(Yn, range(1, 29))      # same hour, all days, last 28 days
    daily = np.where(active, np.nansum(Yn, axis=2), np.nan).astype("float32")   # [S, D]
    day_lag1 = shift_days(daily, 1)
    day_mean7 = lag_mean(daily, range(1, 8))
    with np.errstate(all="ignore"):
        sys_daily = np.nansum(daily, axis=0)                              # [D]
        sys_lag1 = np.concatenate([[np.nan], sys_daily[:-1]])
        sys_mean7 = pd.Series(sys_daily).shift(1).rolling(7).mean().to_numpy()

    # ---------- rows, written in station batches to keep memory low ----------
    start_d = (START.normalize() - days[0]).days
    mask = cell_ok.copy()
    mask[:, :start_d, :] = False
    del Yn, cell_ok
    print(f"rows: {int(mask.sum()):,}  stations: {S}  days: {D}")

    cal = day_calendar(days)
    weather = load_weather(days)
    fc_precip_day = np.nansum(weather["fc_precipitation"], axis=1)
    obs_precip_day = np.nansum(weather["obs_precipitation"], axis=1)

    import pyarrow as pa
    import pyarrow.parquet as pq
    writer = None
    n_rows = n_zero = total = 0
    for lo in range(0, S, 80):
        sub = np.zeros_like(mask)
        sub[lo:lo + 80] = mask[lo:lo + 80]
        s_i, d_i, h_i = np.nonzero(sub)
        del sub
        df = make_rows(s_i, d_i, h_i, days, Y, cal, feats, day_lag1, day_mean7,
                       sys_lag1, sys_mean7, weather, fc_precip_day, obs_precip_day, stations)
        table = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(PROCESSED / "dataset.parquet", table.schema)
        writer.write_table(table)
        n_rows += len(df); n_zero += int((df.y == 0).sum()); total += int(df.y.sum())
    writer.close()
    stations.to_parquet(PROCESSED / "stations.parquet", index=False)
    print(f"written rows: {n_rows:,}; zero share: {n_zero / n_rows:.1%}; "
          f"mean pickups: {total / n_rows:.3f}; total pickups in rows: {total:,}")
    return 0


def make_rows(s_i, d_i, h_i, days, Y, cal, feats, day_lag1, day_mean7, sys_lag1, sys_mean7,
              weather, fc_precip_day, obs_precip_day, stations) -> pd.DataFrame:
    date = days.values[d_i]
    dow = days.day_of_week.values[d_i]
    doy = days.day_of_year.values[d_i]
    df = pd.DataFrame({
        "station": s_i.astype("int16"),
        "date": date,
        "hour": h_i.astype("int8"),
        "y": Y[s_i, d_i, h_i].astype("int16"),
        "dow": dow.astype("int8"),
        "weekend": (dow >= 5).astype("int8"),
        "month": days.month.values[d_i].astype("int8"),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25).astype("float32"),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25).astype("float32"),
        "holiday": cal["holiday"].values[d_i].astype("int8"),
        "mit_term": cal["mit_term"].values[d_i].astype("int8"),
        "harvard_term": cal["harvard_term"].values[d_i].astype("int8"),
    })
    for name, arr in feats.items():
        df[name] = arr[s_i, d_i, h_i].astype("float32")
    df["day_lag1"] = day_lag1[s_i, d_i].astype("float32")
    df["day_mean7"] = day_mean7[s_i, d_i].astype("float32")
    df["sys_lag1"] = sys_lag1[d_i].astype("float32")
    df["sys_mean7"] = sys_mean7[d_i].astype("float32")
    for name, arr in weather.items():
        df[name] = arr[d_i, h_i].astype("float32")
    df["fc_precip_day"] = fc_precip_day[d_i].astype("float32")
    df["obs_precip_day"] = obs_precip_day[d_i].astype("float32")
    for c in ("lat", "lon", "capacity"):
        df[c] = stations[c].values[s_i].astype("float32")
    df["cap_missing"] = stations["cap_missing"].values[s_i].astype("int8")
    df["n_nearby_500m"] = stations["n_nearby_500m"].values[s_i].astype("int16")

    # data checks (garbage in, garbage out)
    assert (df["y"] >= 0).all(), "negative pickups"
    assert not df.duplicated(["station", "date", "hour"]).any(), "duplicate station-hours"
    wcols = [c for c in df.columns if c.startswith("fc_")]
    assert df[wcols].notna().all().all(), "missing forecast weather in modeled hours"
    return df


if __name__ == "__main__":
    sys.exit(main())
