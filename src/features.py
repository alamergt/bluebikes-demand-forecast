"""Step 4a: feature matrix on disk (memory-mapped), rows sorted by date.

Usage:  uv run python -m src.features
Outputs (data/processed/):
  X.npy        float32 [rows, len(FEATURES)]   day-ahead features (forecast weather)
  X_obs.npy    float32 [rows, len(WEATHER)]    observed weather, same rows (for the "perfect forecast" run)
  meta.parquet station, date, hour, y, weekend, dow (same row order)
  splits.json  row ranges of train / validation / test
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.config import PROCESSED, TEST_START, VAL_START

STATION = "station"
CALENDAR = ["hour", "dow", "weekend", "month", "doy_sin", "doy_cos", "holiday",
            "mit_term", "harvard_term"]
LAGS = ["lag24", "lag168", "avg4w", "hour_mean28", "day_lag1", "day_mean7",
        "sys_lag1", "sys_mean7"]
WEATHER = ["temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover",
           "precip_day"]
STATION_FEATS = ["lat", "lon", "capacity", "cap_missing", "n_nearby_500m"]
FEATURES = [STATION] + CALENDAR + LAGS + [f"fc_{w}" for w in WEATHER] + STATION_FEATS
WEATHER_COLS = [FEATURES.index(f"fc_{w}") for w in WEATHER]


def load_matrix(name: str = "X") -> np.ndarray:
    return np.load(PROCESSED / f"{name}.npy", mmap_mode="r")


def load_splits() -> dict[str, tuple[int, int]]:
    return {k: tuple(v) for k, v in json.loads((PROCESSED / "splits.json").read_text()).items()}


def main() -> int:
    src = PROCESSED / "dataset.parquet"
    meta = pd.read_parquet(src, columns=["station", "date", "hour", "y", "weekend", "dow"])
    order = np.lexsort((meta["hour"].to_numpy(), meta["station"].to_numpy(),
                        meta["date"].to_numpy()))
    meta = meta.iloc[order].reset_index(drop=True)
    n = len(meta)

    X = np.lib.format.open_memmap(PROCESSED / "X.npy", mode="w+", dtype="float32",
                                  shape=(n, len(FEATURES)))
    for j, c in enumerate(FEATURES):
        X[:, j] = pd.read_parquet(src, columns=[c])[c].to_numpy(dtype="float32")[order]
    X.flush()
    Xo = np.lib.format.open_memmap(PROCESSED / "X_obs.npy", mode="w+", dtype="float32",
                                   shape=(n, len(WEATHER)))
    for j, w in enumerate(WEATHER):
        Xo[:, j] = pd.read_parquet(src, columns=[f"obs_{w}"])[f"obs_{w}"].to_numpy(dtype="float32")[order]
    Xo.flush()
    meta.to_parquet(PROCESSED / "meta.parquet", index=False)

    dates = meta["date"].to_numpy()
    v0 = int(np.searchsorted(dates, np.datetime64(VAL_START)))
    t0 = int(np.searchsorted(dates, np.datetime64(TEST_START)))
    splits = {"train": [0, v0], "val": [v0, t0], "test": [t0, n]}
    (PROCESSED / "splits.json").write_text(json.dumps(splits))
    print(f"X: {X.shape}, splits: { {k: v[1] - v[0] for k, v in splits.items()} }")
    print("missing share per feature:")
    for j, c in enumerate(FEATURES):
        miss = float(np.isnan(X[:, j]).mean())
        if miss > 0:
            print(f"  {c}: {miss:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
