"""Data for the webpage's historical forecast explorer (D36).

Writes, from saved test-period predictions only (nothing is refitted):
  docs/data/explorer/stations.json      [[id, name, lat, lon], ...] for stations in the test period
  docs/data/explorer/days.json          list of test dates
  docs/data/explorer/<date>.json        {"s": [station ids], "y": [...], "m": [...], "b": [...]}
      y = actual pickups, 24 per station (flat, station-major)
      m = LightGBM prediction (mean of 3 seeds) x 10, rounded
      b = station x hour x weekday average baseline x 10, rounded
      -1 marks an hour with no row (station not active that day)

Usage:  uv run python -m src.explorer_data
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.config import PROCESSED, ROOT
from src.evaluate import load, model_preds

OUT = ROOT / "docs" / "data" / "explorer"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ev, _ = load("test")
    ev["m"] = np.mean(model_preds("test")["lightgbm"], axis=0)
    ev["date"] = pd.to_datetime(ev["date"]).dt.strftime("%Y-%m-%d")
    st = pd.read_parquet(PROCESSED / "stations.parquet")
    used = np.sort(ev["station"].unique())
    OUT.mkdir(parents=True, exist_ok=True)
    stations = [[int(i), str(st.loc[i, "name"]), round(float(st.loc[i, "lat"]), 5), round(float(st.loc[i, "lon"]), 5)]
                for i in used]
    (OUT / "stations.json").write_text(json.dumps(stations, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    days = sorted(ev["date"].unique())
    (OUT / "days.json").write_text(json.dumps(days), encoding="utf-8")
    total = 0
    for d, g in ev.groupby("date"):
        ids = np.sort(g["station"].unique())
        pos = {s: k for k, s in enumerate(ids)}
        y = np.full((len(ids), 24), -1, dtype=int)
        m = np.full((len(ids), 24), -1, dtype=int)
        b = np.full((len(ids), 24), -1, dtype=int)
        r = g["station"].map(pos).to_numpy()
        h = g["hour"].to_numpy()
        y[r, h] = g["y"].to_numpy()
        m[r, h] = np.rint(g["m"].to_numpy() * 10)
        b[r, h] = np.rint(g["hist_mean"].to_numpy() * 10)
        txt = json.dumps({"s": ids.tolist(), "y": y.ravel().tolist(), "m": m.ravel().tolist(),
                          "b": b.ravel().tolist()}, separators=(",", ":"))
        (OUT / f"{d}.json").write_text(txt, encoding="utf-8")
        total += len(txt)
    print(f"{len(days)} days, {len(stations)} stations, {total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
