"""Sensitivity check for the look-ahead in the active-station rule (D17, D33).

D17 marks a station active on day d if it had a pickup within d ± 3 days. The "+3" part uses the
future: just before a station starts (new, or back from winter), days are marked active because of
pickups that have not happened yet. Their rows exist, and the lag features of the next days read
0 instead of missing, which hints that the station is about to start.

A row (station, d) can be affected only if the station is active on d but had no pickup on
d-3..d-1 (a lag day j <= d-1 can be active "from the future" only when its pickups fall on d or
later, which makes d itself such a row). This script flags those rows and recomputes the test
comparison without them. Uses saved predictions only; nothing is refitted.

Usage:  uv run python -m src.leak_check
Output: results/leak_check.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS
from src.evaluate import BASE_NAMES, MODEL_NAMES, load, model_preds
from src.metrics import mae, poisson_deviance

WINDOW = 3


def lookahead_rows(has_trip: np.ndarray, active: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """[stations, days] True where a station is active but had no pickup in the previous `window` days."""
    past = np.zeros_like(has_trip, dtype=bool)
    for k in range(1, window + 1):
        past[:, k:] |= has_trip[:, :-k]
    return active & ~past


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    g = np.load(PROCESSED / "grid.npz", allow_pickle=True)
    has_trip = g["Y"].sum(axis=2) > 0
    flag = lookahead_rows(has_trip, g["active"])
    day_idx = {pd.Timestamp(d): i for i, d in enumerate(pd.to_datetime(g["days"]))}

    ev, _ = load("test")
    di = pd.to_datetime(ev["date"]).map(day_idx).to_numpy()
    e = flag[ev["station"].to_numpy(), di]
    y = ev["y"].to_numpy()
    keep = ~e

    preds = {name: ev[k].to_numpy() for k, name in BASE_NAMES.items()}
    preds.update({MODEL_NAMES[m]: np.mean(p, axis=0) for m, p in model_preds("test").items()})
    base = preds[BASE_NAMES["hist_mean"]]

    lines = ["# Look-ahead in the active-station rule: sensitivity check (D33)", "",
             f"All modeled station-days: {int(g['active'].sum()):,}; flagged (active, but no pickup in the "
             f"previous {WINDOW} days): {int(flag.sum()):,} ({flag.sum() / g['active'].sum():.2%}).", "",
             f"Test period: {e.sum():,} of {len(y):,} station-hours flagged ({e.mean():.2%}), holding "
             f"{y[e].sum():,.0f} of {y.sum():,.0f} pickups ({y[e].sum() / y.sum():.3%}).", "",
             "Predictions of seeded models are the mean over seeds, so MAE values differ slightly from the "
             "per-seed averages reported in the main results.", "",
             "| Method | MAE, all rows | MAE, flagged rows removed | MAE, flagged rows only | Deviance, flagged removed |",
             "|---|---:|---:|---:|---:|"]
    for name, p in preds.items():
        lines.append(f"| {name} | {mae(y, p):.4f} | {mae(y[keep], p[keep]):.4f} | {mae(y[e], p[e]):.4f} "
                     f"| {poisson_deviance(y[keep], p[keep]):.4f} |")
    lg = preds["LightGBM"]
    gain_all = 1 - mae(y, lg) / mae(y, base)
    gain_keep = 1 - mae(y[keep], lg[keep]) / mae(y[keep], base[keep])
    lines += ["", f"LightGBM MAE reduction vs the station × hour × weekday average: {gain_all:.2%} on all rows, "
              f"{gain_keep:.2%} with flagged rows removed.", ""]
    (RESULTS / "leak_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
