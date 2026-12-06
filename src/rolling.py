"""Step 5c: rolling-origin checks (D9), covering winter.

For each month M (Nov 2025 - Jun 2026): baselines and models are fitted ONLY on rows before M
and scored on M. Models use the frozen tuned settings, a 2M-row sample of the pre-M rows (the
same sample size as tuning) and the number of rounds/epochs found in tuning (D25).
The test period (Jul-Oct 2026) is not touched.

Usage:  uv run python -m src.rolling <model|baselines> [--months 2026-01 2026-02]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from src.baselines import predict as baseline_predict
from src.config import PROCESSED, RESULTS, ROLLING_MONTHS
from src.features import FEATURES, load_matrix
from src.metrics import mae, poisson_deviance
from src.models import MODELS

OUT = RESULTS / "rolling"
SAMPLE = 2_000_000


def month_bounds(dates: np.ndarray, month: str) -> tuple[int, int]:
    start = np.datetime64(pd.Timestamp(month + "-01"))
    end = np.datetime64(pd.Timestamp(month + "-01") + pd.offsets.MonthBegin(1))
    return int(np.searchsorted(dates, start)), int(np.searchsorted(dates, end))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baselines"] + list(MODELS))
    ap.add_argument("--months", nargs="*", default=ROLLING_MONTHS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.what}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["month"])
    meta = pd.read_parquet(PROCESSED / "meta.parquet")
    dates = meta["date"].to_numpy()
    y = meta["y"].to_numpy().astype("float32")
    X = load_matrix()
    if a.what == "baselines":
        meta["lag168"] = np.asarray(X[:, FEATURES.index("lag168")])
        meta["avg4w"] = np.asarray(X[:, FEATURES.index("avg4w")])
        stations = pd.read_parquet(PROCESSED / "stations.parquet")
    else:
        frozen = json.loads((RESULTS / "frozen_settings.json").read_text())[a.what]
    for month in a.months:
        if month in set(done["month"].astype(str)):
            print(f"{month}: done"); continue
        m0, m1 = month_bounds(dates, month)
        t0 = time.time()
        if a.what == "baselines":
            fit = np.zeros(len(meta), dtype=bool); fit[:m0] = True
            b = baseline_predict(meta, fit, stations)
            res = [{"month": month, "model": k, "mae": mae(y[m0:m1], b[k][m0:m1]),
                    "deviance": poisson_deviance(y[m0:m1], b[k][m0:m1])}
                   for k in ("hist_mean", "last_week", "recent_4w")]
        else:
            rows = np.sort(np.random.default_rng(0).choice(m0, size=min(m0, SAMPLE), replace=False))
            params = dict(frozen["params"])
            if a.what == "lightgbm":
                params.update(num_boost_round=frozen["tuning_rounds"], early_stopping=0)
            elif a.what == "neural_net":
                params.update(fixed_epochs=frozen["tuning_epochs"])
            m = MODELS[a.what](**params).fit(np.asarray(X[rows]), y[rows], seed=0)
            p = m.predict(np.asarray(X[m0:m1]))
            res = [{"month": month, "model": a.what, "mae": mae(y[m0:m1], p),
                    "deviance": poisson_deviance(y[m0:m1], p)}]
        for r in res:
            r.update(rows=m1 - m0, mean_pickups=float(y[m0:m1].mean()),
                     seconds=round(time.time() - t0, 1))
        done = pd.concat([done, pd.DataFrame(res)], ignore_index=True)
        done.to_csv(path, index=False)
        print(f"{month}: " + ", ".join(f"{r['model']} MAE {r['mae']:.4f}" for r in res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
