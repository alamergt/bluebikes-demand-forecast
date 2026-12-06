"""Learning curve: does LightGBM improve with more training rows? (validation period only)

Frozen LightGBM settings with a fixed 1,513 rounds, trained on random samples of the training
period of increasing size, scored on validation (Apr-Jun 2026).
Usage:  uv run python -m src.learning_curve 500000 1000000 ...
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS
from src.features import load_matrix, load_splits
from src.metrics import mae, poisson_deviance
from src.models import LightGBM


def main() -> int:
    sizes = [int(s) for s in sys.argv[1:]]
    cfg = json.loads((RESULTS / "frozen_settings.json").read_text())["lightgbm"]
    X, sp = load_matrix(), load_splits()
    y = pd.read_parquet(PROCESSED / "meta.parquet", columns=["y"])["y"].to_numpy().astype("float32")
    t1 = sp["train"][1]
    v0, v1 = sp["val"]
    Xv, yv = np.asarray(X[v0:v1]), y[v0:v1]
    out = RESULTS / "learning_curve.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["rows"])
    for n in sizes:
        if n in set(done["rows"]):
            continue
        rows = np.sort(np.random.default_rng(0).choice(t1, size=n, replace=False))
        t0 = time.time()
        params = {**cfg["params"], "num_boost_round": cfg["final_rounds"], "early_stopping": 0}
        m = LightGBM(**params).fit(np.asarray(X[rows]), y[rows], seed=0)
        p = m.predict(Xv)
        r = {"rows": n, "val_mae": mae(yv, p), "val_deviance": poisson_deviance(yv, p),
             "seconds": round(time.time() - t0, 1)}
        done = pd.concat([done, pd.DataFrame([r])], ignore_index=True).sort_values("rows")
        done.to_csv(out, index=False)
        print(r, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
