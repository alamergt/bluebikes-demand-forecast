"""Step 4b: equal-budget hyperparameter search (D16).

Each model gets N_SETTINGS random settings, fitted on the same 2M-row sample of the training
period and scored on the full validation period (Apr-Jun 2026). The test period is never read.
Resumable: settings already in results/tuning/<model>.csv are skipped.

Usage:  uv run python -m src.tune <model> [--max-minutes 9]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS
from src.features import load_matrix, load_splits
from src.metrics import mae, poisson_deviance
from src.models import MODELS

N_SETTINGS = 12
SAMPLE = 2_000_000


def search_space(model: str, rng: np.random.Generator) -> list[dict]:
    out = []
    for _ in range(N_SETTINGS):
        if model == "poisson_glm":
            out.append({"alpha": float(10 ** rng.uniform(-7, -1)), "max_iter": 1000})
        elif model == "lightgbm":
            out.append({
                "learning_rate": float(rng.choice([0.05, 0.08, 0.12, 0.2])),
                "num_leaves": int(rng.choice([31, 63, 127, 255])),
                "min_data_in_leaf": int(rng.choice([20, 100, 300, 1000])),
                "feature_fraction": float(rng.choice([0.6, 0.8, 1.0])),
                "bagging_fraction": float(rng.choice([0.7, 0.9, 1.0])), "bagging_freq": 1,
                "lambda_l2": float(rng.choice([0.0, 1.0, 10.0])),
                "num_boost_round": 2000, "early_stopping": 100,
            })
        elif model == "neural_net":
            out.append({
                "emb": int(rng.choice([8, 16, 32])),
                "hidden": int(rng.choice([64, 128, 256])),
                "layers": int(rng.choice([2, 3])),
                "dropout": float(rng.choice([0.0, 0.1, 0.2])),
                "lr": float(rng.choice([1e-3, 2e-3, 4e-3])),
                "weight_decay": float(rng.choice([0.0, 1e-5, 1e-4])),
                "batch": 4096, "max_epochs": 12, "patience": 2,
            })
    return out


def load_data():
    X = load_matrix()
    y = pd.read_parquet(PROCESSED / "meta.parquet", columns=["y"])["y"].to_numpy().astype("float32")
    sp = load_splits()
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(sp["train"][1], SAMPLE, replace=False))
    v0, v1 = sp["val"]
    return np.asarray(X[tr]), y[tr], np.asarray(X[v0:v1]), y[v0:v1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--max-minutes", type=float, default=9.0)
    a = ap.parse_args()
    out_dir = RESULTS / "tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{a.model}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    settings = search_space(a.model, np.random.default_rng({"poisson_glm": 1, "lightgbm": 2,
                                                            "neural_net": 3}[a.model]))
    todo = [i for i in range(N_SETTINGS) if done.empty or i not in set(done["setting"])]
    if not todo:
        print("all settings done"); return 0
    Xtr, ytr, Xva, yva = load_data()
    t_start = time.time()
    for i in todo:
        if (time.time() - t_start) / 60 > a.max_minutes:
            print("time budget for this call reached; rerun to continue"); return 0
        params = settings[i]
        t0 = time.time()
        m = MODELS[a.model](**params).fit(Xtr, ytr, Xva, yva, seed=0)
        p = m.predict(Xva)
        row = {"setting": i, "params": json.dumps(params), "val_deviance": poisson_deviance(yva, p),
               "val_mae": mae(yva, p), "pred_over_actual": float(p.sum() / yva.sum()),
               "fit_seconds": round(time.time() - t0, 1),
               "best_iteration": getattr(m, "best_iteration", getattr(m, "best_epoch",
                                                                      getattr(m, "n_iter_", None)))}
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(out, index=False)
        print(f"  setting {i}: dev {row['val_deviance']:.4f} mae {row['val_mae']:.4f} "
              f"({row['fit_seconds']:.0f}s, best_iter {row['best_iteration']})", flush=True)
    print("all settings done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
