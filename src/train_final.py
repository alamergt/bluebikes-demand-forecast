"""Step 4c/5a: train the chosen settings.

  validate : refit the best tuned setting of each model on the 2M-row training sample, early-stop
             on validation, save validation predictions, loss curves and the stopping point.
  test     : refuses to run unless results/frozen_settings.json exists and is committed in git.
             Refits on a 2M-row sample of train + validation with the frozen settings (fixed
             rounds/epochs), one sample per seed, and saves test-period predictions.
  perfect  : like test (LightGBM, seed 0) but trained and tested with OBSERVED weather
             ("perfect forecast" upper bound).

Usage:  uv run python -m src.train_final validate <model>
        uv run python -m src.train_final test <model>
        uv run python -m src.train_final perfect
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS, ROOT, SEEDS
from src.features import WEATHER_COLS, load_matrix, load_splits
from src.metrics import mae, poisson_deviance
from src.models import MODELS

PREDS = RESULTS / "preds"
MODELS_DIR = RESULTS / "models"
FROZEN = RESULTS / "frozen_settings.json"
SAMPLE = 2_000_000   # all models are fitted on 2M-row samples (D24): memory and run-time limits


def best_setting(model: str) -> dict:
    t = pd.read_csv(RESULTS / "tuning" / f"{model}.csv")
    row = t.loc[t["val_deviance"].idxmin()]
    return json.loads(row["params"])


def targets() -> np.ndarray:
    return pd.read_parquet(PROCESSED / "meta.parquet", columns=["y"])["y"].to_numpy().astype("float32")


def sample_rows(n: int, k: int, seed: int = 0) -> np.ndarray:
    return np.sort(np.random.default_rng(seed).choice(n, size=min(n, k), replace=False))


def save_model(m, path):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if hasattr(m, "net"):
        import torch
        torch.save({"state": m.net.state_dict(), "vocab": m.st_vocab, "prep": m.prep, "h": m.h},
                   path.with_suffix(".pt"))
    elif hasattr(m, "model") and m.name == "lightgbm":
        m.model.save_model(str(path.with_suffix(".txt")), num_iteration=m.best_iteration)
    else:
        path.with_suffix(".pkl").write_bytes(pickle.dumps(m))


def validate(model: str) -> None:
    X, y, sp = load_matrix(), targets(), load_splits()
    (t0, t1), (v0, v1) = sp["train"], sp["val"]
    params = best_setting(model)
    Xv, yv = np.asarray(X[v0:v1]), y[v0:v1]
    rows = sample_rows(t1, SAMPLE, 0)            # the same 2M-row sample used in tuning
    Xs, ys = np.asarray(X[rows]), y[rows]
    start = time.time()
    if model == "lightgbm":
        params = {**params, "num_boost_round": 4000}
    elif model == "neural_net":
        params = {**params, "max_epochs": 15}
    m = MODELS[model](**params).fit(Xs, ys, Xv, yv, seed=0)
    fit_s = time.time() - start
    start = time.time()
    p = m.predict(Xv)
    pred_s = time.time() - start
    PREDS.mkdir(parents=True, exist_ok=True)
    np.save(PREDS / f"val_{model}.npy", p.astype("float32"))
    curves = {}
    if model == "lightgbm":
        curves = {k: v["poisson"] for k, v in m.evals.items()}
    elif model == "neural_net":
        curves = m.history
    stop = getattr(m, "best_iteration", getattr(m, "best_epoch", getattr(m, "n_iter_", None)))
    info = {"model": model, "params": params, "fit_seconds": round(fit_s, 1),
            "predict_seconds_val": round(pred_s, 2), "stopping_point": stop,
            "val_mae": mae(yv, p), "val_deviance": poisson_deviance(yv, p),
            "pred_over_actual": float(p.sum() / yv.sum()), "curves": curves}
    out = RESULTS / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model}.json").write_text(json.dumps(info))
    save_model(m, MODELS_DIR / f"val_{model}")
    print(f"{model}: val MAE {info['val_mae']:.4f} dev {info['val_deviance']:.4f} "
          f"stop {stop} fit {fit_s:.0f}s")


def assert_frozen() -> dict:
    if not FROZEN.exists():
        sys.exit("frozen_settings.json missing: freeze settings before touching the test set")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(FROZEN.relative_to(ROOT))],
                             cwd=ROOT, capture_output=True)
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(FROZEN.relative_to(ROOT))],
                           cwd=ROOT)
    if tracked.returncode != 0 or dirty.returncode != 0:
        sys.exit("frozen_settings.json must be committed (unchanged) before touching the test set")
    return json.loads(FROZEN.read_text())


def fit_trainval(model: str, cfg: dict, seed: int, X, y, t0: int, v1: int):
    """Refit on a 2M-row sample of train + validation (seed-specific sample), fixed rounds/epochs."""
    rows = sample_rows(v1 - t0, SAMPLE, seed) + t0
    Xs, ys = np.asarray(X[rows]), y[rows]
    if model == "poisson_glm":
        return MODELS[model](**cfg["params"]).fit(Xs, ys)
    if model == "lightgbm":
        params = {**cfg["params"], "num_boost_round": cfg["final_rounds"], "early_stopping": 0}
        return MODELS[model](**params).fit(Xs, ys, seed=seed)
    params = {**cfg["params"], "fixed_epochs": cfg["final_epochs"]}
    return MODELS[model](**params).fit(Xs, ys, seed=seed)


def test(model: str, max_new: int | None = None) -> None:
    cfg = assert_frozen()[model]
    X, y, sp = load_matrix(), targets(), load_splits()
    t0, v1 = sp["train"][0], sp["val"][1]
    s0, s1 = sp["test"]
    seeds = SEEDS if model != "poisson_glm" else SEEDS[:1]
    log = []
    for seed in seeds:
        if (PREDS / f"test_{model}_seed{seed}.npy").exists():
            print(f"{model} seed {seed}: already done"); continue
        if max_new is not None and len(log) >= max_new:
            break
        start = time.time()
        m = fit_trainval(model, cfg, seed, X, y, t0, v1)
        fit_s = time.time() - start
        start = time.time()
        p = m.predict(np.asarray(X[s0:s1]))
        pred_s = time.time() - start
        np.save(PREDS / f"test_{model}_seed{seed}.npy", p.astype("float32"))
        save_model(m, MODELS_DIR / f"final_{model}_seed{seed}")
        log.append({"model": model, "seed": seed, "fit_seconds": round(fit_s, 1),
                    "predict_seconds_test": round(pred_s, 2)})
        print(f"{model} seed {seed}: fit {fit_s:.0f}s predict {pred_s:.1f}s", flush=True)
    path = RESULTS / "timing.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame(log)], ignore_index=True).to_csv(path, index=False)


def perfect() -> None:
    """LightGBM trained and tested with observed weather in place of the day-ahead forecast."""
    cfg = assert_frozen()["lightgbm"]
    X, Xo, y, sp = load_matrix(), load_matrix("X_obs"), targets(), load_splits()
    t0, v1 = sp["train"][0], sp["val"][1]
    s0, s1 = sp["test"]
    path = PROCESSED / "X_perfect.npy"
    if not path.exists():
        Xp = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=X.shape)
        for lo in range(0, len(X), 1_000_000):
            block = np.asarray(X[lo:lo + 1_000_000]).copy()
            block[:, WEATHER_COLS] = Xo[lo:lo + 1_000_000]
            Xp[lo:lo + 1_000_000] = block
        Xp.flush()
        del Xp
    Xp = load_matrix("X_perfect")
    m = fit_trainval("lightgbm", cfg, 0, Xp, y, t0, v1)
    np.save(PREDS / "test_lightgbm_perfect_weather.npy", m.predict(np.asarray(Xp[s0:s1])).astype("float32"))
    print("perfect-weather LightGBM done")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["validate", "test", "perfect"])
    ap.add_argument("model", nargs="?", choices=list(MODELS))
    ap.add_argument("--max-new-seeds", type=int, default=None, help="stop after this many new seeds")
    a = ap.parse_args()
    if a.phase == "validate":
        validate(a.model)
    elif a.phase == "test":
        test(a.model, a.max_new_seeds)
    else:
        perfect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
