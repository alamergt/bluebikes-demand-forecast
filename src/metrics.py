"""Evaluation metrics for count predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 0.01  # floor on predictions for the deviance (D20)


def mae(y, p) -> float:
    return float(np.mean(np.abs(y - p)))


def poisson_deviance(y, p) -> float:
    """Mean Poisson deviance; predictions clipped at EPS (a 0 prediction with y>0 is infinitely bad)."""
    p = np.maximum(p, EPS)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / p), 0.0)
    return float(np.mean(2 * (term - (y - p))))


def r2_vs(y, p, p_ref) -> float:
    """Out-of-sample R^2 relative to a reference prediction: 1 - SSE(model) / SSE(reference)."""
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - p_ref) ** 2))


def top_k_hit_rate(dates, y, p, k: int = 50) -> float:
    """Each day: share of the k busiest actual station-hours that are in the model's top k. Mean over days."""
    df = pd.DataFrame({"d": dates, "y": y, "p": p})
    rates = []
    for _, g in df.groupby("d", sort=False):
        if len(g) < k:
            continue
        true_top = set(g.nlargest(k, "y", keep="first").index)
        pred_top = set(g.nlargest(k, "p", keep="first").index)
        rates.append(len(true_top & pred_top) / k)
    return float(np.mean(rates))


def bootstrap_diff(dates, y, p_model, p_ref, metric: str = "mae", n_boot: int = 1000,
                   seed: int = 0) -> tuple[float, float, float]:
    """Difference metric(model) - metric(reference) with a 95% CI, resampling whole days."""
    df = pd.DataFrame({"d": dates, "y": y, "m": p_model, "r": p_ref})
    if metric == "mae":
        df["em"], df["er"] = (df.y - df.m).abs(), (df.y - df.r).abs()
    elif metric == "deviance":
        for c, e in (("m", "em"), ("r", "er")):
            pp = np.maximum(df[c].to_numpy(), EPS)
            yy = df.y.to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                df[e] = 2 * (np.where(yy > 0, yy * np.log(yy / pp), 0.0) - (yy - pp))
    else:
        raise ValueError(metric)
    daily = df.groupby("d").agg(em=("em", "sum"), er=("er", "sum"), n=("y", "size"))
    em, er, n = daily.em.to_numpy(), daily.er.to_numpy(), daily.n.to_numpy()
    point = em.sum() / n.sum() - er.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(daily), size=(n_boot, len(daily)))
    diffs = (em[idx].sum(1) - er[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def groups(eval_df: pd.DataFrame, fit_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Pre-registered groups (D10) for the rows of eval_df, defined from fit_df only."""
    st_mean = fit_df.groupby("station")["y"].mean()
    q90, q50 = st_mean.quantile(0.9), st_mean.quantile(0.5)
    busy_st = st_mean.index[st_mean >= q90].to_numpy()
    quiet_st = st_mean.index[st_mean < q50].to_numpy()
    cell = fit_df.groupby(["station", "hour", "weekend"])["y"].mean().rename("cell_mean")
    thr = cell.quantile(0.9)
    cm = eval_df[["station", "hour", "weekend"]].merge(
        cell.reset_index(), on=["station", "hour", "weekend"], how="left")["cell_mean"].to_numpy()
    s = eval_df["station"].to_numpy()
    h, wk = eval_df["hour"].to_numpy(), eval_df["weekend"].to_numpy()
    in_busy, in_quiet = np.isin(s, busy_st), np.isin(s, quiet_st)
    seen = np.isin(s, st_mean.index.to_numpy())
    return {
        "busy_stations": in_busy,
        "medium_stations": seen & ~in_busy & ~in_quiet,
        "quiet_stations": in_quiet,
        "busy_station_hours": np.nan_to_num(cm, nan=-1) >= thr,
        "peak": (wk == 0) & (((h >= 7) & (h <= 9)) | ((h >= 16) & (h <= 18))),
        "new_stations": ~seen,
    }
