"""Data for the webpage's interactive charts (D37): docs/data/charts.json.

Every value is read from saved results (results/), saved test predictions, or, for the heatmap,
the training-period counts. Nothing is refitted. The static PNGs from src/figures.py remain as
the fallback the page shows if the charts cannot be drawn.

Usage:  uv run python -m src.chart_data
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.config import PROCESSED, RESULTS, ROOT

OUT = ROOT / "docs" / "data" / "charts.json"
NAMES = {"hist_mean": "Baseline: station × hour × weekday average", "last_week": "Baseline: same hour last week",
         "recent_4w": "Baseline: last-4-weeks average", "poisson_glm": "Poisson regression",
         "lightgbm": "LightGBM", "neural_net": "Neural network"}


def nice(name: str) -> str:
    return name.replace("station×hour×weekday", "station × hour × weekday")


def r(x, k=4):
    return None if pd.isna(x) else round(float(x), k)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}

    ci = pd.read_csv(RESULTS / "test" / "bootstrap_ci.csv")
    ci = ci[ci.metric == "mae"].copy()
    base = ci["diff"] / ci["rel_change"]
    out["ci"] = [{"model": m, "vs": nice(v), "pct": r(100 * p, 2), "lo": r(100 * lo / b, 2), "hi": r(100 * hi / b, 2),
                  "diff": r(d), "base_mae": r(b)}
                 for m, v, p, lo, hi, b, d in zip(ci.model, ci.vs, ci.rel_change, ci.ci_low, ci.ci_high, base, ci["diff"])]

    g = pd.read_csv(RESULTS / "test" / "metrics_by_group.csv")
    out["groups"] = [{"model": nice(m), "group": k, "mae": r(v), "rows": int(n), "mean": r(mp, 3)}
                     for m, k, v, n, mp in zip(g.model, g.group, g.mae, g.rows, g.mean_pickups)]

    roll = pd.concat([pd.read_csv(f) for f in sorted((RESULTS / "rolling").glob("*.csv"))])
    out["rolling"] = [{"model": NAMES[m], "month": mo, "mae": r(v), "mean": r(mp, 3)}
                      for m, mo, v, mp in zip(roll.model, roll.month, roll.mae, roll.mean_pickups)]

    d = pd.read_csv(RESULTS / "test" / "daily.csv", parse_dates=["date"])
    out["daily"] = [{"date": t.strftime("%Y-%m-%d"), "model": r(a), "base": r(b), "pickups": int(p),
                     "fc_rain": r(f, 1), "obs_rain": r(o, 1)}
                    for t, a, b, p, f, o in zip(d.date, d.mae_model, d.mae_base, d.pickups, d.fc_precip, d.obs_precip)]

    lc = pd.read_csv(RESULTS / "learning_curve.csv").sort_values("rows")
    val = pd.read_csv(RESULTS / "val" / "metrics.csv").set_index("model")
    out["learning"] = {"points": [{"rows": int(n), "mae": r(m)} for n, m in zip(lc.rows, lc.val_mae)],
                       "baseline": r(val.loc["Baseline: station×hour×weekday average", "mae"])}

    # one week at MIT at Mass Ave / Amherst St (same week as the static figure), mean of 3 LightGBM seeds
    from src.evaluate import load, model_preds
    ev, _ = load("test")
    ev["m"] = np.mean(model_preds("test")["lightgbm"], axis=0)
    st = pd.read_parquet(PROCESSED / "stations.parquet")
    sid = int(st.index[st.station_id == "M32006"][0])
    w = ev[(ev.station == sid) & (ev.date >= "2026-09-14") & (ev.date <= "2026-09-20")].sort_values(["date", "hour"])
    out["week"] = {"station": str(st.loc[sid, "name"]),
                   "points": [{"t": f"{pd.Timestamp(dt):%Y-%m-%d} {h:02d}:00", "y": int(y), "m": r(m, 2), "b": r(b, 2)}
                              for dt, h, y, m, b in zip(w.date, w.hour, w.y, w.m, w.hist_mean)]}

    meta = pd.read_parquet(PROCESSED / "meta.parquet", columns=["date", "hour", "y", "dow"])
    sp = json.loads((PROCESSED / "splits.json").read_text())
    tr = meta.iloc[:sp["train"][1]]
    tot = tr.groupby(["date", "hour"], observed=True).agg(y=("y", "sum"), dow=("dow", "first")).reset_index()
    hm = tot.groupby(["dow", "hour"]).y.mean().unstack()
    out["heatmap"] = {"dow": [int(i) for i in hm.index], "values": [[r(v, 1) for v in row] for row in hm.values]}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
