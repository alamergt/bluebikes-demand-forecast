"""Does the 2M-row training sample look like the full data it was drawn from? (D31)

Compares each 2M-row sample actually used for fitting with the full period it was drawn from:
  - tuning / validation fits: sample (seed 0) of the training period (9.79M rows)
  - test refits: samples (seeds 0, 1, 2) of training + validation (11.09M rows)

Usage:  uv run python -m src.sample_check
Output: results/sample_check.md, results/sample_check.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import RESULTS, SEEDS
from src.features import FEATURES, load_matrix, load_splits
from src.train_final import SAMPLE, sample_rows

PROCESSED_META = "meta.parquet"


def describe(idx: np.ndarray, cols: dict[str, np.ndarray]) -> dict[str, float]:
    y = cols["y"][idx]
    out = {
        "rows": len(idx),
        "mean pickups per station-hour": y.mean(),
        "std of pickups": y.std(),
        "share of zero hours (%)": 100 * (y == 0).mean(),
        "share of busy hours, 5+ pickups (%)": 100 * (y >= 5).mean(),
        "stations covered": len(np.unique(cols["station"][idx])),
        "weekend share (%)": 100 * cols["weekend"][idx].mean(),
        "holiday share (%)": 100 * cols["holiday"][idx].mean(),
        "MIT term share (%)": 100 * cols["mit_term"][idx].mean(),
        "forecast rainy hours, >0.1 mm (%)": 100 * (cols["fc_precipitation"][idx] > 0.1).mean(),
        "mean forecast temperature (°C)": cols["fc_temperature_2m"][idx].mean(),
        "missing 1-week lag (%)": 100 * np.isnan(cols["lag168"][idx]).mean(),
    }
    return out


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without extra dependencies."""
    head = "| | " + " | ".join(df.columns) + " |"
    sep = "|---|" + "---:|" * len(df.columns)
    rows = ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, sep] + rows)


def max_share_gap(full: np.ndarray, samp: np.ndarray) -> float:
    """Largest gap (percentage points) between the category shares of full data and sample."""
    cats = np.unique(full)
    f = np.array([(full == c).mean() for c in cats])
    s = np.array([(samp == c).mean() for c in cats])
    return float(100 * np.abs(f - s).max())


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from src.config import PROCESSED
    meta = pd.read_parquet(PROCESSED / PROCESSED_META, columns=["station", "date", "y"])
    X = load_matrix()
    cols = {"y": meta["y"].to_numpy(), "station": meta["station"].to_numpy(),
            "month": pd.to_datetime(meta["date"]).dt.month.to_numpy()}
    for f in ["hour", "dow", "weekend", "holiday", "mit_term", "lag168",
              "fc_precipitation", "fc_temperature_2m"]:
        cols[f] = np.asarray(X[:, FEATURES.index(f)])
    sp = load_splits()
    t1, v1 = sp["train"][1], sp["val"][1]

    cases = [("Tuning / validation", "Training period, all rows", np.arange(t1),
              [("2M sample (seed 0)", sample_rows(t1, SAMPLE, 0))])]
    cases.append(("Test refits", "Training + validation, all rows", np.arange(v1),
                  [(f"2M sample (seed {s})", sample_rows(v1, SAMPLE, s)) for s in SEEDS]))

    lines = ["# Does the 2M-row sample look like the full data? (D31)", "",
             "Each model was fitted on a 2M-row random sample (D24). This compares every sample actually "
             "used with the full period it was drawn from. Rows were sampled uniformly at random without "
             "replacement, so the sample should match the full data apart from small random differences.", ""]
    records = []
    for title, full_name, full_idx, samples in cases:
        table = {full_name: describe(full_idx, cols)}
        gaps = {}
        for name, idx in samples:
            table[name] = describe(idx, cols)
            gaps[name] = {f"largest gap in {k} shares (pct points)": max_share_gap(cols[k][full_idx], cols[k][idx])
                          for k in ["hour", "dow", "month", "station"]}
            # per-station average demand: does the sample rank stations the same way?
            df = pd.DataFrame({"s": cols["station"], "y": cols["y"]})
            fm = df.iloc[full_idx].groupby("s")["y"].mean()
            sm = df.iloc[idx].groupby("s")["y"].mean().reindex(fm.index)
            gaps[name]["correlation of per-station mean pickups"] = float(np.corrcoef(fm, sm.fillna(0))[0, 1])
        t = pd.DataFrame(table)
        g = pd.DataFrame(gaps)
        for df_, kind in [(t, "summary"), (g, "gaps")]:
            r = df_.reset_index().melt(id_vars="index", var_name="set", value_name="value")
            r.insert(0, "case", title)
            r.insert(1, "kind", kind)
            records.append(r.rename(columns={"index": "statistic"}))
        fmt = t.map(lambda v: f"{v:,.0f}" if v >= 100 else f"{v:.3f}" if v < 10 else f"{v:.2f}")
        lines += [f"## {title}", "", md_table(fmt), "",
                  md_table(g.map(lambda v: f"{v:.4f}" if v < 1 else f"{v:.3f}")), ""]
    pd.concat(records).to_csv(RESULTS / "sample_check.csv", index=False)
    (RESULTS / "sample_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
