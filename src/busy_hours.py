"""Busy-hour confusion matrix on the test period (D32, added after the test was opened).

Turns the count forecasts into a yes/no question: "will this station-hour have 5 or more pickups?"
A method says "busy" when its predicted count is >= 5. Uses the saved test predictions only;
no model is refitted or changed. Models with several seeds use the mean prediction over seeds.

Usage:  uv run python -m src.busy_hours
Output: results/test/busy_hours.csv, results/test/busy_hours.md
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.config import RESULTS
from src.evaluate import BASE_NAMES, MODEL_NAMES, load, model_preds

THRESHOLD = 5


def confusion(y: np.ndarray, pred: np.ndarray, threshold: float = THRESHOLD) -> dict[str, float]:
    actual, said = y >= threshold, np.nan_to_num(pred) >= threshold
    tp, fp = int((actual & said).sum()), int((~actual & said).sum())
    fn, tn = int((actual & ~said).sum()), int((~actual & ~said).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": (tp + tn) / len(y),
            "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ev, _ = load("test")
    y = ev["y"].to_numpy()
    preds = {"Always say quiet": np.zeros_like(y, dtype=float)}
    preds.update({name: ev[k].to_numpy() for k, name in BASE_NAMES.items()})
    preds.update({MODEL_NAMES[m]: np.mean(p, axis=0) for m, p in model_preds("test").items()})
    res = pd.DataFrame({name: confusion(y, p) for name, p in preds.items()}).T
    res.index.name = "method"
    out = RESULTS / "test"
    res.to_csv(out / "busy_hours.csv")

    busy = (y >= THRESHOLD).mean()
    lines = [f"# Busy-hour confusion matrix, test period (added after the test was opened, D32)", "",
             f"Question: will a station-hour have {THRESHOLD}+ pickups? {busy:.1%} of the "
             f"{len(y):,} test station-hours do. A method says \"busy\" when its prediction is >= {THRESHOLD}.", "",
             "| Method | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |", "|---|" + "---:|" * 8]
    for name, r in res.iterrows():
        pr = "—" if np.isnan(r.precision) else f"{r.precision:.1%}"
        lines.append(f"| {name} | {r.TP:,.0f} | {r.FP:,.0f} | {r.FN:,.0f} | {r.TN:,.0f} | {r.accuracy:.1%} "
                     f"| {pr} | {r.recall:.1%} | {r.f1:.3f} |")
    (out / "busy_hours.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
