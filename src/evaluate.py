"""Step 5b: evaluation (validation or test) against the non-AI baselines.

Usage:  uv run python -m src.evaluate val     # models fitted on train, baselines fitted on train
        uv run python -m src.evaluate test    # models refitted on train+val (seeds), baselines on train+val
Writes results/<split>/summary.md, metrics CSVs and figures in results/figures/.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.baselines import predict as baseline_predict
from src.config import PROCESSED, RESULTS, SEEDS
from src.features import FEATURES, load_matrix, load_splits
from src.metrics import bootstrap_diff, groups, mae, poisson_deviance, r2_vs, top_k_hit_rate

MODEL_NAMES = {"poisson_glm": "Poisson regression", "lightgbm": "LightGBM", "neural_net": "Neural network"}
BASE_NAMES = {"hist_mean": "Baseline: station×hour×weekday average", "last_week": "Baseline: same hour last week",
              "recent_4w": "Baseline: last-4-weeks average"}
EVENTS = {"2026-07-04": "July 4 (fireworks)", "2026-09-01": "Sep 1 (student move-in)",
          "2026-10-17": "Head of the Charles (Sat)", "2026-10-18": "Head of the Charles (Sun)"}
PREDS = RESULTS / "preds"


def load(split: str):
    meta = pd.read_parquet(PROCESSED / "meta.parquet")
    X = load_matrix()
    meta["lag168"] = np.asarray(X[:, FEATURES.index("lag168")])
    meta["avg4w"] = np.asarray(X[:, FEATURES.index("avg4w")])
    sp = load_splits()
    e0, e1 = sp[split]
    fit_end = sp["train"][1] if split == "val" else sp["val"][1]
    fit_mask = np.zeros(len(meta), dtype=bool)
    fit_mask[:fit_end] = True
    stations = pd.read_parquet(PROCESSED / "stations.parquet")
    base = baseline_predict(meta, fit_mask, stations)
    ev = meta.iloc[e0:e1].reset_index(drop=True)
    for k in BASE_NAMES:
        ev[k] = base[k][e0:e1]
    g = groups(ev, meta.iloc[:fit_end])
    obs = np.asarray(load_matrix("X_obs")[e0:e1])
    ev["obs_precip_day"] = obs[:, -1]
    ev["fc_precip_day"] = np.asarray(X[e0:e1, FEATURES.index("fc_precip_day")])
    return ev, g


def model_preds(split: str) -> dict[str, list[np.ndarray]]:
    out = {}
    for m in MODEL_NAMES:
        if split == "val":
            f = PREDS / f"val_{m}.npy"
            if f.exists():
                out[m] = [np.load(f)]
        else:
            fs = [PREDS / f"test_{m}_seed{s}.npy" for s in SEEDS]
            fs = [f for f in fs if f.exists()]
            if fs:
                out[m] = [np.load(f) for f in fs]
    return out


def likely_empty(ev: pd.DataFrame) -> np.ndarray:
    """Zero pickups in a run of >= 3 consecutive hours where the baseline expects >= 2 each (D13)."""
    flag = ((ev["y"] == 0) & (ev["hist_mean"] >= 2)).to_numpy()
    key = ev["station"].astype(np.int64).to_numpy() * 100_000 + (
        ev["date"].values.astype("datetime64[D]").astype(np.int64))
    order = np.lexsort((ev["hour"].to_numpy(), key))
    f, k, h = flag[order], key[order], ev["hour"].to_numpy()[order]
    run_id = np.cumsum(~f | np.r_[True, k[1:] != k[:-1]] | np.r_[True, np.diff(h) != 1])
    run_len = pd.Series(f).groupby(run_id).transform("sum").to_numpy()
    out = np.zeros(len(ev), dtype=bool)
    out[order] = f & (run_len >= 3)
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    out_dir = RESULTS / split
    out_dir.mkdir(parents=True, exist_ok=True)
    ev, g = load(split)
    preds = model_preds(split)
    y, d = ev["y"].to_numpy().astype("float64"), ev["date"].to_numpy()
    rows, cis, grp_rows = [], [], []

    def score(name, p_list, kind):
        stats = {"metric_mae": [mae(y, p) for p in p_list],
                 "metric_deviance": [poisson_deviance(y, p) for p in p_list],
                 "metric_r2_vs_hist": [r2_vs(y, p, ev.hist_mean) for p in p_list],
                 "metric_r2_vs_lastweek": [r2_vs(y, p, ev.last_week) for p in p_list],
                 "metric_r2_vs_recent4w": [r2_vs(y, p, ev.recent_4w) for p in p_list],
                 "metric_top50": [top_k_hit_rate(d, y, p) for p in p_list],
                 "metric_pred_over_actual": [p.sum() / y.sum() for p in p_list]}
        row = {"model": name, "kind": kind, "n_seeds": len(p_list)}
        for k, v in stats.items():
            row[k[7:]] = float(np.mean(v))
            row[k[7:] + "_sd"] = float(np.std(v)) if len(v) > 1 else np.nan
        rows.append(row)
        for gname, mask in g.items():
            if mask.sum() == 0:
                continue
            grp_rows.append({"model": name, "group": gname, "rows": int(mask.sum()),
                             "mean_pickups": float(y[mask].mean()),
                             "mae": float(np.mean([mae(y[mask], p[mask]) for p in p_list])),
                             "deviance": float(np.mean([poisson_deviance(y[mask], p[mask]) for p in p_list]))})

    for b in BASE_NAMES:
        score(BASE_NAMES[b], [ev[b].to_numpy()], "baseline")
    for m, plist in preds.items():
        score(MODEL_NAMES[m], plist, "model")
        p0 = plist[0]
        for b in BASE_NAMES:
            for metric in ("mae", "deviance"):
                pt, lo, hi = bootstrap_diff(d, y, p0, ev[b].to_numpy(), metric=metric)
                ref = mae(y, ev[b]) if metric == "mae" else poisson_deviance(y, ev[b].to_numpy())
                cis.append({"model": MODEL_NAMES[m], "vs": BASE_NAMES[b], "metric": metric,
                            "diff": pt, "ci_low": lo, "ci_high": hi, "rel_change": pt / ref,
                            "significant": hi < 0 or lo > 0})
    met, ci, grp = pd.DataFrame(rows), pd.DataFrame(cis), pd.DataFrame(grp_rows)
    met.to_csv(out_dir / "metrics.csv", index=False)
    ci.to_csv(out_dir / "bootstrap_ci.csv", index=False)
    grp.to_csv(out_dir / "metrics_by_group.csv", index=False)

    # ---- failure analysis (best model = lowest deviance) ----
    lines = [f"# Results: {split} period", ""]
    best = None
    if preds:
        best = min(preds, key=lambda m: np.mean([poisson_deviance(y, p) for p in preds[m]]))
        pb = np.mean(preds[best], axis=0)
        ev["err_model"] = np.abs(y - pb)
        ev["err_base"] = np.abs(y - ev.hist_mean)
        daily = ev.groupby("date").agg(mae_model=("err_model", "mean"), mae_base=("err_base", "mean"),
                                       pickups=("y", "sum"), fc_precip=("fc_precip_day", "first"),
                                       obs_precip=("obs_precip_day", "first"))
        daily.to_csv(out_dir / "daily.csv")
        le = likely_empty(ev)
        lines += ["## Failure analysis", "",
                  f"Best model by deviance: **{MODEL_NAMES[best]}** (mean over seeds).", "",
                  "### Event days", "", "| Day | Pickups | MAE model | MAE baseline (avg) |", "|---|---|---|---|"]
        for day, label in EVENTS.items():
            if pd.Timestamp(day) in daily.index:
                r = daily.loc[pd.Timestamp(day)]
                lines.append(f"| {label} | {r.pickups:,.0f} | {r.mae_model:.3f} | {r.mae_base:.3f} |")
        lines += ["", "### Worst 5 days for the model", "", "| Day | Pickups | MAE model | MAE baseline | forecast rain (mm) | observed rain (mm) |", "|---|---|---|---|---|---|"]
        for day, r in daily.sort_values("mae_model", ascending=False).head(5).iterrows():
            lines.append(f"| {day:%a %Y-%m-%d} | {r.pickups:,.0f} | {r.mae_model:.3f} | {r.mae_base:.3f} | {r.fc_precip:.1f} | {r.obs_precip:.1f} |")
        missed = daily[(daily.obs_precip >= 10) & (daily.fc_precip < 3)]
        lines += ["", f"Days with ≥10 mm observed rain but <3 mm forecast (forecast misses): {len(missed)}"
                  + (f" ({', '.join(f'{x:%m-%d}' for x in missed.index)}); model MAE on them {missed.mae_model.mean():.3f} vs {daily.mae_model.mean():.3f} overall." if len(missed) else ".")]
        new = g["new_stations"]
        lines += ["", "### New stations", "",
                  f"Stations with no history before the {split} period: {ev.loc[new, 'station'].nunique()} "
                  f"({int(new.sum()):,} station-hours, {new.mean():.2%} of rows)."]
        if new.sum():
            lines.append(f"MAE on them: model {ev.err_model[new].mean():.3f}, baseline (nearest-station average) {ev.err_base[new].mean():.3f}"
                         + (" — small group, treat as indicative only." if ev.loc[new, 'station'].nunique() < 10 else "."))
        lines += ["", "### Likely-empty station-hours (censoring, D13)", "",
                  f"Flagged: {le.sum():,} station-hours ({le.mean():.2%} of rows) at "
                  f"{ev.loc[le, 'station'].nunique()} stations. They hold {ev.err_model[le].sum() / ev.err_model.sum():.1%} "
                  f"of the model's total absolute error. MAE without them: {ev.err_model[~le].mean():.3f} (model), "
                  f"{ev.err_base[~le].mean():.3f} (baseline). Recorded zeros here are probably empty stations, not "
                  f"absent demand, so the labels themselves understate demand."]
        perf = PREDS / "test_lightgbm_perfect_weather.npy"
        if split == "test" and perf.exists() and "lightgbm" in preds:
            pp = np.load(perf)
            lines += ["", "### Forecast vs perfect weather (LightGBM, seed 0)", "",
                      f"MAE {mae(y, preds['lightgbm'][0]):.4f} with day-ahead forecasts vs {mae(y, pp):.4f} with observed weather; "
                      f"deviance {poisson_deviance(y, preds['lightgbm'][0]):.4f} vs {poisson_deviance(y, pp):.4f}."]

    # ---- Check 4 ----
    hm, lw = met.set_index("model").loc[BASE_NAMES["hist_mean"]], met.set_index("model").loc[BASE_NAMES["last_week"]]
    ratio = max(hm.mae, lw.mae) / min(hm.mae, lw.mae)
    gi = grp.set_index(["model", "group"])
    busy_peak = (g["busy_stations"] & g["peak"])
    bp = mae(y[busy_peak], ev.hist_mean.to_numpy()[busy_peak])
    qt = gi.loc[(BASE_NAMES["hist_mean"], "quiet_stations"), "mae"]
    tot = met[["model", "pred_over_actual"]]
    c4 = [ratio < 3, bp > qt, tot.pred_over_actual.between(0.8, 1.2).all()]
    off = tot[~tot.pred_over_actual.between(0.8, 1.2)]
    lines += ["", f"## Check 4: sanity of the results ({'PASS' if all(c4) else 'FAIL'})", "",
              f"- Baseline MAEs similar in size: {hm.mae:.3f} vs {lw.mae:.3f} (ratio {ratio:.2f}; fail if ≥ 3) → {c4[0]}",
              f"- Error larger at busy stations at peak than at quiet stations (baseline, in trips): {bp:.3f} vs {qt:.3f} → {c4[1]}",
              "- Total predicted / actual within 0.8–1.2: " + ", ".join(f"{r.model} {r.pred_over_actual:.3f}" for r in tot.itertuples()) + f" → {c4[2]}"]
    if len(off):
        lines += [f"  - Outside the range: {', '.join(off.model)}. Diagnosis: the all-period average includes winters "
                  "(mean 1.00 pickups per station-hour before July 2026 vs 1.23 in Jul–Oct 2026), so it is season-blind "
                  "and under-predicts summer. Not a units or time-zone error: the models and the last-week baseline "
                  "land within 3% of the actual total. This prompted the last-4-weeks baseline (D27)."]

    # ---- tables ----
    def fmt(v, sd):
        return f"{v:.4f}" + (f" ± {sd:.4f}" if pd.notna(sd) else "")
    lines += ["", "## Overall metrics", "",
              "| Model | MAE | Poisson deviance | R² vs avg baseline | R² vs last week | R² vs last 4 weeks | Top-50 hit rate | Predicted/actual |",
              "|---|---|---|---|---|---|---|---|"]
    for r in met.itertuples():
        lines.append(f"| {r.model} | {fmt(r.mae, r.mae_sd)} | {fmt(r.deviance, r.deviance_sd)} | {r.r2_vs_hist:.4f} | "
                     f"{r.r2_vs_lastweek:.4f} | {r.r2_vs_recent4w:.4f} | {r.top50:.3f} | {r.pred_over_actual:.3f} |")
    if len(ci):
        lines += ["", "## Difference from baselines (95% bootstrap CI over days; negative = model better)", "",
                  "| Model | vs | Metric | Difference | 95% CI | Relative |", "|---|---|---|---|---|---|"]
        for r in ci.itertuples():
            lines.append(f"| {r.model} | {r.vs.replace('Baseline: ', '')} | {r.metric} | {r.diff:+.4f} | "
                         f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {r.rel_change:+.1%} |")
    lines += ["", "## MAE by pre-registered group", ""]
    piv = grp.pivot(index="model", columns="group", values="mae")
    cols = [c for c in ["busy_stations", "medium_stations", "quiet_stations", "busy_station_hours", "peak", "new_stations"] if c in piv]
    lines += ["| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    order = list(BASE_NAMES.values()) + [MODEL_NAMES[m] for m in preds]
    for mname in order:
        lines.append(f"| {mname} | " + " | ".join(f"{piv.loc[mname, c]:.3f}" for c in cols) + " |")
    counts = grp.drop_duplicates("group").set_index("group")
    lines.append("| *rows (mean pickups)* | " + " | ".join(f"{counts.loc[c, 'rows']:,} ({counts.loc[c, 'mean_pickups']:.2f})" for c in cols) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
