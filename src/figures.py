"""Step 6: figures for the webpage (results/figures/ and docs/figures/).

Usage:  uv run python -m src.figures
Each figure is skipped if its inputs do not exist yet.
"""
from __future__ import annotations

import json
import shutil
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES, PROCESSED, RESULTS, ROOT

# Validated categorical slots 1-3 (dataviz reference palette); baselines in neutral grays.
C = {"Poisson regression": "#257de0", "LightGBM": "#f47230", "Neural network": "#00b894",
     "Baseline: station×hour×weekday average": "#666666", "Baseline: same hour last week": "#b0b0b0",
     "poisson_glm": "#257de0", "lightgbm": "#f47230", "neural_net": "#00b894",
     "hist_mean": "#666666", "last_week": "#b0b0b0"}
LABEL = {"poisson_glm": "Poisson regression", "lightgbm": "LightGBM", "neural_net": "Neural network",
         "hist_mean": "Baseline: average", "last_week": "Baseline: last week"}
TEXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print("wrote", name)


def mae_by_group(split="test"):
    f = RESULTS / split / "metrics_by_group.csv"
    if not f.exists():
        return
    g = pd.read_csv(f)
    groups = ["busy_stations", "medium_stations", "quiet_stations", "peak", "new_stations"]
    names = {"busy_stations": "Busy stations\n(top 10%)", "medium_stations": "Medium stations",
             "quiet_stations": "Quiet stations\n(bottom 50%)", "peak": "Weekday peak\nhours",
             "new_stations": "New stations"}
    models = list(dict.fromkeys(g["model"]))
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [g[(g.model == m) & (g.group == k)]["mae"].squeeze() if ((g.model == m) & (g.group == k)).any() else np.nan for k in groups]
        ax.bar(np.arange(len(groups)) + (i - (len(models) - 1) / 2) * w, vals, width=w * 0.92,
               color=C.get(m, "#999"), label=m.replace("Baseline: ", "Baseline: "))
    ax.set_xticks(range(len(groups)), [names[k] for k in groups])
    ax.set_ylabel("Mean absolute error (pickups per station-hour)")
    ax.set_title(f"Error by station group ({split} period, Jul–Oct 2026)" if split == "test" else "Error by station group (validation)", loc="left", color=TEXT)
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, f"mae_by_group_{split}.png")


def daily_mae(split="test"):
    f = RESULTS / split / "daily.csv"
    if not f.exists():
        return
    d = pd.read_csv(f, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(d.date, d.mae_base, color=C["hist_mean"], lw=2, label="Baseline: average")
    ax.plot(d.date, d.mae_model, color=C["lightgbm"], lw=2, label="Best model")
    events = {"2026-07-04": "July 4", "2026-09-01": "Move-in", "2026-10-17": "Head of\nthe Charles"}
    for day, lab in events.items():
        t = pd.Timestamp(day)
        if t in set(d.date):
            ax.axvline(t, color="#999999", lw=1, ls=":")
            ax.text(t, ax.get_ylim()[1], lab, fontsize=8, color="#666666", ha="center", va="bottom")
    ax.set_ylabel("Daily MAE")
    ax.set_title("Daily error over the test period", loc="left", color=TEXT, pad=18)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, f"daily_mae_{split}.png")


def example_station():
    meta_f, p_f = PROCESSED / "meta.parquet", RESULTS / "preds" / "test_lightgbm_seed0.npy"
    if not p_f.exists():
        return
    sp = json.loads((PROCESSED / "splits.json").read_text())
    s0, s1 = sp["test"]
    meta = pd.read_parquet(meta_f).iloc[s0:s1].reset_index(drop=True)
    meta["model"] = np.load(p_f)
    st = pd.read_parquet(PROCESSED / "stations.parquet")
    sid = int(st.index[st.station_id == "M32006"][0]) if (st.station_id == "M32006").any() else int(meta.groupby("station").y.mean().idxmax())
    w = meta[(meta.station == sid) & (meta.date >= "2026-09-14") & (meta.date <= "2026-09-20")].copy()
    w["t"] = w.date + pd.to_timedelta(w.hour, unit="h")
    w = w.sort_values("t")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(w.t, w.y, color=TEXT, lw=1.2, label="Actual pickups")
    ax.plot(w.t, w.model, color=C["lightgbm"], lw=2, label="LightGBM (predicted the night before)")
    ax.set_title(f"{st.loc[sid, 'name']}, Sep 14–20, 2026", loc="left", color=TEXT)
    ax.set_ylabel("Pickups per hour")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "example_station_week.png")


def loss_curves():
    fs = {m: RESULTS / "validation" / f"{m}.json" for m in ("lightgbm", "neural_net")}
    fs = {m: f for m, f in fs.items() if f.exists()}
    if not fs:
        return
    fig, axes = plt.subplots(1, len(fs), figsize=(4.6 * len(fs), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (m, f) in zip(axes, fs.items()):
        info = json.loads(f.read_text())
        cur = info["curves"]
        x_lab = "Boosting round" if m == "lightgbm" else "Epoch"
        for k, col, lab in (("train", "#666666", "Training"), ("val", C[m], "Validation")):
            if k in cur and len(cur[k]):
                ax.plot(np.arange(1, len(cur[k]) + 1), cur[k], color=col, lw=2, label=lab)
        if info.get("stopping_point"):
            ax.axvline(info["stopping_point"], color="#999999", lw=1, ls=":")
        ax.set_title(f"{LABEL[m]}: Poisson loss", loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel(x_lab)
        ax.legend(fontsize=8)
    save(fig, "loss_curves.png")


def feature_importance():
    f = RESULTS / "models" / "final_lightgbm_seed0.txt"
    if not f.exists():
        return
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(f))
    imp = pd.Series(b.feature_importance("gain"), index=b.feature_name()).sort_values()
    imp = imp / imp.sum()
    imp = imp.tail(15)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.barh(imp.index, imp.values, color=C["lightgbm"], height=0.7)
    ax.set_xlabel("Share of total gain")
    ax.set_title("LightGBM: what drives the predictions (top 15)", loc="left", color=TEXT)
    ax.grid(axis="y", visible=False)
    save(fig, "feature_importance.png")


def embedding_map():
    f = RESULTS / "models" / "final_neural_net_seed0.pt"
    if not f.exists():
        return
    import torch
    from sklearn.decomposition import PCA
    ck = torch.load(f, weights_only=False)
    emb = ck["state"]["st.weight"].numpy()
    vocab = ck["vocab"]
    st = pd.read_parquet(PROCESSED / "stations.parquet")
    ids = np.array(list(vocab.keys()))
    E = emb[[vocab[i] for i in ids]]
    pc = PCA(n_components=2, random_state=0).fit_transform(E)
    s = st.set_index("station").loc[ids]
    mit = s["name"].str.contains("MIT", case=False).to_numpy()
    harv = s["name"].str.contains("Harvard", case=False).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    ax.scatter(pc[:, 0], pc[:, 1], s=10, color="#c8c8c8", label="Other stations")
    ax.scatter(pc[mit, 0], pc[mit, 1], s=22, color=C["poisson_glm"], label="MIT stations",
               edgecolor="white", lw=0.6)
    ax.scatter(pc[harv, 0], pc[harv, 1], s=22, color=C["lightgbm"], label="Harvard stations",
               edgecolor="white", lw=0.6)
    ax.set_title("Station embeddings (first 2 principal components)", loc="left", color=TEXT, fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    sc = ax.scatter(s["lon"], s["lat"], c=pc[:, 0], s=10, cmap="Blues")
    ax.set_title("Same stations on the map, shaded by component 1", loc="left", color=TEXT, fontsize=10)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="Embedding component 1")
    save(fig, "embedding_map.png")


def rolling():
    files = {k: RESULTS / "rolling" / f"{k}.csv" for k in ("baselines", "lightgbm", "neural_net", "poisson_glm")}
    frames = [pd.read_csv(f) for f in files.values() if f.exists()]
    if not frames:
        return
    r = pd.concat(frames)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for m in ("hist_mean", "last_week", "poisson_glm", "lightgbm", "neural_net"):
        d = r[r.model == m].sort_values("month")
        if len(d):
            ax.plot(d.month, d.mae, marker="o", ms=5, lw=2, color=C[m], label=LABEL[m])
    ax.set_ylabel("Monthly MAE")
    ax.set_title("Rolling-origin check: each month predicted by models trained only on earlier data",
                 loc="left", color=TEXT, fontsize=10)
    ax.legend(ncol=3, fontsize=8)
    save(fig, "rolling_months.png")


def main() -> int:
    for f in (mae_by_group, daily_mae, example_station, loss_curves, feature_importance,
              embedding_map, rolling):
        f()
    mae_by_group("val")
    docs = ROOT / "docs" / "figures"
    docs.mkdir(parents=True, exist_ok=True)
    for p in FIGURES.glob("*.png"):
        shutil.copy(p, docs / p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
