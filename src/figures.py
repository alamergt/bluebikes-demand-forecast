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

# Webpage palette: LightGBM strong blue, other ML models lighter blues, non-AI baselines grays.
# Within each family the steps differ in lightness (OKLab L 0.48 / 0.69 / 0.78 and 0.41 / 0.64 / 0.87),
# which survives every type of color-vision deficiency; every chart also has a legend or direct labels.
BLUE, BLUE2, BLUE3 = "#075CB5", "#5E9FE6", "#8FBAEC"
GRAY1, GRAY2, GRAY3 = "#4A4A4A", "#8C8C8C", "#D4D4D4"
NAVY, GREEN, AMBER = "#102238", "#1E8E5A", "#C77700"
C = {"Poisson regression": BLUE3, "LightGBM": BLUE, "Neural network": BLUE2,
     "Baseline: station×hour×weekday average": GRAY1, "Baseline: same hour last week": GRAY3,
     "Baseline: last-4-weeks average": GRAY2, "recent_4w": GRAY2,
     "poisson_glm": BLUE3, "lightgbm": BLUE, "neural_net": BLUE2,
     "hist_mean": GRAY1, "last_week": GRAY3}
LABEL = {"poisson_glm": "Poisson regression", "lightgbm": "LightGBM", "neural_net": "Neural network",
         "hist_mean": "Baseline: all-period average", "last_week": "Baseline: last week",
         "recent_4w": "Baseline: last-4-weeks average"}
TEXT, GRID = NAVY, "#E3E8EE"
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
    groups = ["busy_stations", "peak", "medium_stations", "new_stations", "quiet_stations"]
    names = {"busy_stations": "Busy stations (top 10%)", "medium_stations": "Medium stations",
             "quiet_stations": "Quiet stations (bottom 50%)", "peak": "Weekday peak hours",
             "new_stations": "New stations"}
    order = ["Baseline: same hour last week", "Baseline: last-4-weeks average",
             "Baseline: station×hour×weekday average", "Poisson regression", "Neural network", "LightGBM"]
    models = [m for m in order if m in set(g["model"])]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    h = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [g[(g.model == m) & (g.group == k)]["mae"].squeeze() if ((g.model == m) & (g.group == k)).any() else np.nan for k in groups]
        y = np.arange(len(groups)) - (i - (len(models) - 1) / 2) * h
        ax.barh(y, vals, height=h * 0.86, color=C.get(m, "#999"), label=m.replace("station×hour×weekday", "station × hour × weekday"))
        if m == "LightGBM":
            for yy, v in zip(y, vals):
                ax.text(v + 0.03, yy, f"{v:.2f}", va="center", fontsize=8, color=TEXT, fontweight="bold")
    ax.set_yticks(range(len(groups)), [names[k] for k in groups])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean absolute error (pickups per station-hour); lower is better")
    ax.set_title("Error by group, test period (Jul–Oct 2026)" if split == "test" else "Error by group (validation)", loc="left", color=TEXT)
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(hs[::-1], ls[::-1], fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, f"mae_by_group_{split}.png")


def daily_mae(split="test"):
    f = RESULTS / split / "daily.csv"
    if not f.exists():
        return
    d = pd.read_csv(f, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(d.date, d.mae_base, color=C["hist_mean"], lw=2, label="Baseline: all-period average")
    ax.plot(d.date, d.mae_model, color=C["lightgbm"], lw=2, label="LightGBM (mean of 3 seeds)")
    events = {"2026-07-04": "July 4", "2026-09-01": "Move-in", "2026-09-27": "Storm (Sep 26-28)",
              "2026-10-17": "Head of\nthe Charles"}
    for day, lab in events.items():
        t = pd.Timestamp(day)
        if t in set(d.date):
            ax.axvline(t, color="#999999", lw=1, ls=":")
            ax.text(t, ax.get_ylim()[1], lab, fontsize=8, color="#666666", ha="center", va="bottom")
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("Daily MAE")
    ax.set_title("Daily error over the test period", loc="left", color=TEXT, pad=26)
    ax.legend(loc="lower left", fontsize=8)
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
    ax.set_ylim(0, w[["y", "model"]].max().max() * 1.25)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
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
    nice = {"hour_mean28": "Same hour, last 28 days (avg)", "avg4w": "Same hour & weekday, last 4 weeks",
            "lag168": "Same hour last week", "lag24": "Same hour yesterday", "station": "Station identity",
            "hour": "Hour of day", "day_lag1": "Station total yesterday", "day_mean7": "Station daily avg, last 7 days",
            "fc_precip_day": "Forecast rain, whole day", "dow": "Day of week",
            "fc_temperature_2m": "Forecast temperature", "fc_precipitation": "Forecast rain, that hour",
            "doy_sin": "Season (day of year, sin)", "doy_cos": "Season (day of year, cos)",
            "sys_lag1": "Network total yesterday", "sys_mean7": "Network daily avg, last 7 days",
            "fc_cloud_cover": "Forecast cloud cover", "fc_wind_speed_10m": "Forecast wind",
            "mit_term": "MIT term", "harvard_term": "Harvard term", "holiday": "Holiday",
            "weekend": "Weekend", "month": "Month", "lat": "Latitude", "lon": "Longitude",
            "capacity": "Dock capacity", "n_nearby_500m": "Stations within 500 m"}
    imp.index = [nice.get(i, i) for i in imp.index]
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
    ax.scatter(pc[mit, 0], pc[mit, 1], s=22, color=BLUE, label="MIT stations",
               edgecolor="white", lw=0.6)
    ax.scatter(pc[harv, 0], pc[harv, 1], s=22, color=AMBER, label="Harvard stations",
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
    for m in ("hist_mean", "last_week", "recent_4w", "poisson_glm", "lightgbm", "neural_net"):
        d = r[r.model == m].sort_values("month")
        if len(d):
            ax.plot(d.month, d.mae, marker="o", ms=5, lw=2, color=C[m], label=LABEL[m],
                    ls="--" if m in ("hist_mean", "last_week", "recent_4w") else "-")
    ax.set_ylabel("Monthly MAE")
    ax.set_title("Rolling-origin check: each month predicted by models trained only on earlier data",
                 loc="left", color=TEXT, fontsize=10)
    ax.legend(ncol=3, fontsize=8)
    save(fig, "rolling_months.png")


def learning_curve():
    f = RESULTS / "learning_curve.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).sort_values("rows")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(d.rows / 1e6, d.val_mae, marker="o", ms=6, lw=2, color=C["lightgbm"], label="LightGBM")
    ax.axhline(0.7296, color=C["hist_mean"], lw=1.5, ls="--", label="Best baseline (all-period average)")
    for r in d.itertuples():
        ax.annotate(f"{r.val_mae:.4f}", (r.rows / 1e6, r.val_mae), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Training rows (millions)")
    ax.set_ylabel("Validation MAE")
    ax.set_title("More data helps LightGBM, with shrinking returns", loc="left", color=TEXT)
    ax.legend(fontsize=8, loc="center right")
    save(fig, "learning_curve.png")


def ci_plot():
    f = RESULTS / "test" / "bootstrap_ci.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    d = d[d.metric == "mae"].copy()
    base_val = d["diff"] / d["rel_change"]                     # the baseline's MAE
    d["pct"], d["lo"], d["hi"] = 100 * d.rel_change, 100 * d.ci_low / base_val, 100 * d.ci_high / base_val
    vs_order = ["Baseline: station×hour×weekday average", "Baseline: last-4-weeks average", "Baseline: same hour last week"]
    vs_name = {vs_order[0]: "vs station × hour × weekday average\n(strongest baseline)",
               vs_order[1]: "vs last-4-weeks average*", vs_order[2]: "vs same hour last week"}
    models = ["Poisson regression", "Neural network", "LightGBM"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for j, vs in enumerate(vs_order):
        for i, m in enumerate(models):
            r = d[(d.model == m) & (d.vs == vs)].squeeze()
            y = j + (i - 1) * 0.24
            ax.plot([r.lo, r.hi], [y, y], color=C[m], lw=3, solid_capstyle="round")
            ax.plot(r.pct, y, "o", ms=8, color=C[m], mec="white", mew=1.5, label=m if j == 0 else None)
            ax.text(r.lo - 0.6, y, f"{r.pct:.1f}%", va="center", ha="right", fontsize=8, color=TEXT,
                    fontweight="bold" if m == "LightGBM" else "normal")
    ax.axvline(0, color=TEXT, lw=1)
    ax.set_yticks(range(3), [vs_name[v] for v in vs_order])
    ax.invert_yaxis()
    ax.set_xlim(-30, 2)
    ax.set_xlabel("Change in MAE vs the baseline (%), with 95% confidence interval; left = better")
    ax.set_title("Every model beats every baseline; intervals never cross zero", loc="left", color=TEXT)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", visible=False)
    save(fig, "ci_gain.png")


def heatmap():
    meta = pd.read_parquet(PROCESSED / "meta.parquet", columns=["date", "hour", "y", "dow"])
    sp = json.loads((PROCESSED / "splits.json").read_text())
    tr = meta.iloc[:sp["train"][1]]
    # network-wide pickups per hour: sum over stations per date-hour, then average by weekday x hour
    tot = tr.groupby(["date", "hour"], observed=True).agg(y=("y", "sum"), dow=("dow", "first")).reset_index()
    m = tot.groupby(["dow", "hour"]).y.mean().unstack()
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(m.values, aspect="auto", cmap="Blues", vmin=0)
    ax.set_yticks(range(7), [days[i] for i in m.index])
    ax.set_xticks(range(0, 24, 2), [f"{h}:00" for h in range(0, 24, 2)], fontsize=8)
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.9, label="Pickups per hour, whole network")
    ax.set_title("Weekdays have two commute peaks; weekends one midday hump (training period, Jan 2024 – Mar 2026)",
                 loc="left", color=TEXT, fontsize=10)
    save(fig, "heatmap_hour_weekday.png")


def station_map():
    st = pd.read_parquet(PROCESSED / "stations.parquet")
    meta = pd.read_parquet(PROCESSED / "meta.parquet", columns=["station", "y"])
    avg = meta.groupby("station").y.mean()
    st["avg"] = avg.reindex(st.index).fillna(0).to_numpy()
    st = st[(st.lat > 42.25) & (st.lat < 42.45) & (st.lon > -71.2) & (st.lon < -70.98)].sort_values("avg")
    fig, ax = plt.subplots(figsize=(7, 7))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", plt.get_cmap("Blues")(np.linspace(0.25, 1, 256)))
    sc = ax.scatter(st.lon, st.lat, s=6 + 14 * st.avg, c=st.avg, cmap=cmap, vmin=0,
                    vmax=np.percentile(st.avg, 98), edgecolor=NAVY, linewidths=0.2)
    ax.set_aspect(1 / np.cos(np.radians(42.36)))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="Average pickups per hour")
    ax.set_title("The Bluebikes network: one dot per station, darker = busier", loc="left", color=TEXT, fontsize=10)
    save(fig, "station_map.png")


def main() -> int:
    for f in (mae_by_group, daily_mae, example_station, loss_curves, feature_importance,
              embedding_map, rolling, learning_curve, ci_plot, heatmap, station_map):
        f()
    mae_by_group("val")
    docs = ROOT / "docs" / "figures"
    docs.mkdir(parents=True, exist_ok=True)
    for p in FIGURES.glob("*.png"):
        shutil.copy(p, docs / p.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
