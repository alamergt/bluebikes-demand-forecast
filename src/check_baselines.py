"""Check 2: recompute the baselines for one station-hour from the RAW trip files,
with code independent of the pipeline (no aggregated data used).

Case: Tuesday 2026-09-15, 08:00-08:59, at the busiest year-round station.
  - actual pickups (raw rows, and rows after the D6 cleaning rules);
  - same hour last week (Tue 2026-09-08) = the last_week prediction;
  - mean over every Tuesday 08:00 in the fitting period (2024-01-20 .. 2026-06-30),
    zero-trip Tuesdays counted as zeros; also the (wrong) value if Jul-Oct were included.
Usage:  uv run python -m src.check_baselines
"""
from __future__ import annotations

import sys
import zipfile

import numpy as np
import pandas as pd

from src.baselines import predict
from src.config import PROCESSED, RESULTS, TRIPS_RAW, months

TARGET = pd.Timestamp("2026-09-15 08:00")


def raw_month(ym: str, station_id: str) -> pd.DataFrame:
    path = sorted(p for p in TRIPS_RAW.glob(f"{ym}-bluebikes-tripdata*") if not p.name.endswith(".part"))[0]
    cols = ["started_at", "ended_at", "start_station_id"]
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")][0]
            with z.open(name) as f:
                df = pd.read_csv(f, usecols=cols, dtype=str)
    else:
        df = pd.read_csv(path, usecols=cols, dtype=str)
    df = df[df.start_station_id == station_id].copy()
    df["start"] = pd.to_datetime(df.started_at, format="ISO8601")
    df["end"] = pd.to_datetime(df.ended_at, format="ISO8601")
    dur = (df.end - df.start).dt.total_seconds()
    df["clean"] = (dur >= 60) & (dur <= 86400)
    return df


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    stations = pd.read_parquet(PROCESSED / "stations.parquet")
    cols = ["station", "date", "hour", "dow", "weekend", "y", "lag168"]
    df = pd.read_parquet(PROCESSED / "dataset.parquet", columns=cols)

    fit_mask = (df.date < "2026-07-01").to_numpy()
    # busiest station that is active on every day of the fitting period
    n_days = df.loc[fit_mask, "date"].nunique()
    per = df.loc[fit_mask].groupby("station").agg(mean=("y", "mean"), days=("date", "nunique"))
    st = int(per[per.days == n_days]["mean"].idxmax())
    sid, sname = stations.loc[st, "station_id"], stations.loc[st, "name"]

    # pipeline values
    row_mask = ((df.station == st) & (df.date == TARGET.normalize()) & (df.hour == TARGET.hour)).to_numpy()
    preds = predict(df, fit_mask, stations)
    pipe_actual = int(df.y.to_numpy()[row_mask][0])
    pipe_last = float(preds["last_week"][row_mask][0])
    pipe_mean = float(preds["hist_mean"][row_mask][0])
    leak_mask = (df.date <= "2026-10-31").to_numpy()
    pipe_mean_leaky = float(predict(df, leak_mask, stations)["hist_mean"][row_mask][0])
    del df

    # independent recount from raw files
    tuesdays = pd.date_range("2024-01-23", "2026-10-27", freq="7D")  # all Tuesdays in range
    assert all(d.day_of_week == 1 for d in tuesdays)
    counts = []
    for ym in months("2024-01", "2026-10"):
        m = raw_month(ym, sid)
        m = m[(m.start.dt.day_of_week == 1) & (m.start.dt.hour == 8)]
        for d in tuesdays[tuesdays.strftime("%Y%m") == ym]:
            day = m[m.start.dt.normalize() == d]
            counts.append({"date": d.date(), "raw_rows": len(day), "after_cleaning": int(day.clean.sum())})
    c = pd.DataFrame(counts)
    c["date"] = pd.to_datetime(c["date"])
    fit = c[(c.date >= "2024-01-20") & (c.date < "2026-07-01")]
    raw_mean = fit.after_cleaning.mean()
    raw_mean_leaky = c[c.date >= "2024-01-20"].after_cleaning.mean()
    actual = c[c.date == TARGET.normalize()].iloc[0]
    last = c[c.date == TARGET.normalize() - pd.Timedelta(days=7)].iloc[0]

    ok = {
        "actual": int(actual.after_cleaning) == pipe_actual,
        "last_week": int(last.after_cleaning) == pipe_last,
        "mean": np.isclose(raw_mean, pipe_mean),
        "no_leak": not np.isclose(pipe_mean, raw_mean_leaky) or np.isclose(raw_mean, raw_mean_leaky),
    }
    lines = [
        f"## Check 2: baselines recomputed from raw files ({'PASS' if all(ok.values()) else 'FAIL'})",
        "",
        f"Station **{sname}** (`{sid}`), the busiest station active on every day of the fitting period. "
        f"Target: **Tue {TARGET:%Y-%m-%d}, 08:00-08:59**.",
        "",
        "| Quantity | Independent recount from raw files | Pipeline | Match |",
        "|---|---|---|---|",
        f"| Actual pickups (raw rows / after cleaning) | {actual.raw_rows} / {actual.after_cleaning} | {pipe_actual} | {ok['actual']} |",
        f"| Same hour last week, Tue {TARGET - pd.Timedelta(days=7):%Y-%m-%d} (raw / cleaned) | {last.raw_rows} / {last.after_cleaning} | {pipe_last:g} | {ok['last_week']} |",
        f"| Mean over {len(fit)} fitting-period Tuesdays at 08:00 | {raw_mean:.4f} | {pipe_mean:.4f} | {ok['mean']} |",
        f"| Same mean if Jul-Oct 2026 were (wrongly) included | {raw_mean_leaky:.4f} | {pipe_mean_leaky:.4f} | — |",
        "",
        f"Zero-trip Tuesdays in the fitting period: {int((fit.after_cleaning == 0).sum())} (counted as zeros). "
        f"The pipeline mean matches the fitting-period recount and not the leaky one: "
        f"{'no leakage' if ok['no_leak'] else 'POSSIBLE LEAKAGE'}.",
        "",
        "Every Tuesday used (after cleaning):",
        "",
        "| Date | Pickups 08:00-08:59 |",
        "|---|---|",
    ] + [f"| {r.date:%Y-%m-%d} | {r.after_cleaning} |" for r in fit.itertuples()]
    (RESULTS / "check2_baselines.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]))
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
