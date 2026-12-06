# Project rules: Day-ahead Bluebikes station demand

The plan is in `plan.md`; every judgment call goes in `DECISIONS.md`.

## Hard rules
- **Day-ahead rule:** a prediction for day D may only use data available at midnight before D (lags ≥ 24 h, forecast weather issued the day before, calendar, station attributes). Never use observed weather or same-day counts as model inputs, except in the clearly labeled "perfect weather" comparison.
- **Test set (2026-07-01 to 2026-10-31):** never used for fitting, tuning, feature selection or early stopping. It is evaluated only after the chosen settings are written to `DECISIONS.md` and committed (tag `frozen-settings`).
- **Baselines and scalers** are computed from training data only.
- **Raw data** in `data/raw/` is never modified or deleted; everything else must be rebuildable from it.
- **Tests** (`uv run pytest`) must pass before results are committed.
- **No secrets** in the repository. No API keys are needed; all data sources are public.

## Conventions
- Run everything through `uv run` (the environment is pinned in `uv.lock`).
- Times are local (America/New_York); handle daylight-saving transitions explicitly.
- Memory is limited (~8 GB laptop): process trip files one month at a time, use compact dtypes, read only needed columns.
- Fixed random seeds; report seeds and run times in `README.md`.
- One commit per completed step; keep `plan.md` and `DECISIONS.md` current.
