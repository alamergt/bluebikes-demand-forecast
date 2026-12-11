# Day-ahead Bluebikes station demand

Predicting, at midnight, how many bikes will be picked up at every Bluebikes station in every hour of the next day, so the operator can plan rebalancing trucks. Three ML models (Poisson regression, LightGBM, a PyTorch neural network) are compared with three non-AI baselines on 13.4 million real trips (Jan 2024 – Oct 2026). Every model is fitted on a 2-million-row random sample of the training data (see `DECISIONS.md` D24, D31).

- **Webpage:** <https://alamergt.github.io/bluebikes-demand-forecast/> (source: `docs/index.html`)
- **Plan:** [`plan.md`](plan.md) · **Every judgment call:** [`DECISIONS.md`](DECISIONS.md) · **Verification checks:** [`results/checks.md`](results/checks.md)
- **Results:** [`results/test/summary.md`](results/test/summary.md) (test, Jul–Oct 2026) · [`results/val/summary.md`](results/val/summary.md) (validation, Apr–Jun 2026)

## Reproduce everything

Requirements: Windows/macOS/Linux, ~8 GB RAM, ~4 GB free disk, internet access, and [uv](https://docs.astral.sh/uv/). No API keys are needed; all data sources are public.

```bash
uv sync                                            # exact package versions from uv.lock

# 1. Data (~3 min download, ~700 MB)
uv run python -m src.download_data                 # trips, station feed snapshot, weather (forecast + observed)
uv run python -m src.aggregate_trips               # trips -> pickups per station-hour (~1 min)
uv run python -m src.build_dataset                 # features, day-ahead rule (~1 min)
uv run python -m src.check_baselines               # Check 2: baselines vs independent raw recount
uv run python -m src.features                      # on-disk feature matrix + splits (~30 s)
uv run pytest                                      # unit, leakage and integration tests

# 2. Tuning (equal budget: 12 settings per model on a 2M-row sample; ~2.5 h total)
uv run python -m src.tune lightgbm
uv run python -m src.tune poisson_glm
uv run python -m src.tune neural_net

# 3. Refit the chosen settings on the 2M-row training sample, scored on validation
uv run python -m src.train_final validate poisson_glm
uv run python -m src.train_final validate lightgbm
uv run python -m src.train_final validate neural_net
uv run python -m src.evaluate val

# 4. Test period (refuses to run unless results/frozen_settings.json is committed)
uv run python -m src.train_final test poisson_glm
uv run python -m src.train_final test lightgbm      # 3 seeds
uv run python -m src.train_final test neural_net    # 3 seeds
uv run python -m src.train_final perfect            # LightGBM with observed weather
uv run python -m src.rolling baselines
uv run python -m src.rolling lightgbm
uv run python -m src.rolling neural_net --months 2026-01 2026-02
uv run python -m src.rolling poisson_glm
uv run python -m src.evaluate test
uv run python -m src.learning_curve 500000 1000000 2000000 3500000
uv run python -m src.sample_check                   # do the 2M-row samples match the full data?
uv run python -m src.busy_hours                     # busy-hour confusion matrix (added after the test)
uv run python -m src.leak_check                     # look-ahead sensitivity check (D33)
uv run python -m src.figures                        # results/figures + docs/figures
uv run python -m src.explorer_data                  # webpage forecast explorer data (docs/data/explorer)
uv run python -m src.chart_data                     # webpage interactive chart data (docs/data/charts.json)
```

All randomness is seeded (sampling seed 0; model seeds 0, 1, 2). Run times are in [Run times](#run-times).

## Data sources

| Data | Source | Used for |
|---|---|---|
| Bluebikes trip history, 34 monthly files | <https://s3.amazonaws.com/hubway-data/index.html> ([Bluebikes system data](https://bluebikes.com/system-data)) | Label: pickups per station per hour |
| Bluebikes station information (GBFS) | <https://gbfs.bluebikes.com/gbfs/en/station_information.json>; the copy used (2026-12-06) is in `data/snapshots/` and used by default | Dock capacity |
| Day-ahead weather forecasts | [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) (`*_previous_day1`) | Model inputs |
| Observed weather | [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | "Perfect forecast" comparison only |
| Holidays | [`holidays`](https://pypi.org/project/holidays/) (US + Massachusetts) | Calendar features |
| Academic terms | [MIT Registrar](https://registrar.mit.edu/calendar), [Harvard FAS Registrar](https://registrar.fas.harvard.edu/calendars) | Term flags |

Bluebikes data is provided under the [Bluebikes data license agreement](https://bluebikes.com/data-license-agreement).

## Repository layout

```
src/            pipeline code (one module per step)
tests/          pytest: unit tests, day-ahead leakage tests, integration test
results/        metrics, check reports, figures
data/snapshots/ the station feed used for the results (other data is not committed; rebuild with step 1)
docs/           webpage (GitHub Pages); docs/data/explorer = saved test predictions for the map explorer; docs/assets/leaflet = Leaflet 1.9.4 (BSD-2)
plan.md, DECISIONS.md, CLAUDE.md
```

## Limitations

Stated in full on the webpage (section 7) and in `DECISIONS.md`:

- **Recorded pickups are not demand** (D13): an empty station records 0, and test labels are recorded pickups too, so the reported errors may not reflect errors in predicting true demand.
- **Rebalancing shapes the data:** the model learns pickups under Bluebikes' current truck plan; a different plan would change them.
- **Small look-aheads** (D33): mainly, the active-station rule uses pickups up to 3 days later. Removing the affected 0.63% of test rows, without rebuilding features or refitting, moves LightGBM's gain from 6.0% to 5.9% (seed-averaged predictions). This suggests a small effect; it does not prove every look-ahead is harmless.
- **Pickups only** (D30), no drop-offs; no event calendar; weather-forecast misses are inherited.
- **2M-row samples** (D24, D28, D31): the cost versus full-data fits is estimated, not measured.
- **Seasons:** the main test has no winter; the rolling checks (D9) reuse settings tuned on Apr–Jun 2026, so they are a retrospective seasonal analysis, not a fully independent test.
- **No proven operational benefit:** fewer empty stations or lower costs were not measured.

## Error handling

- Downloads retry with backoff, verify file sizes and never leave partial files.
- Raw files with unexpected columns, several CSVs in one zip, or unknown names fail with a clear message.
- Trips with bad timestamps, no start station, < 1 min or > 24 h are removed and counted (`data/processed/cleaning_report.json`).
- Models reject inputs with the wrong number of columns, missing weather/calendar/station values, negative counts or impossible hours; missing lag values (new or seasonal stations) are allowed and handled.
- Stations never seen in training get a prediction: baselines use the nearest station with history; Poisson regression drops the station term; LightGBM treats the station as missing; the network uses its learned "unknown station" embedding.
- The test phase refuses to run until the chosen settings are committed (`results/frozen_settings.json`).

## Run times
Measured on a laptop (4 threads, 8 GB RAM), Dec 2026:

| Step | Time |
|---|---|
| Download (673 MB) | 3 min |
| Aggregate trips / build dataset / feature matrix | 1 min / 40 s / 20 s |
| Tuning, 12 settings each on 2M rows | LightGBM ~45 min, Poisson regression ~16 min, network ~20 min |
| Validation refits (2M rows) | Poisson regression 118 s, LightGBM 341 s, network 99 s |
| Test refits per seed (2M rows) / prediction of 1.81M test rows | Poisson regression 92 s / 5 s; LightGBM ~220 s / ~114 s; network ~62 s / ~4 s |
| Perfect-weather LightGBM | 6 min |
| Rolling checks (8 months) | baselines 1 min; LightGBM ~36 min; Poisson regression ~16 min; network (2 months) 3 min |
| Learning curve (0.5M–3.5M rows) | ~18 min |
| Test suite | ~25 s |

Steps longer than ~10 minutes were run in resumable batches (`src.tune` skips finished settings; `src.train_final test --max-new-seeds 1`; `src.rolling --months ...`; `src.learning_curve <sizes>`).
