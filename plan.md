# Plan: Day-ahead Bluebikes station demand

## Framing
- **Who decides:** the Bluebikes operator, planning tomorrow's rebalancing trucks and dock space.
- **The prediction:** at midnight, expected pickups for every station and every hour of the next day.
- **Why ML:** this is a prediction problem, not a causal one. The payoff comes from *knowing* demand, not changing it. Demand depends on interacting factors (station, hour, weekday, season, weather, semester, holidays) that cannot be written down as rules by hand.
- **Non-AI reference:** operators can already plan with simple rules ("same hour last week", historical averages). The ML models must beat these to be worth using.

## 1. Data
| Source | Use |
|---|---|
| Bluebikes trip history, monthly files Jan 2024 – Oct 2026 (`s3.amazonaws.com/hubway-data`) | Pickups per station per hour (the label) |
| Bluebikes GBFS `station_information.json` | Station coordinates, dock capacity |
| Open-Meteo Previous Runs API (`*_previous_day1`) | Day-ahead weather forecasts as issued the day before (filled from 2024-01-19 12:00, no gaps through Oct 2026) |
| Open-Meteo historical archive (observed) | "Perfect forecast" comparison only |
| `holidays` package; MIT and Harvard academic calendars | Holiday and semester flags |

- Handle inconsistent file names (e.g. `202511-...csv.zip`, unzipped `202609-...csv`).
- Match station IDs across months; report how many stations were dropped, renamed or merged.
- Times are local (America/New_York); handle daylight-saving transitions explicitly.
- **Check 1:** compare one month's total trips with Bluebikes' published ridership figures.

## 2. Dataset
- One row per active station-hour, zeros included, compact data types.
- **Day-ahead rule:** features use only data available at midnight before the target day:
  - same hour yesterday (lag 24 h), same hour last week (lag 7 d), 4-week average for that station/hour/weekday;
  - day-ahead forecast weather; calendar features; station features (location, capacity, number of nearby stations).
- Lag features are computed on the full data **before** any sampling.

| Split | Period | Use |
|---|---|---|
| Train | 2024-01-20 – 2026-03-31 | Fitting |
| Validation | 2026-04-01 – 2026-06-30 | Tuning, early stopping, model selection |
| Test | 2026-07-01 – 2026-10-31 | Opened once, after settings are frozen |

- **Rolling-origin checks** (cover winter): for each month Nov 2025 – Jun 2026, retrain on all data before that month and test on that month.

## 3. Non-AI baselines
1. Same hour last week.
2. Station × hour × weekday average from training data only. New stations fall back to the nearest station with history.
- **Check 2:** recompute both baselines by hand for one station (Tue 2026-09-15, 8–9 am):
  - actual count;
  - the count for Tue 2026-09-08 = the "last week" prediction;
  - the average over every training Tuesday at 8 am, with zero-trip Tuesdays counted as zeros. It must not match only when Jul–Oct data are included.

## 4. Models
All three use the same features and the same validation period.

| Model | Role | Key settings |
|---|---|---|
| Poisson regression | Simple, interpretable ML reference | Sparse one-hot station/hour/weekday, plus weather, calendar and station features |
| LightGBM | Strong tabular model | Poisson loss; early stopping on validation |
| Neural network (PyTorch) | "Does a fancier model help?" test | Station, hour and weekday embeddings; "unknown station" embedding learned by randomly masking station IDs; 2–3 ReLU hidden layers; Poisson loss; early stopping; scaler fit on training data only; 0 data-loader workers, memory-mapped data |

- **Equal tuning budget:** the same number of settings per model, tuned on a ~2M-row sample of the training period.
- The best setting per model is trained on full data; LightGBM and the network get 3 seeds each (mean ± spread reported).
  - *Note (added later): superseded by `DECISIONS.md` D24. Full-data fits did not fit in this laptop's memory, so every model was finally fitted on a 2M-row random sample; D28 (learning curve) and D31 (sample vs full data) check what that costs. The original plan is kept as written.*
- Before the test: retrain on train + validation with the chosen settings (fixed rounds/epochs).
- **Check 3:** training vs validation loss curves; no steady rise in validation loss (overfitting).
- **Freeze before the test:** chosen settings are written to `DECISIONS.md` and committed *before* the test set is evaluated.

## 5. Evaluation (test set, once)
- MAE, Poisson deviance, out-of-sample R² against each baseline.
- Bootstrap 95% confidence intervals on the **difference from the baseline**, resampling whole test days.
- Pre-registered groups (defined from training data only):
  - busy station-hours = top 10% of station × hour × weekday/weekend cells by training mean;
  - station groups: busy = top 10% of stations, medium = next 40%, quiet = bottom 50%;
  - peak = weekdays 7–10 am and 4–7 pm.
- **Decision metric:** daily hit rate on the 50 busiest station-hours.
- Forecast vs observed weather: how much perfect weather would help.
- Failure analysis:
  - test-period events (July 4, Sep 1 move-in, Head of the Charles), storms;
  - new stations (count first; flag the group as unreliable if small);
  - likely-empty stations: runs of zeros where history expects several (censoring).
- Cost: training time, prediction time, model size.
- Explanations: LightGBM feature importance; map of the network's station embeddings.
- **Check 4:** the two baselines' errors similar in size; busy/peak error larger in trips than at quiet stations; total predicted ≈ total actual over the test period (within ~10–20%).

## 6. Testing and robustness (pytest, `tests/`)
- **Unit tests** (single functions):
  - trip-file parsing, including odd names and formats (`.csv.zip`, plain `.csv`);
  - hourly aggregation keeps zero-pickup hours;
  - every lag feature is at least 24 h old (no target-day information);
  - baseline averages use training dates only;
  - new-station fallback picks the nearest station with history;
  - daylight-saving days have the right number of hours.
- **Integration test:** the full pipeline (download → dataset → baselines → models → evaluation) on a tiny fixed sample (a few stations, a few weeks), checked against hand-computed numbers.
- **Data checks** (garbage in, garbage out):
  - no negative or impossible values;
  - trips longer than 24 h or shorter than 1 minute flagged and removed, with counts reported;
  - station-hours unique;
  - weather fully present for every modeled hour.
- **Unexpected inputs:**
  - unknown station → fallback prediction plus a warning;
  - missing weather → clear error or imputation plus a flag;
  - empty day or malformed file → skipped with a logged message, not a crash.
- Checks 1–4 above are also automated as tests, so they rerun on every change.
- Rule: tests must pass before each step's results are committed.

## 7. Documentation
- `README.md`: exact reproduction commands, seeds, run times. Doubles as the runbook: one command per step, tested by following it from scratch.
- `DECISIONS.md`: every judgment call, with reasons.
- `CLAUDE.md`: project rules for the coding agent:
  - day-ahead rule;
  - never evaluate on the test set before settings are frozen and committed;
  - never delete or modify raw data;
  - tests must pass before a commit;
  - keep `plan.md` and `DECISIONS.md` current.

## 8. Webpage (`docs/`, GitHub Pages)
Problem → why ML → data → models and why → results vs baselines → where it fails → limitations (pickups ≠ demand / censoring, single city, seasonal coverage).

## 9. Deployment
- **Code:** public GitHub repository (created only after review); no secrets (no API keys are needed: all data sources are public).
- **Webpage:** GitHub Pages serving `docs/`.
- **Deployment runbook** in README:
  1. create the repo;
  2. push;
  3. enable Pages on `docs/`;
  4. open the live URL and check every figure and link loads;
  5. confirm the repo contains no data files or secrets.

## 10. Rollback
- Raw downloads are never modified; every derived file can be rebuilt from them with one command.
- One commit per completed step, so any step can be reverted without losing earlier work.
- Git tags at key points: `data-v1` (dataset built), `frozen-settings` (before the test set is opened), `results-v1` (after test evaluation).
- If a check fails after a step, revert to the previous tag, fix, and rerun only the affected steps; the failure and fix are logged in `DECISIONS.md`.

## Run order
1. Download → Check 1
2. Dataset
3. Baselines → Check 2
4. Poisson regression → LightGBM → rolling checks (baselines + LightGBM; network on 2 months and Poisson regression if time allows) → network → Check 3
5. Freeze settings (commit) → test evaluation → Check 4
6. README (runbook), DECISIONS.md → webpage draft

Tests are written alongside each step (step 0: `CLAUDE.md` and the test scaffold), not at the end.

If time runs short, the network gets fewer tuning settings; any reduction is logged in `DECISIONS.md`.
