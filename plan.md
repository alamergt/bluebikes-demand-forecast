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

## 6. Robustness
Input validation and tests for: unknown station, missing weather, negative or impossible values (e.g. multi-day trips), unexpected file formats, an empty day.

## 7. Documentation
- `README.md`: exact reproduction commands, seeds, run times.
- `DECISIONS.md`: every judgment call, with reasons.

## 8. Webpage (`docs/`, GitHub Pages)
Problem → why ML → data → models and why → results vs baselines → where it fails → limitations (pickups ≠ demand / censoring, single city, seasonal coverage).

## Run order
1. Download → Check 1
2. Dataset
3. Baselines → Check 2
4. Poisson regression → LightGBM → rolling checks (baselines + LightGBM; network on 2 months and Poisson regression if time allows) → network → Check 3
5. Freeze settings (commit) → test evaluation → Check 4
6. Robustness tests → README, DECISIONS.md → webpage draft

If time runs short, the network gets fewer tuning settings; any reduction is logged in `DECISIONS.md`.
