# Results: test period

## Failure analysis

Best model by deviance: **LightGBM** (mean over seeds).

### Event days

| Day | Pickups | MAE model | MAE baseline (avg) |
|---|---|---|---|
| July 4 (fireworks) | 13,802 | 0.867 | 0.855 |
| Sep 1 (student move-in) | 13,610 | 0.701 | 0.727 |
| Head of the Charles (Sat) | 15,975 | 0.752 | 0.782 |
| Head of the Charles (Sun) | 14,957 | 0.699 | 0.738 |

### Worst 5 days for the model

| Day | Pickups | MAE model | MAE baseline | forecast rain (mm) | observed rain (mm) |
|---|---|---|---|---|---|
| Sat 2026-09-12 | 23,441 | 0.970 | 1.066 | 0.0 | 0.0 |
| Sat 2026-07-11 | 19,826 | 0.964 | 0.976 | 0.0 | 0.3 |
| Sat 2026-09-19 | 22,994 | 0.961 | 1.055 | 0.0 | 0.0 |
| Fri 2026-09-11 | 24,230 | 0.935 | 1.039 | 0.0 | 0.0 |
| Sat 2026-07-25 | 20,041 | 0.928 | 0.942 | 0.0 | 0.0 |

Days with ≥10 mm observed rain but <3 mm forecast (forecast misses): 2 (07-30, 08-23); model MAE on them 0.769 vs 0.784 overall.

### New stations

Stations with no history before the test period: 23 (34,728 station-hours, 1.91% of rows).
MAE on them: model 0.535, baseline (nearest-station average) 0.752.

### Likely-empty station-hours (censoring, D13)

Flagged: 3,574 station-hours (0.20% of rows) at 191 stations. They hold 0.5% of the model's total absolute error. MAE without them: 0.781 (model), 0.829 (baseline). Recorded zeros here are probably empty stations, not absent demand, so the labels themselves understate demand.

### Forecast vs perfect weather (LightGBM, seed 0)

MAE 0.7871 with day-ahead forecasts vs 0.7800 with observed weather; deviance 1.0365 vs 1.0221.

## Check 4: sanity of the results (FAIL)

- Baseline MAEs similar in size: 0.834 vs 1.025 (ratio 1.23; fail if ≥ 3) → True
- Error larger at busy stations at peak than at quiet stations (baseline, in trips): 3.404 vs 0.373 → True
- Total predicted / actual within 0.8–1.2: Baseline: station×hour×weekday average 0.762, Baseline: same hour last week 1.001, Baseline: last-4-weeks average 0.997, Poisson regression 0.972, LightGBM 0.991, Neural network 1.016 → False
  - Outside the range: Baseline: station×hour×weekday average. Diagnosis: the all-period average includes winters (mean 1.00 pickups per station-hour before July 2026 vs 1.23 in Jul–Oct 2026), so it is season-blind and under-predicts summer. Not a units or time-zone error: the models and the last-week baseline land within 3% of the actual total. This prompted the last-4-weeks baseline (D27).

## Overall metrics

| Model | MAE | Poisson deviance | R² vs avg baseline | R² vs last week | R² vs last 4 weeks | Top-50 hit rate | Predicted/actual |
|---|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 0.8339 | 1.2698 | 0.0000 | 0.3546 | -0.0143 | 0.503 | 0.762 |
| Baseline: same hour last week | 1.0248 | 3.0741 | -0.5494 | 0.0000 | -0.5715 | 0.419 | 1.001 |
| Baseline: last-4-weeks average | 0.8688 | 1.4624 | 0.0141 | 0.3637 | 0.0000 | 0.513 | 0.997 |
| Poisson regression | 0.8128 | 1.1054 | 0.1685 | 0.4634 | 0.1566 | 0.543 | 0.972 |
| LightGBM | 0.7872 ± 0.0001 | 1.0361 ± 0.0003 | 0.2368 | 0.5074 | 0.2259 | 0.552 | 0.991 |
| Neural network | 0.7989 ± 0.0071 | 1.0554 ± 0.0058 | 0.2183 | 0.4955 | 0.2071 | 0.552 | 1.016 |

## Difference from baselines (95% bootstrap CI over days; negative = model better)

| Model | vs | Metric | Difference | 95% CI | Relative |
|---|---|---|---|---|---|
| Poisson regression | station×hour×weekday average | mae | -0.0211 | [-0.0346, -0.0086] | -2.5% |
| Poisson regression | station×hour×weekday average | deviance | -0.1645 | [-0.1856, -0.1444] | -13.0% |
| Poisson regression | same hour last week | mae | -0.2119 | [-0.2296, -0.1948] | -20.7% |
| Poisson regression | same hour last week | deviance | -1.9687 | [-2.1599, -1.8080] | -64.0% |
| Poisson regression | last-4-weeks average | mae | -0.0560 | [-0.0759, -0.0389] | -6.4% |
| Poisson regression | last-4-weeks average | deviance | -0.3571 | [-0.3879, -0.3297] | -24.4% |
| LightGBM | station×hour×weekday average | mae | -0.0468 | [-0.0584, -0.0362] | -5.6% |
| LightGBM | station×hour×weekday average | deviance | -0.2334 | [-0.2552, -0.2135] | -18.4% |
| LightGBM | same hour last week | mae | -0.2377 | [-0.2575, -0.2204] | -23.2% |
| LightGBM | same hour last week | deviance | -2.0376 | [-2.2320, -1.8753] | -66.3% |
| LightGBM | last-4-weeks average | mae | -0.0818 | [-0.1013, -0.0648] | -9.4% |
| LightGBM | last-4-weeks average | deviance | -0.4260 | [-0.4583, -0.3982] | -29.1% |
| Neural network | station×hour×weekday average | mae | -0.0389 | [-0.0529, -0.0256] | -4.7% |
| Neural network | station×hour×weekday average | deviance | -0.2200 | [-0.2423, -0.1995] | -17.3% |
| Neural network | same hour last week | mae | -0.2298 | [-0.2493, -0.2119] | -22.4% |
| Neural network | same hour last week | deviance | -2.0243 | [-2.2178, -1.8601] | -65.8% |
| Neural network | last-4-weeks average | mae | -0.0738 | [-0.0940, -0.0561] | -8.5% |
| Neural network | last-4-weeks average | deviance | -0.4126 | [-0.4437, -0.3846] | -28.2% |

## MAE by pre-registered group

| Model | busy_stations | medium_stations | quiet_stations | busy_station_hours | peak | new_stations |
|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 2.123 | 1.070 | 0.373 | 2.751 | 1.359 | 0.752 |
| Baseline: same hour last week | 2.618 | 1.349 | 0.438 | 3.388 | 1.606 | 0.696 |
| Baseline: last-4-weeks average | 2.133 | 1.129 | 0.400 | 2.735 | 1.342 | 0.620 |
| Poisson regression | 1.953 | 1.049 | 0.390 | 2.497 | 1.280 | 0.557 |
| LightGBM | 1.859 | 1.016 | 0.385 | 2.363 | 1.211 | 0.535 |
| Neural network | 1.900 | 1.031 | 0.389 | 2.416 | 1.236 | 0.516 |
| *rows (mean pickups)* | 185,976 (4.24) | 714,072 (1.57) | 879,720 (0.35) | 192,947 (5.69) | 324,534 (2.44) | 34,728 (0.60) |
