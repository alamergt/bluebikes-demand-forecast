# Results: val period

## Failure analysis

Best model by deviance: **LightGBM** (mean over seeds).

### Event days

| Day | Pickups | MAE model | MAE baseline (avg) |
|---|---|---|---|

### Worst 5 days for the model

| Day | Pickups | MAE model | MAE baseline | forecast rain (mm) | observed rain (mm) |
|---|---|---|---|---|---|
| Sat 2026-06-27 | 18,657 | 0.878 | 0.903 | 0.0 | 0.9 |
| Fri 2026-06-19 | 18,044 | 0.866 | 0.911 | 0.0 | 0.0 |
| Fri 2026-06-26 | 17,610 | 0.848 | 0.853 | 16.9 | 7.3 |
| Sat 2026-06-13 | 17,003 | 0.840 | 0.822 | 0.0 | 0.0 |
| Thu 2026-06-25 | 20,558 | 0.823 | 0.898 | 0.0 | 0.0 |

Days with ≥10 mm observed rain but <3 mm forecast (forecast misses): 1 (04-19); model MAE on them 0.558 vs 0.696 overall.

### New stations

Stations with no history before the val period: 12 (12,192 station-hours, 0.94% of rows).
MAE on them: model 0.444, baseline (nearest-station average) 0.739.

### Likely-empty station-hours (censoring, D13)

Flagged: 2,937 station-hours (0.23% of rows) at 164 stations. They hold 0.6% of the model's total absolute error. MAE without them: 0.695 (model), 0.723 (baseline). Recorded zeros here are probably empty stations, not absent demand, so the labels themselves understate demand.

## Check 4: sanity of the results (PASS)

- Baseline MAEs similar in size: 0.730 vs 0.876 (ratio 1.20; fail if ≥ 3) → True
- Error larger at busy stations at peak than at quiet stations (baseline, in trips): 2.781 vs 0.337 → True
- Total predicted / actual within 0.8–1.2: Baseline: station×hour×weekday average 0.922, Baseline: same hour last week 0.961, Baseline: last-4-weeks average 0.895, Poisson regression 0.999, LightGBM 1.004, Neural network 0.989 → True

## Overall metrics

| Model | MAE | Poisson deviance | R² vs avg baseline | R² vs last week | R² vs last 4 weeks | Top-50 hit rate | Predicted/actual |
|---|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 0.7296 | 1.1083 | 0.0000 | 0.3979 | 0.0846 | 0.479 | 0.922 |
| Baseline: same hour last week | 0.8763 | 2.8526 | -0.6608 | 0.0000 | -0.5203 | 0.371 | 0.961 |
| Baseline: last-4-weeks average | 0.7418 | 1.4520 | -0.0924 | 0.3422 | 0.0000 | 0.467 | 0.895 |
| Poisson regression | 0.7310 | 1.0428 | 0.0606 | 0.4344 | 0.1401 | 0.498 | 0.999 |
| LightGBM | 0.6972 | 0.9724 | 0.1460 | 0.4858 | 0.2182 | 0.518 | 1.004 |
| Neural network | 0.6996 | 0.9876 | 0.1287 | 0.4754 | 0.2024 | 0.517 | 0.989 |

## Difference from baselines (95% bootstrap CI over days; negative = model better)

| Model | vs | Metric | Difference | 95% CI | Relative |
|---|---|---|---|---|---|
| Poisson regression | station×hour×weekday average | mae | +0.0014 | [-0.0090, +0.0107] | +0.2% |
| Poisson regression | station×hour×weekday average | deviance | -0.0655 | [-0.0830, -0.0492] | -5.9% |
| Poisson regression | same hour last week | mae | -0.1453 | [-0.1592, -0.1319] | -16.6% |
| Poisson regression | same hour last week | deviance | -1.8097 | [-1.9433, -1.6822] | -63.4% |
| Poisson regression | last-4-weeks average | mae | -0.0107 | [-0.0221, -0.0008] | -1.4% |
| Poisson regression | last-4-weeks average | deviance | -0.4092 | [-0.4387, -0.3790] | -28.2% |
| LightGBM | station×hour×weekday average | mae | -0.0325 | [-0.0436, -0.0226] | -4.4% |
| LightGBM | station×hour×weekday average | deviance | -0.1359 | [-0.1535, -0.1171] | -12.3% |
| LightGBM | same hour last week | mae | -0.1791 | [-0.1939, -0.1655] | -20.4% |
| LightGBM | same hour last week | deviance | -1.8801 | [-2.0091, -1.7543] | -65.9% |
| LightGBM | last-4-weeks average | mae | -0.0446 | [-0.0571, -0.0344] | -6.0% |
| LightGBM | last-4-weeks average | deviance | -0.4796 | [-0.5093, -0.4475] | -33.0% |
| Neural network | station×hour×weekday average | mae | -0.0300 | [-0.0420, -0.0195] | -4.1% |
| Neural network | station×hour×weekday average | deviance | -0.1207 | [-0.1406, -0.1015] | -10.9% |
| Neural network | same hour last week | mae | -0.1766 | [-0.1913, -0.1637] | -20.2% |
| Neural network | same hour last week | deviance | -1.8649 | [-1.9916, -1.7414] | -65.4% |
| Neural network | last-4-weeks average | mae | -0.0421 | [-0.0541, -0.0319] | -5.7% |
| Neural network | last-4-weeks average | deviance | -0.4644 | [-0.4947, -0.4323] | -32.0% |

## MAE by pre-registered group

| Model | busy_stations | medium_stations | quiet_stations | busy_station_hours | peak | new_stations |
|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 1.772 | 0.939 | 0.337 | 2.296 | 1.173 | 0.739 |
| Baseline: same hour last week | 2.219 | 1.147 | 0.376 | 2.893 | 1.416 | 0.546 |
| Baseline: last-4-weeks average | 1.832 | 0.960 | 0.336 | 2.365 | 1.185 | 0.502 |
| Poisson regression | 1.716 | 0.935 | 0.360 | 2.189 | 1.142 | 0.446 |
| LightGBM | 1.624 | 0.896 | 0.342 | 2.075 | 1.086 | 0.444 |
| Neural network | 1.636 | 0.900 | 0.343 | 2.095 | 1.096 | 0.424 |
| *rows (mean pickups)* | 134,688 (3.42) | 515,064 (1.29) | 632,088 (0.29) | 138,484 (4.62) | 231,042 (2.03) | 12,192 (0.39) |
