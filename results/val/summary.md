# Results: val period


## Check 4: sanity of the results (PASS)

- Baseline MAEs similar in size: 0.730 vs 0.876 (ratio 1.20; fail if ≥ 3) → True
- Error larger at busy stations at peak than at quiet stations (baseline, in trips): 2.781 vs 0.337 → True
- Total predicted / actual within 0.8–1.2: Baseline: station×hour×weekday average 0.922, Baseline: same hour last week 0.961 → True

## Overall metrics

| Model | MAE | Poisson deviance | R² vs avg baseline | R² vs last week | Top-50 hit rate | Predicted/actual |
|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 0.7296 | 1.1083 | 0.0000 | 0.3979 | 0.479 | 0.922 |
| Baseline: same hour last week | 0.8763 | 2.8526 | -0.6608 | 0.0000 | 0.371 | 0.961 |

## MAE by pre-registered group

| Model | busy_stations | medium_stations | quiet_stations | busy_station_hours | peak | new_stations |
|---|---|---|---|---|---|---|
| Baseline: station×hour×weekday average | 1.772 | 0.939 | 0.337 | 2.296 | 1.173 | 0.739 |
| Baseline: same hour last week | 2.219 | 1.147 | 0.376 | 2.893 | 1.416 | 0.546 |
| *rows (mean pickups)* | 134,688 (3.42) | 515,064 (1.29) | 632,088 (0.29) | 138,484 (4.62) | 231,042 (2.03) | 12,192 (0.39) |
