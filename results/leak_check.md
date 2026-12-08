# Look-ahead in the active-station rule: sensitivity check (D33)

All modeled station-days: 545,292; flagged (active, but no pickup in the previous 3 days): 9,879 (1.81%).

Test period: 11,472 of 1,814,496 station-hours flagged (0.63%), holding 605 of 2,236,634 pickups (0.027%).

Predictions of seeded models are the mean over seeds, so MAE values differ slightly from the per-seed averages reported in the main results.

| Method | MAE, all rows | MAE, flagged rows removed | MAE, flagged rows only | Deviance, flagged removed |
|---|---:|---:|---:|---:|
| Baseline: station×hour×weekday average | 0.8339 | 0.8374 | 0.2936 | 1.2737 |
| Baseline: same hour last week | 1.0248 | 1.0295 | 0.2879 | 3.0888 |
| Baseline: last-4-weeks average | 0.8688 | 0.8725 | 0.2912 | 1.4672 |
| Poisson regression | 0.8128 | 0.8173 | 0.1154 | 1.1105 |
| LightGBM | 0.7840 | 0.7883 | 0.1079 | 1.0333 |
| Neural network | 0.7938 | 0.7981 | 0.1106 | 1.0485 |

LightGBM MAE reduction vs the station × hour × weekday average: 5.99% on all rows, 5.86% with flagged rows removed.
