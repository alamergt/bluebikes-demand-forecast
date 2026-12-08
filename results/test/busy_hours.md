# Busy-hour confusion matrix, test period (added after the test was opened, D32)

Question: will a station-hour have 5+ pickups? 7.6% of the 1,814,496 test station-hours do. A method says "busy" when its prediction is >= 5.

| Method | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always say quiet | 0 | 0 | 137,542 | 1,676,954 | 92.4% | — | 0.0% | 0.000 |
| Baseline: station×hour×weekday average | 41,427 | 10,018 | 96,115 | 1,666,936 | 94.2% | 80.5% | 30.1% | 0.438 |
| Baseline: same hour last week | 69,962 | 67,471 | 67,580 | 1,609,483 | 92.6% | 50.9% | 50.9% | 0.509 |
| Baseline: last-4-weeks average | 66,508 | 32,806 | 71,034 | 1,644,148 | 94.3% | 67.0% | 48.4% | 0.562 |
| Poisson regression | 63,919 | 21,557 | 73,623 | 1,655,397 | 94.8% | 74.8% | 46.5% | 0.573 |
| LightGBM | 65,685 | 19,537 | 71,857 | 1,657,417 | 95.0% | 77.1% | 47.8% | 0.590 |
| Neural network | 68,493 | 23,125 | 69,049 | 1,653,829 | 94.9% | 74.8% | 49.8% | 0.598 |
