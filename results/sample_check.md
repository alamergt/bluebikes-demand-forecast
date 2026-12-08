# Does the 2M-row sample look like the full data? (D31)

Each model was fitted on a 2M-row random sample (D24). This compares every sample actually used with the full period it was drawn from. Rows were sampled uniformly at random without replacement, so the sample should match the full data apart from small random differences.

## Tuning / validation

| | Training period, all rows | 2M sample (seed 0) |
|---|---:|---:|
| rows | 9,792,713 | 2,000,000 |
| mean pickups per station-hour | 0.999 | 0.998 |
| std of pickups | 2.274 | 2.278 |
| share of zero hours (%) | 65.03 | 65.07 |
| share of busy hours, 5+ pickups (%) | 5.890 | 5.882 |
| stations covered | 612 | 612 |
| weekend share (%) | 28.65 | 28.64 |
| holiday share (%) | 3.125 | 3.128 |
| MIT term share (%) | 61.17 | 61.16 |
| forecast rainy hours, >0.1 mm (%) | 7.554 | 7.563 |
| mean forecast temperature (°C) | 9.864 | 9.859 |
| missing 1-week lag (%) | 1.083 | 1.087 |

| | 2M sample (seed 0) |
|---|---:|
| largest gap in hour shares (pct points) | 0.0218 |
| largest gap in dow shares (pct points) | 0.0263 |
| largest gap in month shares (pct points) | 0.0285 |
| largest gap in station shares (pct points) | 0.0078 |
| correlation of per-station mean pickups | 0.9996 |

## Test refits

| | Training + validation, all rows | 2M sample (seed 0) | 2M sample (seed 1) | 2M sample (seed 2) |
|---|---:|---:|---:|---:|
| rows | 11,086,745 | 2,000,000 | 2,000,000 | 2,000,000 |
| mean pickups per station-hour | 1.001 | 1.002 | 0.999 | 1.004 |
| std of pickups | 2.257 | 2.253 | 2.247 | 2.263 |
| share of zero hours (%) | 64.71 | 64.69 | 64.72 | 64.68 |
| share of busy hours, 5+ pickups (%) | 5.868 | 5.856 | 5.844 | 5.895 |
| stations covered | 624 | 624 | 624 | 624 |
| weekend share (%) | 28.64 | 28.63 | 28.57 | 28.60 |
| holiday share (%) | 3.147 | 3.148 | 3.169 | 3.152 |
| MIT term share (%) | 60.37 | 60.40 | 60.38 | 60.31 |
| forecast rainy hours, >0.1 mm (%) | 7.502 | 7.509 | 7.502 | 7.504 |
| mean forecast temperature (°C) | 10.48 | 10.46 | 10.48 | 10.49 |
| missing 1-week lag (%) | 1.038 | 1.031 | 1.029 | 1.039 |

| | 2M sample (seed 0) | 2M sample (seed 1) | 2M sample (seed 2) |
|---|---:|---:|---:|
| largest gap in hour shares (pct points) | 0.0252 | 0.0299 | 0.0304 |
| largest gap in dow shares (pct points) | 0.0429 | 0.0621 | 0.0541 |
| largest gap in month shares (pct points) | 0.0559 | 0.0246 | 0.0307 |
| largest gap in station shares (pct points) | 0.0078 | 0.0096 | 0.0096 |
| correlation of per-station mean pickups | 0.9997 | 0.9994 | 0.9996 |
