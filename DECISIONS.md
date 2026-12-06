# Decisions log

Every judgment call, with the reason. Newest decisions are appended at the end of each section.

## Problem framing
- **D1. Day-ahead horizon.** At midnight, predict pickups for every station and every hour of the next day. Features may only use data available at that midnight (lag ≥ 24 h). *Reason:* rebalancing trucks are planned the night before; using same-day counts would leak information no operator has.
- **D2. Prediction, not causation.** The operator's payoff depends on *knowing* tomorrow's demand, not changing it, so a predictive model is appropriate. The model says nothing about whether moving bikes *causes* more ridership.

## Data
- **D3. Period Jan 2024 – Oct 2026.** Bluebikes changed its file format in 2023; from 2024 on all 34 monthly files share the same 13 columns (verified).
- **D4. Weather = day-ahead forecasts.** Open-Meteo Previous Runs API, `*_previous_day1` (forecast issued the day before). Observed weather is used only for a "perfect forecast" comparison. *Reason:* observed weather is not known the night before. Open-Meteo's "historical forecast" archive was rejected: it stitches together the most recent short-range forecast for each hour, which is close to observed weather.
- **D5. Modeling starts 2024-01-20.** The day-ahead forecast archive is complete from 2024-01-19 12:00 (0 missing hours to 2026-10-31); 2024-01-20 is the first full day. Jan 1–19, 2024 trips are used only to compute lag features.
- **D6. Trip cleaning.** Removed: trips with no start station (5,439), shorter than 1 minute (17,525; false starts / re-docks), longer than 24 h (9,370; lost or unreturned bikes), and rows whose start falls outside the file's month (1,545; re-aggregated so none are double counted). 13,432,748 of 13,465,082 trips kept (99.8%).
- **D7. Weather location.** One point (42.36, −71.09, central Cambridge/Boston) for the whole network. *Reason:* the service area is ~15 km across; city-wide weather drives demand. Limitation: local showers are missed.

## Evaluation design (fixed before seeing results)
- **D8. Splits by time.** Train 2024-01-20 – 2026-03-31; validation 2026-04-01 – 06-30 (tuning, early stopping); test 2026-07-01 – 10-31, evaluated once after settings are frozen. *Reason:* random splits would let the model "predict" the past using neighbouring hours.
- **D9. Rolling-origin checks** for winter coverage: for each month Nov 2025 – Jun 2026, retrain on all earlier data and test on that month. Baselines + LightGBM for all months; the network for 2 months and Poisson regression if time allows.
- **D10. Pre-registered groups** (from training data only): busy station-hours = top 10% of station × hour × weekday/weekend cells by training mean; station groups busy = top 10% of stations by training mean, medium = next 40%, quiet = bottom 50%; peak = weekdays 07:00–09:59 and 16:00–18:59.
- **D11. Metrics.** MAE, Poisson deviance, out-of-sample R² vs each baseline; 95% bootstrap CIs on the difference from the baseline, resampling whole test days; daily top-50 station-hour hit rate; results per station group and at peak.
- **D12. Baselines.** (a) same hour last week; (b) station × hour × weekday mean from training data only. Stations with no training history fall back to the nearest station with history.
- **D13. Censoring is a stated limitation.** Recorded pickups are trips taken, not trips wanted: an empty station records 0. Test labels are censored too, so metrics are optimistic at busy stations. Likely-empty hours (runs of zeros where history expects several) are flagged and analysed separately.

## Models
- **D14. Three models, same features and validation period:** Poisson regression (simple reference), LightGBM with Poisson loss (strong tabular model), PyTorch network with embeddings (tests whether a more complex model helps). Poisson losses because pickups are non-negative counts; plain linear regression would predict negative pickups at night.
- **D15. New stations.** All models also get transferable station features (location, dock capacity, number of stations within 500 m), and the network learns an "unknown station" embedding by randomly masking station IDs in training.
- **D16. Equal tuning budget** per model on a ~2M-row sample of the training period; lag features computed on the full data before sampling. Best setting trained on full data; LightGBM and the network with 3 seeds.
