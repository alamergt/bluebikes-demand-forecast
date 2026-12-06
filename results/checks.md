# Verification checks

## Check 1: trip totals vs published ridership (PASS)

| Figure | Our data | Published | Difference |
|---|---|---|---|
| 2024 total trips (all rows in the 12 monthly files) | 4,751,790 | 4,734,042 ([A Better City, *Boosting Bluebikes*, Table 1](https://www.abettercity.org/docs-new/boosting%20bluebikes%20report%20%20%2011%205%2025%20002.pdf); Bluebikes [Wrapped 2024](https://bluebikes.com/blog/wrapped-2024): "4.7M") | +0.37% |
| Sep 2026 trips starting and ending at a dock | 553,638 | 551,735 ([BTS, Docked Bikeshare Trips, September 2026](https://www.bts.gov/newsroom/docked-bikeshare-trips-september-2026)) | +0.34% |

After cleaning (D6), 4,729,180 trips remain for 2024 (−0.10% vs published).
Conclusion: the downloaded files match official ridership to within 0.4%.

## Check 2: baselines recomputed by hand (PASS)
See [`check2_baselines.md`](check2_baselines.md): for MIT at Mass Ave / Amherst St, Tue 2026-09-15 08:00–08:59, an independent recount from the raw files matches the pipeline exactly (actual 20; last week 20; mean over 128 fitting-period Tuesdays 11.8594, with 9 zero Tuesdays counted as zeros). Including Jul–Oct would give 12.2207, which the pipeline does not produce: no leakage.

## Check 3: loss curves before opening the test set (PASS)
![loss curves](figures/loss_curves.png)

- LightGBM: validation loss falls quickly and then flattens; no upturn. Early stopping chose round 1,513.
- Neural network: validation loss is noisy but trends down to its best at epoch 7, then rises slightly (0.153 → 0.157); early stopping restored epoch 7. No steady rise.
- The training curves sit below validation because the printed Poisson loss omits log(y!), so its level depends on the period's demand (D26); the comparison that matters is the shape of the validation curve.
- Settings frozen and committed before any test prediction (DECISIONS.md, "Frozen before the test set").

## Check 4: sanity of the results
Automated in `src/evaluate.py`.
- **Validation: PASS** (baseline MAEs 0.730 vs 0.876; busy-station peak error 2.78 vs 0.34 at quiet stations; predicted/actual totals 0.92–1.00).
- **Test: FAIL on one criterion, explained** (DECISIONS D27, D29). Baseline MAEs 0.834 vs 1.025 (ratio 1.23, pass); busy-station peak error 3.40 vs 0.37 at quiet stations (pass); predicted/actual totals: last-week baseline 1.001, last-4-weeks baseline 0.997, Poisson regression 0.972, LightGBM 0.991, network 1.016, but the all-period average baseline 0.762 (fail). Cause: that baseline averages in winters (1.00 vs 1.23 pickups per station-hour), not a units or time-zone error, since everything else lands within 3% of the total. It led to adding the last-4-weeks baseline.
