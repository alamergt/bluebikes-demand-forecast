# Verification checks

## Check 1: trip totals vs published ridership (PASS)

| Figure | Our data | Published | Difference |
|---|---|---|---|
| 2024 total trips (all rows in the 12 monthly files) | 4,751,790 | 4,734,042 ([A Better City, *Boosting Bluebikes*, Table 1](https://www.abettercity.org/docs-new/boosting%20bluebikes%20report%20%20%2011%205%2025%20002.pdf); Bluebikes [Wrapped 2024](https://bluebikes.com/blog/wrapped-2024): "4.7M") | +0.37% |
| Sep 2026 trips starting and ending at a dock | 553,638 | 551,735 ([BTS, Docked Bikeshare Trips, September 2026](https://www.bts.gov/newsroom/docked-bikeshare-trips-september-2026)) | +0.34% |

After cleaning (D6), 4,729,180 trips remain for 2024 (−0.10% vs published).
Conclusion: the downloaded files match official ridership to within 0.4%.
