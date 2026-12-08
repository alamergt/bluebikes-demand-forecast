# Webpage redesign plan

Status: **draft for approval.** Nothing on the webpage changes until this plan is approved. The current page is kept as `docs/v1/index.html`, so the redesign can be compared with it or rolled back.

Goal: the same findings, told as a clear case study. **Can ML forecast Bluebikes demand better than conventional approaches, and where does it actually add value?** Content, models and results do not change. This is presentation only, plus three small descriptive computations from existing data (the heatmap, the station map, the explorer files).

## 1. Principles

- **Short main story, details on demand.** The review said the current page is long, so the main path is 8 sections. Technical detail goes in expandable `<details>` blocks or an appendix. Nothing is deleted.
- **One source of truth for numbers.** A script (`src/build_page.py`) fills every number on the page from `results/`, so no result is typed by hand. A test fails if any number on the page no longer matches the results files.
- **Static by default.** A chart is interactive only where interaction answers a question a reader actually has: tooltips on every chart, plus the explorer. Charts are drawn with inline SVG and a small shared script, with no chart library.
- **Honest scales.** Bar charts start at zero. Small differences are shown as differences with confidence intervals, never by cropping the axis.
- **Exploratory analyses are labeled** wherever they appear: the last-4-weeks baseline, the busy-hour matrix and the look-ahead check.

## 2. Visual identity

- **Colors** (from the brief):
  - Primary blue `#075CB5`, navy `#102238`, backgrounds `#F4F7FA` and white.
  - Green for improvements, amber for limitations.
- **Model colors, the same in every chart:**
  - LightGBM: strong blue `#075CB5`.
  - Neural network and Poisson regression: two lighter blues.
  - The three baselines: three grays.
  - Every chart also has a legend and direct labels, so color is never the only cue.
- **Color check:** six series in two hue families depend on lightness differences. I'll run the colorblind validator on the palette and adjust shades until it passes. Re-coloring the existing matplotlib figures means regenerating them with `src/figures.py`, which reads saved results only.
- **Font:** system font stack (`-apple-system, Segoe UI, Inter, Roboto, …`). Inter is used if installed, with no web-font download.
- **Layout:** no gradients, animations, emojis or card grids. Sticky top navigation, generous whitespace, mobile-first widths.

## 3. Page structure

The brief's 12 sections are merged into 8 main sections plus an appendix, to keep the main story short. Brief section numbers are in brackets.

| # | Section | Main content | Visual | Moved to expandable / appendix |
|---|---|---|---|---|
| 0 | **Hero** | Title "Tomorrow's Bikes", subtitle, one-sentence finding naming the baseline: "LightGBM cuts error 5.6% vs the station × hour × weekday average". Stats: 13.4M trips, 647 stations, −5.6% MAE, −18.4% deviance. Links to methods, results, GitHub | **Station map** of the 647 stations from our own coordinates (no photo) | — |
| 1 | **Problem and decision** [1] | User, decision, outcome, payoff; day-ahead horizon; pickups ≠ demand; umbrella vs rain dance; rebalancing shapes observed pickups | **DAG** (inline SVG): X → Y, decision x₀, payoff Π | — |
| 2 | **Why ML, and the non-AI alternatives** [2] | Rules an operator could use; why interactions defeat hand-written rules; the 3 baselines | **Hour × weekday heatmap** of average pickups (training period, descriptive) | — |
| 3 | **Data and method** [3–5] | Pipeline; unit of observation and target; what is known at midnight vs off limits; chronological split; 4 models; Poisson loss; equal tuning budget; frozen settings; metrics and why | **Pipeline diagram**; **timeline** of train/validation/test with dates and row counts; a two-column "known at midnight / not allowed" list | Feature definitions; data checks 1–4; station activity rule and look-ahead details; hyperparameters; 2M-sample check; metric definitions |
| 4 | **Results** [6] | Main table; gain vs each baseline with 95% CIs; groups; actual vs predicted; winter months | **CI dot plot** (% change in MAE vs each baseline, with intervals); **group bars** (busy / medium / quiet / peak / new, zero-based, horizontal); **actual vs predicted** at one station for one week (static, with tooltips); **rolling months** (small) | Seed spreads; validation results; feature importance (with split-gain caveat); cost and run times |
| 5 | **Where it fails** [8] | Weather (storm table + forecast misses), events, busy leisure days, quiet stations, new stations, censoring; busy-hour confusion matrix with precision/recall/F1 and what false alarms and misses cost an operator | **Daily error chart** with storm, July 4 and regatta annotated; **2×2 confusion matrix** for LightGBM | Full busy-hour table; embedding map |
| 6 | **Understanding the errors** [9] | Learning vs irreducible error; learning curve; more rows vs more informative features; diminishing returns ≠ irreducible; feature importance ≠ contribution | **Learning curve** (zero-based would flatten it to a line, so it is shown as change vs 2M rows, with the y-axis range stated) | — |
| 7 | **Limitations** [10] | Look-aheads (measured); pickups ≠ demand; drop-offs; forecast uncertainty; events; samples; seasons and cities; accuracy ≠ proven savings | Amber-marked list, prominent | Full look-ahead check table |
| 8 | **Conclusion** [11] | Direct answers: does ML win, by how much, where, where simple rules are fine, was complexity worth it, what to test before deployment | — | — |
| A | **Appendix** [7, 12] | Forecast explorer (optional, section 5); reproducibility links (repo, README, data sources, DECISIONS, checks, code, tests) | Explorer | — |

**Visualizations in the brief's priority order:**
1. DAG ✓
2. Timeline ✓
3. CI comparison ✓
4. Groups ✓
5. Actual vs predicted ✓
6. Learning curve ✓
7. Confusion matrix ✓
8. Weather failures ✓ (daily error chart + storm table)
9. Rolling months ✓
10. Explorer (optional)
11. Heatmap ✓
12. Feature importance ✓ (in an expandable block)

**Dropped:** the interactive metric switcher. One table shows all four metrics at once, which is clearer than toggling between them.

## 4. Data requirements

Everything is generated from existing files by `src/build_page.py` into `docs/data/` (JSON):

| Data | Source | New computation? |
|---|---|---|
| Metrics, CIs, groups, busy hours, rolling, learning curve, sample check, look-ahead check | `results/test/*.csv`, `results/rolling/*.csv`, `results/*.csv/md` | No |
| Daily error series | `results/test/daily.csv` | No |
| Actual vs predicted, one station-week | saved test predictions + `meta.parquet` | Extraction only |
| Hour × weekday heatmap | `meta.parquet`, training period | Descriptive mean |
| Station map | `stations.parquet` (coordinates, capacity) | No |
| Explorer (optional) | saved test predictions (LightGBM mean of seeds, average baseline), actuals | Split into one small file per test day (~123 files, about 10 MB in total) |

## 5. The forecast explorer (optional, built last)

- **Readers can:** pick a test date and hour; color stations by actual, predicted or error; click a station to see its 24-hour actual vs LightGBM vs baseline.
- **Labeled** "Historical test-period forecast explorer: saved predictions, not a live service."
- **Data loading:** each day's file loads only when that day is picked.
- **Map:** needs a base map to be readable. Proposal: Leaflet plus free CARTO light tiles (attribution shown, no key). If the tiles fail, stations still show as dots on a plain background. **This adds an outside script and tile requests (decision B).**
- **Skipped** if time is short; the brief allows this.

## 6. Files

- **New:**
  - `src/build_page.py`: results → `docs/data/*.json` + fills numbers into the page template.
  - `docs/template.html`: the page with `{{placeholders}}`.
  - `docs/assets/charts.js`: small shared SVG chart helpers (bars, dots with intervals, lines, heatmap, tooltips).
  - `docs/assets/style.css`.
  - `docs/data/`: generated data files.
  - `tests/test_page.py`.
- **Changed:**
  - `docs/index.html`: generated from the template.
  - `src/figures.py`: new colors, only if static PNGs are kept.
  - README: page build command.
  - DECISIONS: one entry for the redesign.
- **Kept:** `docs/v1/index.html`, a copy of the current page.

## 7. Testing plan

1. **Numbers:** `tests/test_page.py` checks every placeholder was filled and every number on the page appears in the source results (within rounding). Any change in results breaks the test.
2. **Charts:** each chart's data file is checked against its source CSV (row counts, labels, units).
3. **Links and images:** every internal link and image resolves; external links return 200.
4. **Browser:** I open the page in a browser at desktop and phone widths, check for console errors, overlapping labels and working interactions, and fix what I see.
5. **Accessibility:** colorblind palette validation; alt text on every figure; tables or text behind every chart; keyboard focus on interactive elements.
6. **Assignment checklist:** every HW4 requirement is mapped to a section (problem, why ML, data, model choice vs alternatives, unseen-data evaluation, metrics, non-AI comparison, failures, error handling, limitations).
7. **Final grader-view review** written up as a short list: missing requirements, misleading charts, unsupported claims.

## 8. Deployment and rollback

- Built and tested locally; one commit per stage (template and data → charts → explorer → final review).
- **No push without your approval.**
- **Rollback:** `docs/v1/` stays, and the previous version is tagged `webpage-v1` before the first redesign commit.

## 9. Decisions for you

| | Question | My recommendation |
|---|---|---|
| A | 8 main sections plus an appendix instead of 12 | Yes: the review asked for a shorter page |
| B | Explorer with Leaflet and CARTO tiles (outside script, map tiles from a third party) | Build it last, only if time allows |
| C | Hero visual: map of our stations instead of a Bluebikes photo | Yes (no licensing or branding issues) |
| D | Drop the interactive metric switcher | Yes (one table is clearer) |
| E | Numbers filled in by a script, not typed by hand | Yes (fewer errors; a test enforces it) |

## 10. Effort

| Work | Time |
|---|---|
| Page template, build script, data files and number test | ~2–3 h |
| Charts | ~3–4 h |
| Explorer | ~2–3 h (optional) |
| Testing and final review | ~1–2 h |
| **Total** | **About a day without the explorer** |
