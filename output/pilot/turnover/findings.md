# Findings: does short-interest building matter more for low-turnover stocks?  (profile: `pilot`, sort: turnover)

> **Pilot run, exploratory only.** ~33 stocks, ~5 events per sort cell per season. This turnover hypothesis was chosen *after* seeing the pilot decision tree (which split on turnover, then chg_z), so the pilot cannot test it: these numbers are in-sample and exploratory. Every pilot stock is still listed today (survivorship).

Same pipeline as the DTC run, but the level sort uses **turnover** (20-day average volume / shares outstanding),
ranked within season (`turnover_rank`), instead of days-to-cover. Building = `chg_z` > 0, not building = `chg_z` ≤ 0.

Sample: **1,153 earnings events** with turnover, 33 stocks, 36 seasons
(2017Q4–2026Q3). Counts at each filter step: universe 33, has_finra 33, has_prices 33, has_8k_events 33, events_all_8k_202 2,139, events_in_date_range 1,225, events_one_per_season 1,153, events_with_dtc_car_vol 1,153, final_events 1,153, final_stocks 33;
then 0 events dropped for missing turnover.
Look-ahead check: 0 events use a FINRA release published on or after the event day (asserted in the notebook).

**corr(turnover_rank, dtc_rank)** = +0.06 pooled (+0.06 average within season).

## Q1: does building help in low-turnover stocks and hurt in high-turnover stocks?
Thesis: Q1a > 0, Q1b < 0, so Q1c = Q1a − Q1b > 0.

| | building | not building |
|---|---|---|
| low turnover, mean `car_scaled` | +0.325 | +0.232 |
| high turnover, mean `car_scaled` | -0.279 | -0.012 |
| low turnover, squeeze rate | 18.6% | 16.2% |
| high turnover, squeeze rate | 9.6% | 11.3% |
| low turnover, median `car_scaled` | +0.333 | +0.142 |
| high turnover, median `car_scaled` | -0.029 | -0.075 |

* Q1a low turnover, building − not building: +0.235 (NW t = 0.92, 53% of 34 seasons positive): **not significant**.
* Q1b high turnover, building − not building: -0.279 (NW t = -1.63, 44% of 34 seasons positive): **not significant**.
* Q1c interaction (Q1a − Q1b): +0.513 (NW t = 1.87, 59% of 34 seasons positive): **marginal (10%)**.
* Squeeze-rate spreads: Q1a +0.052 (NW t = 1.52, 59% of 34 seasons positive); Q1b -0.002 (NW t = -0.08, 29% of 34 seasons positive); Q1c +0.054 (NW t = 1.12, 56% of 34 seasons positive).
* Robustness (Q1c): chg_z terciles +0.440 (NW t = 1.06, 62% of 34 seasons positive); quarter change +0.431 (NW t = 1.86, 60% of 35 seasons positive);
  Δ SI % of shares +0.561 (NW t = 1.74, 64% of 36 seasons positive). Within size terciles: `tables/sort_spreads_size.csv`.

![double sort](figures/1_double_sort.png)
![distribution](figures/2_car_distribution.png)
![by season](figures/4_spread_by_season.png)

## Q2: low- vs high-turnover stocks
* Low − high turnover (all): +0.350 (NW t = 2.38, 67% of 36 seasons positive): **significant at 5%**.
* Low turnover & building − high turnover (all): +0.556 (NW t = 3.27, 74% of 34 seasons positive).

![binscatter](figures/3_binscatter.png)

## Q3: does it survive controls (including days-to-cover)?
Controls: log market cap, momentum, run-up, 60-day vol and `dtc_rank` (raw turnover is dropped because it is the sort
variable). `turnover_rank` and `dtc_rank` stay on their 0–1 rank scale; other controls are per 1 SD. t-stats two-way
clustered by firm and season.

| term | (a) coef (t) | (b) coef (t) |
|---|---|---|
| turnover_rank | -0.762 (-4.36) | -0.891 (-4.59) |
| chg_z | +0.170 (0.98) | +0.180 (1.01) |
| turnover_rank:chg_z | -0.348 (-1.31) | -0.373 (-1.33) |
| dtc_rank | – | -0.006 (-0.02) |

The turnover thesis predicts a **negative** `turnover_rank:chg_z` coefficient (building helps more when turnover is low).
Max VIF 1.42 (vol60), so collinearity among features is mild.
Squeeze logit (FE = year): turnover_rank:chg_z -0.188 (t -0.52), turnover_rank -0.621 (t -1.58), dtc_rank +0.268 (t 0.67).
Full tables: `tables/regressions.csv`, `tables/vif.csv`, `tables/correlations.csv`.

![coefficients](figures/5_coefficients.png)

## Q4: decision tree
Not re-run for the turnover sort. See the DTC run's Q4 results in [`../findings.md`](../findings.md).

## Limitations
* **Hypothesis chosen after looking.** The turnover × building idea comes from the pilot decision tree, so pilot results
  are exploratory; only out-of-sample data (e.g. the full industrials run) can test it.
* **Survivorship bias.** The universe comes from SEC's *current* ticker list and yfinance, which mostly lacks delisted names
  (0 universe names had no yfinance prices and were dropped). Pilot stocks are all current listings by construction.
* **Turnover denominator.** Shares outstanding is the latest SEC value filed before the event, so it can be up to a quarter stale.
* **FINRA revisions.** The API returns revised values (`revisionFlag = R`, 2.0% of R1 records), which were not
  public at the original publication date: a small look-ahead bias.
* **Short-interest lag.** With settlement + 8 trading days to publication, the median R1 settles 21 calendar days before the
  event, so the final 1–2 weeks of shorting before the print are invisible.
* **Industry definition** is by SIC code (config ranges), which is coarse and can differ from GICS.
* **No earnings-surprise control**: free consensus estimates aren't available, so the surprise is in the error term.
* `turnover_rank` (like `dtc_rank`) is ranked within the season, including firms that report later in the same season.
* Item 2.02 8-K acceptance time is a proxy for the release time; intraday acceptances are assigned to that day.
* FINRA matches by symbol, and symbols get reused. FINRA rows dated before the company's first SEC filing or first
  yfinance trading day are dropped; reuse inside that window would go undetected.
