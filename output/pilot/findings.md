# Findings: do lazy shorts squeeze on earnings?  (profile: `pilot`)

> **Pilot run.** ~33 stocks across all sectors, ~5 events per sort cell per season. These numbers check that the pipeline works; they are **not** findings. Every pilot stock is still listed today (survivorship).

Sample: **1,153 earnings events**, 33 stocks, 36 seasons
(2017Q4–2026Q3). Counts at each filter step: universe 33, has_finra 33, has_prices 33, has_8k_events 33, events_all_8k_202 2,139, events_in_date_range 1,225, events_one_per_season 1,153, events_with_dtc_car_vol 1,153, final_events 1,153, final_stocks 33.
Look-ahead check: 0 events use a FINRA release published on or after the event day (asserted in the notebook).

## Q1: lazy vs conviction shorts (high-DTC tercile)
* Mean `car_scaled`: lazy +0.004 vs building +0.129.
  Season-level spread -0.018 (NW t = -0.06, 50% of 34 seasons positive): **not significant**.
* Squeeze rate: lazy 15.8% vs building 14.6%;
  spread +0.015 (NW t = 0.40).
* Medians: lazy +0.027, building +0.305.
  Drift `car_2_20`: lazy +0.0039, building +0.0020.
* Robustness: chg_z terciles -0.023 (NW t = -0.08, 44% of 34 seasons positive); quarter change -0.162 (NW t = -0.49, 49% of 35 seasons positive);
  Δ SI % of shares -0.018 (NW t = -0.07, 50% of 36 seasons positive).

![double sort](figures/1_double_sort.png)
![distribution](figures/2_car_distribution.png)
![by season](figures/4_spread_by_season.png)

## Q2: heavily vs lightly shorted
* High − low DTC: +0.011 (NW t = 0.07, 50% of 36 seasons positive): **not significant**.
* High & not building − low DTC: +0.004 (NW t = 0.03, 50% of 34 seasons positive).

![binscatter](figures/3_binscatter.png)

## Q3: does it survive controls?
Short-interest coefficients, (a) alone → (b) with size, momentum, run-up, vol, turnover (t-stats two-way clustered by firm and season):

| term | (a) coef (t) | (b) coef (t) |
|---|---|---|
| dtc_rank | -0.042 (-0.14) | -0.081 (-0.30) |
| chg_z | +0.007 (0.04) | +0.012 (0.07) |
| dtc_rank:chg_z | -0.070 (-0.20) | -0.080 (-0.23) |

The lazy-short story predicts a **negative** `chg_z` slope (and a negative `dtc_rank:chg_z` interaction: building hurts more when DTC is high).
Max VIF 1.63 (vol60), so collinearity among features is mild.
Squeeze logit (FE = year): chg_z +0.334 (t 1.57), dtc_rank +0.210 (t 0.53).
Full tables: `tables/regressions.csv`, `tables/vif.csv`, `tables/correlations.csv`.

![coefficients](figures/5_coefficients.png)

## Q4: can a shallow tree trade it out of sample?
Walk-forward from season 2019Q4 (28 OOS seasons), modal tuned params depth 2, min leaf 50.

| rule | long / short events | hit rate | mean CAR long | mean CAR short | L−S per season (NW t) |
|---|---|---|---|---|---|
| Tree (all features) | 234 / 247 | 52.0% | +0.0072 | +0.0023 | +0.0078 (0.68) |
| Tree, dtc_rank_pit (tradeable rank) | 247 / 244 | 52.1% | +0.0069 | +0.0026 | +0.0075 (0.67) |
| Lazy-cell rule (dtc × chg_z) | 126 / 70 | 46.4% | +0.0031 | +0.0115 | -0.0012 (-0.14) |
| Momentum-only tree | 163 / 93 | 48.8% | +0.0033 | +0.0114 | -0.0056 (-0.62) |
| Always no trade | 0 / 0 | nan% | +nan | +nan | +0.0000 (nan) |

Top OOS permutation importance: turnover, chg_z, chg_z_q. Bootstrap root split most often: turnover (80%).
Dropping momentum → L−S -0.0041 (t -0.44), full-sample root becomes `turnover`.

![tree](figures/6a_tree.png)
![importance](figures/6b_importance_pdp.png)
![oos](figures/7_oos_cumulative.png)

## Limitations
* **Survivorship bias.** The universe comes from SEC's *current* ticker list and yfinance, which mostly lacks delisted names
  (0 universe names had no yfinance prices and were dropped). Pilot stocks are all current listings by construction.
* **FINRA revisions.** The API returns revised values (`revisionFlag = R`, 2.0% of R1 records), which were not
  public at the original publication date: a small look-ahead bias.
* **Short-interest lag.** With settlement + 8 trading days to publication, the median R1 settles 21 calendar days before the
  event, so the final 1–2 weeks of shorting before the print are invisible.
* **Industry definition** is by SIC code (config ranges), which is coarse and can differ from GICS.
* **No earnings-surprise control**: free consensus estimates aren't available, so the surprise is in the error term.
* `dtc_rank` is ranked within the season, including firms that report later in the same season (spec definition); the tree
  is also run with `dtc_rank_pit` (rank vs the previous season) as a tradeable check.
* Item 2.02 8-K acceptance time is a proxy for the release time; intraday acceptances are assigned to that day.
* FINRA matches by symbol, and symbols get reused (e.g. RPRX was Repros Therapeutics before Royalty Pharma). FINRA rows dated before
  the company's first SEC filing or first yfinance trading day are dropped; reuse inside that window would go undetected.
  This also drops pre-redomicile history for companies that re-registered under a new CIK.
