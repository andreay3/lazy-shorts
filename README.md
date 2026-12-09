# Do "lazy shorts" squeeze on earnings?

Tests whether heavily shorted stocks whose short interest did **not** build into earnings ("lazy
shorts") react better on the print than heavily shorted stocks whose short interest **did** build
("conviction shorts"). Free data only: FINRA short interest, SEC EDGAR, yfinance.

`lazy_shorts.ipynb` runs the study and shows the tables and charts. The code is in the `lazyshorts/` package.

## How to run

```bash
# SEC requires a User-Agent with your contact info. Keep it out of git:
printf 'sec:
  user_agent: "Your Name research you@example.com"
' > config.local.yaml   # gitignored
pip install pandas numpy pyarrow requests pyyaml yfinance statsmodels scikit-learn scipy matplotlib tqdm shap jupyter
jupyter lab lazy_shorts.ipynb          # set PROFILE = "pilot" or "full" in the 2nd cell, then Run All
# headless:
LAZY_PROFILE=pilot jupyter nbconvert --to notebook --execute lazy_shorts.ipynb --ExecutePreprocessor.timeout=-1
```

* `pilot`: about 33 stocks, one per yfinance sector × size bucket (large > $10B, mid $2–10B, small $300M–$2B),
  drawn randomly with a fixed seed. The pilot builds and tests the whole pipeline. Its results check that
  the pipeline works; they are not findings. The draw is saved to `config/pilot_universe.csv` and reused
  on later runs. Set `rebuild_universe: true` to draw again.
* `full`: US industrials by SIC range (`config.yaml → industrials`). The first run downloads the SEC
  submissions JSON for every CIK (about 10k requests at 8/s, roughly 25 min) to read SIC codes.

All settings live in `config.yaml`: SIC ranges, FINRA publication lag, thresholds, date range and the
pilot/full profiles. `config.local.yaml` (gitignored) overrides it, and the `SEC_USER_AGENT` env var also works. Every raw download is cached under `data/raw/` (SEC and
FINRA as gzipped JSON, prices as parquet), so later runs don't call the APIs again.

## Turnover variant (`sort_var`)

`sort_var: turnover` in `config.yaml` (or `LAZY_SORT_VAR=turnover`) reruns the double sort, regressions and findings
with turnover (20-day average volume / shares outstanding, ranked within season) in place of days-to-cover:

* Spreads: Q1a/Q1b = building − not building in low / high turnover, Q1c = Q1a − Q1b, Q2 = low − high turnover,
  Q2b = low & building − high.
* Regressions use `turnover_rank`, `chg_z`, `turnover_rank:chg_z`. Raw turnover is dropped from the controls and
  `dtc_rank` is added.
* The decision tree (Q4) is skipped (`%%dtc_only` cells). The findings link back to the DTC run's Q4.
* Outputs go to `output/<profile>/turnover/`, so the DTC outputs are never overwritten.

The turnover hypothesis came from the pilot tree, so the pilot turnover results are exploratory only.

```bash
LAZY_PROFILE=pilot LAZY_SORT_VAR=turnover jupyter nbconvert --to notebook --execute lazy_shorts.ipynb     --output-dir output/pilot/turnover --output lazy_shorts_turnover.ipynb --ExecutePreprocessor.timeout=-1
```

## Outputs

| path | contents |
|---|---|
| `data/events_<profile>.parquet` | point-in-time event panel |
| `output/findings.md` (full) / `output/pilot/findings.md` | answers to Q1–Q4, limitations |
| `output/[pilot/]figures/*.png` | charts 1–7 (+ optional GBM/SHAP) |
| `output/[pilot/]tables/*.csv` | sample counts, spot checks, sort cells/spreads, regressions, VIF, tree results |

## Code layout

| module | contents |
|---|---|
| `lazyshorts/core.py` | config + profile loading, output paths |
| `lazyshorts/data.py` | throttled/cached SEC, FINRA and yfinance downloads; trading calendar; pilot draw / SIC universe |
| `lazyshorts/panel.py` | point-in-time event panel, look-ahead check, spot checks |
| `lazyshorts/analysis.py` | Part 1 double sorts, Part 2 regressions (two-way clustered), Part 3 `TreeStudy` (walk-forward) |
| `lazyshorts/plots.py` | charts 1–7 (+ SHAP) |
| `lazyshorts/report.py` | `findings.md`, plus a copy with embedded images for the notebook |

Notebook sections: 1 data → 2 panel → 3 checks → 4 double sort (Q1, Q2) → 5 regressions (Q3) → 6 tree (Q4) → 7 findings.

## Point-in-time rules

* A FINRA release counts as public on `settlementDate` + 8 trading days. An event can use it only if it
  was public at least one trading day before the event day. This is asserted for every event.
* Event day: an 8-K accepted at or after 16:00 ET maps to the next trading day. Otherwise it maps to that
  day, or the next trading day if that day isn't one. EDGAR's `acceptanceDateTime` is UTC and is converted
  to New York time.
* Price features use data through t−2. Shares outstanding is the latest value *filed* before the event day.
* Share counts from FINRA and SEC are as of their own date, while yfinance prices and volume are
  split-adjusted. All share counts are converted to today's split-adjusted units with yfinance's split
  history before computing log changes, market cap and turnover.

## Data limitations

* **Survivorship bias.** The SEC ticker list and yfinance only cover names listed today, and delisted
  names are mostly missing. The notebook logs how many universe names have no prices.
* **FINRA revisions.** Revised values (`revisionFlag = "R"`) are kept. They weren't public at the
  original publication date, so this is a small look-ahead bias.
* **Short-interest lag.** Because of the publication lag, the data can't see the last 1–2 weeks of
  shorting before the print.
* **Industry definition.** Industrials are defined by SIC code, which is coarse.
* **No earnings-surprise control.** Free consensus estimates aren't available.
* **Shares outstanding** come from the XBRL `companyconcept` endpoint. It returns the same data as
  `companyfacts`, for one concept at a time, so downloads are much smaller. The concept is
  `dei:EntityCommonStockSharesOutstanding`, with `us-gaap:CommonStockSharesOutstanding` as a fallback,
  summed across share classes.
* `dtc_rank` is ranked within the season, so it includes firms that report later in that season.
  `dtc_rank_pit` ranks against the previous season instead, for a tradeable version of the tree.
* FINRA is matched by symbol, and symbols get reused. For example, RPRX was Repros Therapeutics before it
  was Royalty Pharma. FINRA rows dated before the company's first SEC filing or its first yfinance trading day
  are dropped. This also drops pre-redomicile history for companies that re-registered under a new CIK.
