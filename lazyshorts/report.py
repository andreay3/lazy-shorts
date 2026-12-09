"""findings.md: key numbers filled in from the results, so it stays in sync with whichever profile ran."""
import base64
import re

from . import core as C
from .analysis import HL_KEY, HNL_KEY, LAZY_KEY, SI_TERMS


def _sp(tab, spread, outcome="mean car_scaled"):
    r = tab.loc[(spread, outcome)]
    return f"{r['mean']:+.3f} (NW t = {r['t']:.2f}, {r['share_pos']:.0%} of {int(r['n'])} seasons positive)"


def _verdict(t):
    return "significant at 5%" if abs(t) >= 1.96 else ("marginal (10%)" if abs(t) >= 1.645 else "not significant")


def findings_markdown(ev, counts, dropped_px, lag_days, sorts, reg, ts):
    S, hi = sorts["spreads"], sorts["cells"].loc["high"]
    q1, q1s, q2 = S.loc[(LAZY_KEY, "mean car_scaled")], S.loc[(LAZY_KEY, "squeeze rate")], S.loc[(HL_KEY, "mean car_scaled")]
    ra, rb = reg["models"]["(a) SI only"], reg["models"]["(b) + controls"]
    lg = reg["logit"]
    logit_line = (f"Squeeze logit (FE = {reg['logit_fe']}): chg_z {lg.loc['chg_z', 'coef']:+.3f} (t {lg.loc['chg_z', 't']:.2f}), "
                  f"dtc_rank {lg.loc['dtc_rank', 'coef']:+.3f} (t {lg.loc['dtc_rank', 't']:.2f}).") if lg is not None \
        else "Squeeze logit did not converge (too few squeezes for the fixed effects)."
    vif = reg["vif"]
    pilot = C.PROFILE == "pilot"
    pilot_note = ("\n> **Pilot run.** ~33 stocks across all sectors, ~5 events per sort cell per season. These numbers check "
                  "that the pipeline works; they are **not** findings. Every pilot stock is still listed today (survivorship).\n"
                  if pilot else "")
    oos_rows = "\n".join(
        f"| {k} | {r.n_long:.0f} / {r.n_short:.0f} | {r.hit_rate:.1%} | {r.mean_car_long:+.4f} | {r.mean_car_short:+.4f} "
        f"| {r.ls_mean_per_season:+.4f} ({r.ls_nw_t:.2f}) |" for k, r in ts.oos.iterrows())
    reg_rows = "\n".join(f"| {k} | {ra.loc[k, 'coef']:+.3f} ({ra.loc[k, 't']:.2f}) | {rb.loc[k, 'coef']:+.3f} ({rb.loc[k, 't']:.2f}) |"
                         for k in SI_TERMS)
    tree_row = ts.oos.loc["Tree (all features)"]
    return f"""# Findings: do lazy shorts squeeze on earnings?  (profile: `{C.PROFILE}`)
{pilot_note}
Sample: **{len(ev):,} earnings events**, {ev.ticker.nunique()} stocks, {ev.season.nunique()} seasons
({ev.season.min()}–{ev.season.max()}). Counts at each filter step: {', '.join(f'{k} {v:,}' for k, v in counts.items())}.
Look-ahead check: 0 events use a FINRA release published on or after the event day (asserted in the notebook).

## Q1: lazy vs conviction shorts (high-DTC tercile)
* Mean `car_scaled`: lazy {hi.loc['not_building', 'mean_car_scaled']:+.3f} vs building {hi.loc['building', 'mean_car_scaled']:+.3f}.
  Season-level spread {_sp(S, LAZY_KEY)}: **{_verdict(q1['t'])}**.
* Squeeze rate: lazy {hi.loc['not_building', 'squeeze_rate']:.1%} vs building {hi.loc['building', 'squeeze_rate']:.1%};
  spread {q1s['mean']:+.3f} (NW t = {q1s['t']:.2f}).
* Medians: lazy {hi.loc['not_building', 'median_car_scaled']:+.3f}, building {hi.loc['building', 'median_car_scaled']:+.3f}.
  Drift `car_2_20`: lazy {hi.loc['not_building', 'mean_car_2_20']:+.4f}, building {hi.loc['building', 'mean_car_2_20']:+.4f}.
* Robustness: chg_z terciles {_sp(sorts['spreads_terciles'], LAZY_KEY)}; quarter change {_sp(sorts['spreads_quarter'], LAZY_KEY)};
  Δ SI % of shares {_sp(sorts['spreads_pct_shares'], LAZY_KEY)}.

![double sort](figures/1_double_sort.png)
![distribution](figures/2_car_distribution.png)
![by season](figures/4_spread_by_season.png)

## Q2: heavily vs lightly shorted
* High − low DTC: {_sp(S, HL_KEY)}: **{_verdict(q2['t'])}**.
* High & not building − low DTC: {_sp(S, HNL_KEY)}.

![binscatter](figures/3_binscatter.png)

## Q3: does it survive controls?
Short-interest coefficients, (a) alone → (b) with size, momentum, run-up, vol, turnover (t-stats two-way clustered by firm and season):

| term | (a) coef (t) | (b) coef (t) |
|---|---|---|
{reg_rows}

The lazy-short story predicts a **negative** `chg_z` slope (and a negative `dtc_rank:chg_z` interaction: building hurts more when DTC is high).
Max VIF {vif.max():.2f} ({vif.idxmax()}), so collinearity among features is {'mild' if vif.max() < 5 else 'material'}.
{logit_line}
Full tables: `tables/regressions.csv`, `tables/vif.csv`, `tables/correlations.csv`.

![coefficients](figures/5_coefficients.png)

## Q4: can a shallow tree trade it out of sample?
Walk-forward from season {ts.wf['Tree (all features)'].season.min()} ({tree_row['oos_seasons']:.0f} OOS seasons), modal tuned params depth {ts.best[0]}, min leaf {ts.best[1]}.

| rule | long / short events | hit rate | mean CAR long | mean CAR short | L−S per season (NW t) |
|---|---|---|---|---|---|
{oos_rows}

Top OOS permutation importance: {', '.join(ts.perm.index[:3])}. Bootstrap root split most often: {ts.boot['root_split_share'].idxmax()} ({ts.boot['root_split_share'].max():.0%}).
Dropping momentum → L−S {ts.drop.loc['drop momentum', 'ls_mean_per_season']:+.4f} (t {ts.drop.loc['drop momentum', 'ls_nw_t']:.2f}), full-sample root becomes `{ts.drop.loc['drop momentum', 'full_sample_root']}`.

![tree](figures/6a_tree.png)
![importance](figures/6b_importance_pdp.png)
![oos](figures/7_oos_cumulative.png)

## Limitations
* **Survivorship bias.** The universe comes from SEC's *current* ticker list and yfinance, which mostly lacks delisted names
  ({len(dropped_px)} universe names had no yfinance prices and were dropped). {'Pilot stocks are all current listings by construction.' if pilot else ''}
* **FINRA revisions.** The API returns revised values (`revisionFlag = R`, {ev['r1_revised'].mean():.1%} of R1 records), which were not
  public at the original publication date: a small look-ahead bias.
* **Short-interest lag.** With settlement + 8 trading days to publication, the median R1 settles {lag_days.median():.0f} calendar days before the
  event, so the final 1–2 weeks of shorting before the print are invisible.
* **Industry definition** is by SIC code (config ranges), which is coarse and can differ from GICS.
* **No earnings-surprise control**: free consensus estimates aren't available, so the surprise is in the error term.
* `dtc_rank` is ranked within the season, including firms that report later in the same season (spec definition); the tree
  is also run with `dtc_rank_pit` (rank vs the previous season) as a tradeable check.
* Item 2.02 8-K acceptance time is a proxy for the release time; intraday acceptances are assigned to that day.
* FINRA matches by symbol, and symbols get reused (e.g. RPRX was Repros Therapeutics before Royalty Pharma). FINRA rows dated before
  the company's first SEC filing or first yfinance trading day are dropped; reuse inside that window would go undetected.
  This also drops pre-redomicile history for companies that re-registered under a new CIK.
"""


def write_findings(md):
    path = C.OUT / "findings.md"
    path.write_text(md, encoding="utf-8")
    return path


def embed_images(md):
    """Inline the figure PNGs as base64 so the markdown renders inside the notebook (relative paths don't)."""
    def sub(m):
        p = C.OUT / m.group(2)
        if not p.exists():
            return m.group(0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f"![{m.group(1)}](data:image/png;base64,{b64})"
    return re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", sub, md)
