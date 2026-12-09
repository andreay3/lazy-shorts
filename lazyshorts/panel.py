"""Point-in-time event panel and the pre-reporting checks.

Rules (no look-ahead):
1. A FINRA release is public on settlementDate + `publication_lag_bdays` trading days; an event can use it only if it
   was public >= `min_trading_days_before_event` trading days before the event day. R1 = latest such release,
   R0 = the one before, RQ = `q_releases` before R1.
2. Revised FINRA values are kept (small look-ahead bias).
3. Price features use data through t-2.
4. Shares outstanding = latest SEC value filed before the event day.

Share units: yfinance Close/Volume are split-adjusted; FINRA/SEC share counts are as of their date. All share counts
are converted to today's split-adjusted units with yfinance's split history.
"""
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import core as C
from . import data as D


def split_factor_at(splits, dates):
    """Product of split ratios strictly after each date (as-of share count -> today's units)."""
    if splits is None or len(splits) == 0:
        return np.ones(len(dates))
    sd, sr = splits.index.values, splits.values
    return np.array([sr[sd > np.datetime64(d)].prod() for d in pd.to_datetime(dates)])


def finra_features(ticker, cik, splits):
    """Per-release short-interest series with change z-scores from the stock's own history."""
    FC = C.CFG["features"]
    f = D.finra_frame(ticker, cik)
    if f.empty:
        return f
    f = f.copy()
    f["si"] = f["currentShortPositionQuantity"].astype(float)
    f["adv"] = f["averageDailyVolumeQuantity"].astype(float)
    f["si_adj"] = f["si"] * split_factor_at(splits, f["settle"])
    f["log_si"] = np.log(f["si_adj"].clip(lower=1.0))
    lag = C.CFG["finra"]["publication_lag_bdays"]
    f["pub_pos"] = [D.add_tdays_pos(d, lag) for d in f["settle"]]
    f["pub_date"] = [D.TD[p] if p < len(D.TD) else d + pd.offsets.BDay(lag) for p, d in zip(f["pub_pos"], f["settle"])]

    ls = f["log_si"].values
    n = len(ls)
    d1 = np.full(n, np.nan)
    d1[1:] = ls[1:] - ls[:-1]
    chg_z = np.full(n, np.nan)
    for k in range(1, n):
        prior = d1[max(1, k - FC["chg_window"]):k]
        prior = prior[~np.isnan(prior)]
        if len(prior) >= FC["chg_min_obs"] and prior.std(ddof=1) > 0:
            chg_z[k] = (d1[k] - prior.mean()) / prior.std(ddof=1)

    q = FC["q_releases"]
    dq = np.full(n, np.nan)
    dq[q:] = ls[q:] - ls[:-q]
    chg_z_q = np.full(n, np.nan)
    for k in range(q, n):
        idx = [k - q * m for m in range(1, FC["q_max_prior"] + 1) if k - q * m >= q]  # non-overlapping changes
        prior = dq[idx]
        prior = prior[~np.isnan(prior)]
        if len(prior) >= FC["q_min_prior"] and prior.std(ddof=1) > 0:
            chg_z_q[k] = (dq[k] - prior.mean()) / prior.std(ddof=1)

    f["d_log_si"] = d1
    f["chg_z"] = np.clip(chg_z, -FC["z_clip"], FC["z_clip"])
    f["d_log_si_q"] = dq
    f["chg_z_q_ts"] = np.clip(chg_z_q, -FC["z_clip"], FC["z_clip"])
    return f


def season_of(event_day):
    """Calendar quarter being reported = the quarter before the event day's quarter."""
    return pd.Timestamp(event_day).to_period("Q") - 1


def build_stock_events(ticker, cik, bench, extra=None):
    """One row per Item 2.02 event: point-in-time short interest, controls and outcomes."""
    FC = C.CFG["features"]
    min_td = C.CFG["finra"]["min_trading_days_before_event"]
    TD = D.TD
    px = D.prices(ticker)
    ev = D.earnings_8ks(int(cik))
    if px is None or ev.empty:
        return pd.DataFrame()
    splits = px["Stock Splits"][px["Stock Splits"] > 0] if "Stock Splits" in px else pd.Series(dtype=float)
    fin = finra_features(ticker, cik, splits)
    sh = D.shares_outstanding(int(cik))
    adj, close, vol = (px[c].reindex(TD) for c in ["Adj Close", "Close", "Volume"])
    r = adj.pct_change(fill_method=None)
    raw_factor = split_factor_at(splits, TD)  # raw price = Close * factor
    spy, bret = D.ETF_RET["SPY"], D.ETF_RET.get(bench)
    P, R, V, CL = adj.values, r.values, vol.values, close.values

    rows = []
    for _, e in ev.iterrows():
        if pd.isna(e["event_day"]):
            continue
        p = int(D.TD_POS[e["event_day"]])
        row = dict(ticker=ticker, cik=int(cik), accession=e["accessionNumber"], accept_et=e["accept_et"],
                   timing=e["timing"], event_day=e["event_day"], event_pos=p, benchmark=bench, **(extra or {}))
        # short interest: R1 = latest release public >= min_td trading days before the event day
        if not fin.empty:
            usable = np.where(fin["pub_pos"].values <= p - min_td)[0]
            if len(usable):
                k = usable[-1]
                R1 = fin.iloc[k]
                row.update(r1_settle=R1["settle"], r1_pub=R1["pub_date"], r1_pub_pos=int(R1["pub_pos"]),
                           r1_revised=R1["revisionFlag"] == "R", si=R1["si"], adv=R1["adv"],
                           dtc=R1["si"] / R1["adv"] if R1["adv"] > 0 else np.nan,
                           d_log_si=R1["d_log_si"], chg_z=R1["chg_z"], d_log_si_q=R1["d_log_si_q"],
                           chg_z_q_ts=R1["chg_z_q_ts"], si_adj=R1["si_adj"],
                           r0_settle=fin["settle"].iloc[k - 1] if k >= 1 else pd.NaT,
                           rq_settle=fin["settle"].iloc[k - FC["q_releases"]] if k >= FC["q_releases"] else pd.NaT,
                           si_adj_r0=fin["si_adj"].iloc[k - 1] if k >= 1 else np.nan)
        # shares outstanding: latest filed strictly before the event day
        s_ok = sh[sh["filed"] < e["event_day"]] if len(sh) else sh
        if len(s_ok):
            s = s_ok.iloc[-1]
            row.update(shares_filed=s["filed"], shares_raw=s["shares"],
                       shares_adj=s["shares"] * split_factor_at(splits, [s["end"]])[0])
        # price features through t-2; outcomes over the event window
        if p - 252 >= 0 and p + 1 < len(TD):
            row["momentum"] = P[p - 21] / P[p - 252] - 1
            row["runup"] = P[p - 2] / P[p - 21] - 1
            w = R[p - 61:p - 1]
            row["vol60"] = np.nanstd(w, ddof=1) if np.isfinite(w).sum() >= 40 else np.nan
            v20, c20 = V[p - 21:p - 1], CL[p - 21:p - 1]
            row["dollar_vol20"] = np.nanmean(c20 * v20)
            row["price_raw"] = CL[p - 2] * raw_factor[p - 2]
            if "shares_adj" in row:
                row["mcap"] = CL[p - 2] * row["shares_adj"]
                row["turnover"] = np.nanmean(v20) / row["shares_adj"]
            win = slice(p - 1, p + 2)
            b = bret if (bret is not None and np.isfinite(bret.values[win]).all()) else spy
            row["bench_used"] = bench if b is bret else "SPY"
            ar, ar_spy = R - b.values, R - spy.values
            if np.isfinite(ar[win]).all():
                row["car"] = ar[win].sum()
                row["car_spy"] = ar_spy[win].sum()
            if p + 20 < len(TD) and np.isfinite(ar[p + 2:p + 21]).all():
                row["car_2_20"] = ar[p + 2:p + 21].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def winsor_by(df, col, by, pct):
    lo = df.groupby(by)[col].transform(lambda x: x.quantile(pct))
    hi = df.groupby(by)[col].transform(lambda x: x.quantile(1 - pct))
    return df[col].clip(lo, hi)


def tercile(x):
    r = x.rank(method="first")
    if r.notna().sum() < 3:
        return pd.Series(np.nan, index=x.index)
    return pd.qcut(r, 3, labels=False)


def build_panel(univ):
    """Build the event panel. Returns (events, filter-step counts, tickers dropped for missing prices)."""
    FC, S = C.CFG["features"], C.CFG["sample"]
    parts, dropped_px = [], []
    counts = dict(universe=len(univ), has_finra=0, has_prices=0, has_8k_events=0)
    for _, u in tqdm(univ.iterrows(), total=len(univ), desc="panel"):
        t = u["ticker"]
        if not D.finra_raw(t)["rows"]:
            continue
        counts["has_finra"] += 1
        if D.prices(t) is None:
            dropped_px.append(t)
            continue
        counts["has_prices"] += 1
        extra = {k: u[k] for k in ["sector", "size_bucket", "sic"] if k in u}
        e = build_stock_events(t, u["cik"], u["benchmark_etf"], extra)
        if len(e):
            counts["has_8k_events"] += 1
            parts.append(e)
    df = pd.concat(parts, ignore_index=True)
    counts["events_all_8k_202"] = len(df)
    end = pd.Timestamp(S["end_date"]) if S["end_date"] else D.LAST_TD
    df = df[(df["event_day"] >= pd.Timestamp(S["start_date"])) & (df["event_day"] <= end)].copy()
    counts["events_in_date_range"] = len(df)
    df["season"] = df["event_day"].apply(season_of).astype(str)
    df = df.sort_values(["ticker", "event_day"]).drop_duplicates(["ticker", "season"], keep="first")
    counts["events_one_per_season"] = len(df)
    df = df[df["car"].notna() & df["dtc"].notna() & df["vol60"].notna()].copy()
    counts["events_with_dtc_car_vol"] = len(df)
    df["fails_liquidity"] = (df["price_raw"] < S["min_price"]) | (df["dollar_vol20"] < S["min_dollar_volume_20d"])
    if C.PCFG["apply_liquidity_filters"]:
        df = df[~df["fails_liquidity"]].copy()
    counts["final_events"] = len(df)
    counts["final_stocks"] = df["ticker"].nunique()

    # cross-sectional features within season
    df["dtc_rank"] = df.groupby("season")["dtc"].rank(pct=True)
    cs_z = df.groupby("season")["d_log_si_q"].transform(lambda x: (x - x.mean()) / x.std(ddof=1))
    df["chg_z_q"] = df["chg_z_q_ts"].fillna(cs_z.clip(-FC["z_clip"], FC["z_clip"]))
    df["chg_z_q_src"] = np.where(df["chg_z_q_ts"].notna(), "own-history",
                                 np.where(cs_z.notna(), "cross-section", None))
    df["si_pct_shares_chg"] = 100 * (df["si_adj"] - df["si_adj_r0"]) / df["shares_adj"]
    df["log_mcap"] = np.log(df["mcap"])
    df["size_t"] = df.groupby("season")["log_mcap"].transform(tercile).map({0: "small", 1: "mid", 2: "large"})
    # tradeable dtc rank: vs the previous season's distribution (no same-season look-ahead)
    seasons = sorted(df["season"].unique())
    prev = dict(zip(seasons[1:], seasons[:-1]))
    dist = {s: np.sort(g.values) for s, g in df.groupby("season")["dtc"]}
    df["dtc_rank_pit"] = [np.searchsorted(dist[prev[s]], v, side="right") / len(dist[prev[s]]) if s in prev else np.nan
                          for s, v in zip(df["season"], df["dtc"])]
    # outcomes
    O = C.CFG["outcome"]
    df["car_scaled"] = df["car"] / (df["vol60"] * np.sqrt(3))
    df["car_scaled_spy"] = df["car_spy"] / (df["vol60"] * np.sqrt(3))
    df["squeeze"] = (df["car_scaled"] > O["squeeze_threshold"]).astype(int)
    df["crash"] = (df["car_scaled"] < O["crash_threshold"]).astype(int)
    for c in ["car", "car_scaled", "car_spy", "car_2_20"]:
        df[c + "_w"] = winsor_by(df, c, "season", FC["winsor_pct"])
    df["year"] = df["event_day"].dt.year
    df = df.reset_index(drop=True)
    df.assign(accept_et=df["accept_et"].astype(str)).to_parquet(C.EVENTS_PATH)
    pd.Series(counts, name="count").to_csv(C.TAB / "sample_counts.csv")
    print(f"saved {len(df):,} events -> {C.EVENTS_PATH.relative_to(C.ROOT)}; "
          f"{len(dropped_px)} universe names dropped for missing yfinance prices {dropped_px[:20]}")
    return df, counts, dropped_px


# ---------------------------------------------------------------- checks
def check_point_in_time(ev):
    """Assert no event uses a FINRA release / shares value published on or after the event day; print diagnostics."""
    min_td = C.CFG["finra"]["min_trading_days_before_event"]
    viol = ev[(ev["r1_pub_pos"] > ev["event_pos"] - min_td) | (ev["r1_pub"] >= ev["event_day"])]
    assert len(viol) == 0, f"{len(viol)} events use a FINRA release not yet public"
    sf = pd.to_datetime(ev["shares_filed"])
    assert (sf[sf.notna()] < ev.loc[sf.notna(), "event_day"]).all(), "shares filed on/after event day"
    lag = (ev["event_day"] - ev["r1_settle"]).dt.days
    out = {
        "FINRA look-ahead violations": len(viol),
        "events without shares outstanding": int(sf.isna().sum()),
        "R1 settle -> event day, median calendar days": lag.median(),
        "R1 settle -> event day, p10 / p90": f"{lag.quantile(.1):.0f} / {lag.quantile(.9):.0f}",
        "R1 is a revised FINRA record": f"{ev['r1_revised'].mean():.1%}",
        "8-K timing": ev["timing"].value_counts().to_dict(),
        "chg_z missing (< 12 prior changes)": f"{ev['chg_z'].isna().mean():.1%}",
        "chg_z_q source": ev["chg_z_q_src"].value_counts(dropna=False).to_dict(),
        "would fail price/$-volume filters": f"{ev['fails_liquidity'].mean():.1%}",
        "benchmark used": ev["bench_used"].value_counts().to_dict(),
    }
    return pd.Series(out, name="value").to_frame(), lag


def spot_checks(ev, univ, n_back=2):
    """CAT, DE, GE, UPS + the smallest sample stock: timestamps, FINRA release used, and the CAR recomputed
    independently from the cached price files."""
    spot = list(C.PCFG["spot_check_tickers"])
    small = ev.sort_values("mcap").drop_duplicates("ticker")["ticker"].iloc[0]
    D.fetch_prices(spot)
    rows = []
    for t in spot + [small]:
        bench = "XLI" if t in spot else univ.set_index("ticker").loc[t, "benchmark_etf"]
        e = build_stock_events(t, D.TICKER2CIK[t], bench)
        e = e[e["event_day"] >= "2024-01-01"].dropna(subset=["car"]).iloc[-n_back]
        s, b = D.prices(t)["Adj Close"], D.prices(e["bench_used"])["Adj Close"]
        d = s.index.get_loc(e["event_day"])
        days = s.index[d - 1:d + 2]
        rs, rb = s.pct_change().loc[days], b.pct_change().loc[days]
        rows.append(dict(ticker=t, accepted_ET=str(e["accept_et"])[:19], timing=e["timing"],
                         event_day=e["event_day"].date(), window=f"{days[0].date()}..{days[-1].date()}",
                         r1_settle=e["r1_settle"].date(), r1_published=e["r1_pub"].date(),
                         r0_settle=e["r0_settle"].date(), dtc=e["dtc"], d_log_si=e["d_log_si"],
                         car_pipeline=e["car"], car_by_hand=(rs - rb).sum(), bench=e["bench_used"]))
    out = pd.DataFrame(rows)
    assert np.allclose(out["car_pipeline"], out["car_by_hand"], atol=1e-10), "CAR mismatch"
    assert (pd.to_datetime(out["r1_published"]) < pd.to_datetime(out["event_day"])).all()
    out.to_csv(C.TAB / "spot_checks.csv", index=False)
    return out
