"""Data access: throttled + cached SEC / FINRA / yfinance downloads, trading calendar, universe."""
import gzip
import json
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tqdm.auto import tqdm

from . import core as C

# trading calendar + ETF returns, set by load_market()
TD = TD_POS = LAST_TD = None
ETF_RET, ETF_FIRST = {}, {}
CT = TICKER2CIK = None


# ---------------------------------------------------------------- HTTP helpers
class Throttle:
    def __init__(self, per_sec):
        self.dt, self.t = 1.0 / per_sec, 0.0

    def wait(self):
        d = self.t + self.dt - time.monotonic()
        if d > 0:
            time.sleep(d)
        self.t = time.monotonic()


_SEC = _SEC_THR = _FINRA = _FINRA_THR = None


def _sessions():
    global _SEC, _SEC_THR, _FINRA, _FINRA_THR
    if _SEC is None:
        _SEC = requests.Session()
        _SEC.headers.update({"User-Agent": C.CFG["sec"]["user_agent"], "Accept-Encoding": "gzip, deflate"})
        _SEC_THR = Throttle(C.CFG["sec"]["max_requests_per_second"])
        _FINRA = requests.Session()
        _FINRA_THR = Throttle(C.CFG["finra"]["requests_per_second"])


def read_cache(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write_cache(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(text)


def sec_get_json(url, cache_path):
    """GET a SEC JSON endpoint with throttling + gzip disk cache. A 404 is cached as null."""
    if cache_path.exists():
        return read_cache(cache_path)
    _sessions()
    for attempt in range(6):
        _SEC_THR.wait()
        try:
            r = _SEC.get(url, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            write_cache(cache_path, "null")
            return None
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(2 ** attempt + 1)
            continue
        r.raise_for_status()
        write_cache(cache_path, r.text)
        return r.json()
    raise RuntimeError(f"SEC request failed: {url}")


# ---------------------------------------------------------------- prices + calendar
_PX_CACHE = {}


def _px_dir():
    return C.RAW / "prices"


def _failed_set():
    p = _px_dir() / "_failed.json"
    return set(json.loads(p.read_text())) if p.exists() else set()


def fetch_prices(tickers, force=False):
    """Download daily OHLCV + splits from yfinance; one parquet per ticker. Returns tickers with no data."""
    failed = set() if C.CFG["prices"]["retry_failed"] else _failed_set()
    todo = [t for t in dict.fromkeys(tickers)
            if (force or not (_px_dir() / f"{t}.parquet").exists()) and t not in failed]
    new_failed = set()
    for i in tqdm(range(0, len(todo), 40), desc="yfinance", disable=not todo):
        batch = todo[i:i + 40]
        data = pd.DataFrame()
        for attempt in range(3):
            try:
                data = yf.download(batch, start=C.CFG["prices"]["history_start"], auto_adjust=False,
                                   actions=True, group_by="ticker", progress=False, threads=True)
                break
            except Exception as e:
                print("retry", attempt, e)
                time.sleep(5)
        for t in batch:
            try:
                sub = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                sub = sub.dropna(subset=["Close"])
            except KeyError:
                sub = pd.DataFrame()
            if len(sub) == 0:
                new_failed.add(t)
                continue
            sub = sub.copy()
            sub.index = pd.to_datetime(sub.index).tz_localize(None)
            sub.to_parquet(_px_dir() / f"{t}.parquet")
            _PX_CACHE.pop(t, None)
        time.sleep(1)
    if new_failed:
        (_px_dir() / "_failed.json").write_text(json.dumps(sorted(_failed_set() | new_failed)))
    return new_failed


def prices(t):
    if t not in _PX_CACHE:
        p = _px_dir() / f"{t}.parquet"
        _PX_CACHE[t] = pd.read_parquet(p) if p.exists() else None
    return _PX_CACHE[t]


def ret_series(t):
    p = prices(t)
    return None if p is None else p["Adj Close"].reindex(TD).pct_change(fill_method=None)


def load_market():
    """Trading calendar from SPY; returns for SPY, XLI and (pilot) the sector ETFs; SEC ticker map."""
    global TD, TD_POS, LAST_TD, CT, TICKER2CIK
    etfs = ["SPY", "XLI"] + (list(C.PCFG["sectors"].values()) if C.PROFILE == "pilot" else [])
    fetch_prices(etfs)
    TD = prices("SPY").index
    TD_POS = pd.Series(np.arange(len(TD)), index=TD)
    LAST_TD = TD[-1]
    for e in etfs:
        ETF_RET[e] = ret_series(e)
        ETF_FIRST[e] = prices(e).index[0]
    CT = pd.DataFrame(sec_get_json(C.CFG["sec"]["company_tickers_url"], C.RAW / "sec" / "company_tickers.json.gz")).T
    CT["cik"] = CT["cik_str"].astype(int)
    CT["ticker"] = CT["ticker"].str.upper()
    TICKER2CIK = dict(zip(CT["ticker"], CT["cik"]))
    print(f"trading calendar {TD[0].date()} .. {LAST_TD.date()} ({len(TD)} days); "
          f"{len(CT):,} SEC tickers; ETF first dates: " + ", ".join(f"{e} {d.date()}" for e, d in ETF_FIRST.items()))


def td_pos_on_or_after(d):
    return int(TD.searchsorted(pd.Timestamp(d), side="left"))


def add_tdays_pos(d, n):
    """Trading-day position of date d plus n trading days (d itself counts as day 0)."""
    return td_pos_on_or_after(d) + n


# ---------------------------------------------------------------- SEC
def submissions(cik):
    return sec_get_json(C.CFG["sec"]["submissions_url"].format(cik=cik),
                        C.RAW / "sec" / "submissions" / f"CIK{cik:010d}.json.gz")


def filings_frame(cik, since="2017-06-01"):
    d = submissions(cik)
    if not d:
        return pd.DataFrame()
    frames = [pd.DataFrame(d["filings"]["recent"])]
    for f in d["filings"].get("files", []):
        if f["filingTo"] >= since:
            x = sec_get_json(C.CFG["sec"]["submissions_file_url"].format(name=f["name"]),
                             C.RAW / "sec" / "submissions" / (f["name"] + ".gz"))
            if x:
                frames.append(pd.DataFrame(x))
    return pd.concat(frames, ignore_index=True)


def cik_first_filing(cik):
    d = submissions(int(cik))
    if not d:
        return pd.NaT
    dates = list(d["filings"]["recent"]["filingDate"]) + [f["filingFrom"] for f in d["filings"].get("files", [])]
    return pd.to_datetime(min(dates)) if dates else pd.NaT


def event_day_from_accept(ts_et):
    """Accepted >= 16:00 ET -> next trading day; otherwise that day (next trading day if it isn't one)."""
    d = pd.Timestamp(ts_et.date())
    after_close = (ts_et.hour, ts_et.minute) >= (16, 0)
    i = TD.searchsorted(d, side="right" if after_close else "left")
    return TD[i] if i < len(TD) else pd.NaT


def earnings_8ks(cik):
    """8-K filings with Item 2.02: ET acceptance time, timing bucket and event day."""
    df = filings_frame(cik)
    if df.empty:
        return df
    items = df["items"].fillna("").str.split(",").apply(lambda L: [s.strip() for s in L])
    m = df["form"].isin(C.CFG["sec"]["earnings_forms"]) & items.apply(lambda L: C.CFG["sec"]["earnings_item"] in L)
    e = df.loc[m, ["accessionNumber", "form", "filingDate", "acceptanceDateTime", "items"]].copy()
    # acceptanceDateTime is UTC ("...Z"); convert to New York time
    e["accept_et"] = pd.to_datetime(e["acceptanceDateTime"], utc=True).dt.tz_convert("America/New_York")
    hm = e["accept_et"].dt.hour * 60 + e["accept_et"].dt.minute
    e["timing"] = np.select([hm >= 16 * 60, hm < 9 * 60 + 30], ["after_close", "pre_open"], "intraday")
    e["event_day"] = e["accept_et"].apply(event_day_from_accept)
    e["cik"] = cik
    return e.drop_duplicates("accessionNumber").sort_values("accept_et").reset_index(drop=True)


def shares_outstanding(cik):
    """dei:EntityCommonStockSharesOutstanding (fallback us-gaap:CommonStockSharesOutstanding), one row per filing,
    summed across share classes at the filing's latest 'end' date."""
    for tax, concept in [("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding")]:
        j = sec_get_json(C.CFG["sec"]["shares_concept_url"].format(cik=cik, taxonomy=tax, concept=concept),
                         C.RAW / "sec" / "shares" / f"CIK{cik:010d}_{concept}.json.gz")
        if j and "shares" in j.get("units", {}):
            r = pd.DataFrame(j["units"]["shares"])
            r["filed"] = pd.to_datetime(r["filed"])
            r["end"] = pd.to_datetime(r["end"])
            r = r[r["val"] > 0]
            r = r[r["end"] == r.groupby("accn")["end"].transform("max")].drop_duplicates(["accn", "val"])
            g = r.groupby("accn").agg(filed=("filed", "min"), end=("end", "max"), shares=("val", "sum"))
            g["source"] = f"{tax}:{concept}"
            return g.sort_values("filed").reset_index()
    return pd.DataFrame(columns=["accn", "filed", "end", "shares", "source"])


# ---------------------------------------------------------------- FINRA
def _finra_query(symbol):
    _sessions()
    rows, offset, lim = [], 0, C.CFG["finra"]["page_limit"]
    while True:
        body = {"limit": lim, "offset": offset,
                "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": symbol}]}
        for attempt in range(6):
            _FINRA_THR.wait()
            try:
                r = _FINRA.post(C.CFG["finra"]["url"], json=body, timeout=60,
                                headers={"Accept": "application/json", "Content-Type": "application/json"})
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt + 1)
                continue
            break
        r.raise_for_status()
        page = r.json() if (r.status_code != 204 and r.text.strip()) else []
        rows += page
        total = int(r.headers.get("record-total") or 0)
        offset += lim
        if not page or offset >= total:
            return rows


def finra_raw(ticker):
    """Cached raw FINRA rows. Tries symbol variants for share classes (BRK-B -> BRK.B)."""
    path = C.RAW / "finra" / f"{ticker}.json.gz"
    if path.exists():
        return read_cache(path)
    variants = list(dict.fromkeys([ticker.replace("-", "."), ticker.replace("-", " "),
                                   ticker.replace("-", "/"), ticker]))
    out = {"ticker": ticker, "symbol_used": None, "rows": []}
    for v in variants:
        rows = _finra_query(v)
        if rows:
            out = {"ticker": ticker, "symbol_used": v, "rows": rows}
            break
    write_cache(path, json.dumps(out))
    return out


def symbol_owner_since(ticker, cik):
    """FINRA matches by symbol, and symbols get reused (RPRX was Repros Therapeutics before Royalty Pharma).
    Rows before the company's first SEC filing or its first yfinance trading day belong to someone else."""
    cut = [cik_first_filing(cik)] if cik is not None else []
    px = prices(ticker)
    if px is not None and px.index[0] > pd.Timestamp(C.CFG["prices"]["history_start"]) + pd.Timedelta(days=7):
        cut.append(px.index[0])
    cut = [c for c in cut if pd.notna(c)]
    return max(cut) if cut else pd.NaT


def finra_frame(ticker, cik=None):
    raw = finra_raw(ticker)
    if not raw["rows"]:
        return pd.DataFrame()
    df = pd.DataFrame(raw["rows"])
    df["settle"] = pd.to_datetime(df["settlementDate"])
    df["is_rev"] = df["revisionFlag"].eq("R")
    # one row per settlement date; prefer the revised record when both exist
    df = df.sort_values(["settle", "is_rev"]).drop_duplicates("settle", keep="last").reset_index(drop=True)
    since = symbol_owner_since(ticker, cik)
    if pd.notna(since):
        df = df[df["settle"] >= since].reset_index(drop=True)
    return df[["settle", "symbolCode", "issueName", "currentShortPositionQuantity", "averageDailyVolumeQuantity",
               "daysToCoverQuantity", "revisionFlag", "stockSplitFlag"]]


# ---------------------------------------------------------------- universe
def yf_info(t):
    path = C.RAW / "yf_info" / f"{t}.json"
    if path.exists():
        return json.loads(path.read_text())
    info = {}
    for attempt in range(3):
        try:
            info = yf.Ticker(t).info or {}
            break
        except Exception:
            time.sleep(3 * (attempt + 1))
    keep = {k: info.get(k) for k in ["sector", "industry", "marketCap", "quoteType", "exchange", "longName", "country"]}
    path.write_text(json.dumps(keep))
    return keep


def screen_cell(sector, lo, hi):
    """yfinance screener: US-listed equities in one sector and market-cap range (cached)."""
    from yfinance import EquityQuery as Q
    path = C.RAW / "yf_screen" / f"{sector.replace(' ', '_')}_{lo}_{hi}.json"
    if path.exists():
        return json.loads(path.read_text())
    cap = Q("btwn", ["intradaymarketcap", lo, hi]) if hi else Q("gt", ["intradaymarketcap", lo])
    q = Q("and", [Q("eq", ["sector", sector]), cap, Q("eq", ["region", "us"]),
                  Q("is-in", ["exchange"] + C.PCFG["screen_exchanges"])])
    quotes, offset = [], 0
    while True:
        r = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
        page = r.get("quotes", [])
        quotes += [{"symbol": x["symbol"], "marketCap": x.get("marketCap"), "exchange": x.get("exchange"),
                    "quoteType": x.get("quoteType"), "name": x.get("longName") or x.get("shortName")} for x in page]
        offset += 250
        if len(page) < 250 or offset >= r.get("total", 0):
            break
        time.sleep(1)
    path.write_text(json.dumps(quotes))
    return quotes


def _n_earnings_8ks_since(cik, since="2018-01-01"):
    e = earnings_8ks(cik)
    return 0 if e.empty else int((e["accept_et"].dt.tz_localize(None) >= pd.Timestamp(since)).sum())


def build_pilot_universe():
    """One random stock per sector x size cell (fixed seed). Redraw within the cell until a stock has a CIK,
    a matching info['sector'], FINRA history (same issuer) back to Dec 2017 and >= 8 Item 2.02 8-Ks since 2018."""
    P = C.PCFG
    rng = np.random.default_rng(P["seed"])
    rows, log = [], []
    for sector, etf in P["sectors"].items():
        for bucket, (lo, hi) in P["size_buckets"].items():
            cands = [c for c in screen_cell(sector, lo, hi) if c.get("quoteType") == "EQUITY"]
            chosen, tried = None, 0
            for j in rng.permutation(len(cands)):
                c = cands[j]
                t = c["symbol"].upper()
                tried += 1
                cik = TICKER2CIK.get(t)
                if cik is None:
                    log.append((sector, bucket, t, "no CIK"))
                    continue
                info = yf_info(t)
                if info.get("sector") != sector:
                    log.append((sector, bucket, t, f"info sector={info.get('sector')}"))
                    continue
                mc = info.get("marketCap") or c.get("marketCap")
                if not mc or mc < lo or (hi and mc >= hi):
                    log.append((sector, bucket, t, f"mcap {mc}"))
                    continue
                n8k = _n_earnings_8ks_since(cik)
                if n8k < P["min_8k_events"]:
                    log.append((sector, bucket, t, f"only {n8k} Item 2.02 8-Ks"))
                    continue
                fetch_prices([t])
                f = finra_frame(t, cik)
                if f.empty or f["settle"].min() > pd.Timestamp(P["finra_start_by"]):
                    log.append((sector, bucket, t, "FINRA history (same issuer) too short"))
                    continue
                chosen = dict(ticker=t, cik=cik, sector=sector, size_bucket=bucket, market_cap=mc,
                              name=info.get("longName") or c.get("name"), benchmark_etf=etf, n_8k_202=n8k,
                              finra_first=f["settle"].min().date(), finra_name_first=f["issueName"].iloc[0],
                              finra_name_last=f["issueName"].iloc[-1], draws_tried=tried, candidates=len(cands))
                break
            if chosen is None:
                print(f"!! no qualifying stock for {sector} / {bucket} ({len(cands)} candidates)")
            else:
                rows.append(chosen)
                print(f"{sector:24s} {bucket:5s} -> {chosen['ticker']:6s} (draw {tried} of {len(cands)})")
    pd.DataFrame(log, columns=["sector", "bucket", "ticker", "rejected_because"]).to_csv(
        C.ROOT / "config" / "pilot_universe_rejections.csv", index=False)
    return pd.DataFrame(rows)


def build_full_universe():
    """Every SEC filer on a major US exchange whose SIC is in the industrial ranges (one ticker per CIK)."""
    ind = C.CFG["industrials"]
    in_rng = lambda s, R: any(a <= s <= b for a, b in R)
    ciks = CT.drop_duplicates("cik")  # first listed ticker per CIK
    rows = []
    for cik, t in tqdm(list(zip(ciks["cik"], ciks["ticker"])), desc="SEC submissions (SIC screen)"):
        d = submissions(cik)
        if not d or not d.get("sic"):
            continue
        sic = int(d["sic"])
        if not in_rng(sic, ind["sic_include"]) or in_rng(sic, ind["sic_exclude"]):
            continue
        exch = [x for x in (d.get("exchanges") or []) if x]
        if not any(x in ind["exchanges"] for x in exch):
            continue
        rows.append(dict(ticker=t, cik=cik, sic=sic, sic_description=d.get("sicDescription"), name=d.get("name"),
                         exchanges=",".join(exch), benchmark_etf=C.PCFG["benchmark"]))
    return pd.DataFrame(rows)


def load_universe():
    """Pilot: config/pilot_universe.csv (drawn once, reused). Full: config/industrials_universe.csv."""
    if C.PROFILE == "pilot":
        path = C.ROOT / "config" / "pilot_universe.csv"
        if path.exists() and not C.PCFG["rebuild_universe"]:
            return pd.read_csv(path)
        u = build_pilot_universe()
    else:
        path = C.ROOT / "config" / "industrials_universe.csv"
        if path.exists():
            return pd.read_csv(path)
        u = build_full_universe()
    u.to_csv(path, index=False)
    return u


def fetch_all(univ):
    """Download (or load from cache) prices, 8-K events, shares outstanding and FINRA for the universe."""
    fetch_prices(univ["ticker"].tolist())
    for t, cik in tqdm(list(zip(univ["ticker"], univ["cik"])), desc="SEC events / shares / FINRA"):
        earnings_8ks(int(cik))
        shares_outstanding(int(cik))
        finra_raw(t)
