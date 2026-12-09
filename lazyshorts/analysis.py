"""Part 1 double sorts, Part 2 regressions, Part 3 decision tree (walk-forward)."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import core  # not "as C": patsy formulas use C(...)
from .panel import tercile

DTC_LBL = {0: "low", 1: "mid", 2: "high"}
# ---- DTC run (sort_var = "dtc")
LAZY_KEY = "Q1 lazy spread: high&not-building − high&building"
HL_KEY = "Q2 high DTC − low DTC (all)"
HNL_KEY = "Q2 high&not-building − low DTC"
CONTROLS = ["log_mcap", "momentum", "runup", "vol60", "turnover"]
SI_TERMS = ["dtc_rank", "chg_z", "dtc_rank:chg_z"]
# ---- turnover run (sort_var = "turnover")
Q1A_KEY = "Q1a low turnover: building − not building"
Q1B_KEY = "Q1b high turnover: building − not building"
Q1C_KEY = "Q1c interaction: Q1a − Q1b"
Q2T_KEY = "Q2 low turnover (all) − high turnover (all)"
Q2BT_KEY = "Q2b low turnover & building − high turnover (all)"
TURN_CONTROLS = ["log_mcap", "momentum", "runup", "vol60", "dtc_rank"]  # raw turnover removed: it is the sort variable
TURN_SI_TERMS = ["turnover_rank", "chg_z", "turnover_rank:chg_z"]

SPECS = {
    "dtc": dict(var="dtc", rank_col="dtc_rank", t_col="dtc_t", label="DTC", long_label="days-to-cover",
                si_terms=SI_TERMS, controls=CONTROLS, zwin_controls=CONTROLS),
    # dtc_rank stays on its 0-1 scale as a control so its coefficient is comparable with the DTC run
    "turnover": dict(var="turnover", rank_col="turnover_rank", t_col="turn_t", label="turnover", long_label="turnover",
                     si_terms=TURN_SI_TERMS, controls=TURN_CONTROLS, zwin_controls=["log_mcap", "momentum", "runup", "vol60"]),
}


def spec():
    """Sorting-variable spec for the current run (core.SORT_VAR)."""
    return SPECS[core.SORT_VAR]


def prepare(ev):
    """Turnover run: drop events with missing turnover; turnover_rank = within-season pct rank (dtc_rank analogue).
    DTC run: unchanged."""
    if spec()["var"] != "turnover":
        return ev
    ev = ev[ev["turnover"].notna()].copy()
    ev["turnover_rank"] = ev.groupby("season")["turnover"].rank(pct=True)
    return ev


def nw_mean(series, lags=None):
    """Time-series mean with a Newey-West t-stat."""
    lags = core.CFG["sorts"]["nw_lags"] if lags is None else lags
    y = pd.Series(series).dropna().values
    if len(y) < 4:
        return dict(mean=np.nanmean(y) if len(y) else np.nan, se=np.nan, t=np.nan, n=len(y), share_pos=np.nan)
    res = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return dict(mean=res.params[0], se=res.bse[0], t=res.tvalues[0], n=len(y), share_pos=(y > 0).mean())


# ================================================================ Part 1: double sort
def add_sort(df, chg_col="chg_z", by=("season",), rank_col="dtc_rank", t_col="dtc_t"):
    """Terciles of rank_col within `by`; within each tercile split chg_col by sign (chg_grp) and terciles (chg_t)."""
    d = df[df[rank_col].notna()].copy()
    by = list(by)
    d[t_col] = d.groupby(by)[rank_col].transform(tercile).map(DTC_LBL)
    d["chg_grp"] = np.where(d[chg_col].isna(), None, np.where(d[chg_col] > 0, "building", "not_building"))
    d["chg_t"] = d.groupby(by + [t_col])[chg_col].transform(tercile).map({0: "chg_low", 1: "chg_mid", 2: "chg_high"})
    return d


def cell_table(d, grp="chg_grp", t_col="dtc_t"):
    x = d[d[grp].notna()]
    t = x.groupby([t_col, grp]).agg(
        N=("car", "size"), mean_car_scaled=("car_scaled_w", "mean"), median_car_scaled=("car_scaled", "median"),
        mean_car=("car_w", "mean"), squeeze_rate=("squeeze", "mean"), crash_rate=("crash", "mean"),
        mean_car_2_20=("car_2_20_w", "mean"))
    return t.reindex(["low", "mid", "high"], level=0)


def season_spread(d, mask_a, mask_b, col):
    return (d[mask_a].groupby("season")[col].mean() - d[mask_b].groupby("season")[col].mean()).dropna()


OUTCOMES = [("car_scaled_w", "mean car_scaled"), ("squeeze", "squeeze rate"), ("car_w", "mean car")]


def spread_table(d, grp="chg_grp", lazy="not_building", build="building"):
    """DTC run spreads (Q1 lazy spread, Q2 high - low)."""
    hi, lo = d["dtc_t"].eq("high"), d["dtc_t"].eq("low")
    specs = {LAZY_KEY: (hi & d[grp].eq(lazy), hi & d[grp].eq(build)),
             HL_KEY: (hi, lo),
             HNL_KEY: (hi & d[grp].eq(lazy), lo)}
    rows, series = [], {}
    for name, (a, b) in specs.items():
        for col, lab in OUTCOMES:
            s = season_spread(d, a, b, col)
            series[(name, col)] = s
            rows.append(dict(spread=name, outcome=lab, **nw_mean(s)))
    return pd.DataFrame(rows).set_index(["spread", "outcome"]), series


def spread_table_turnover(d, grp="chg_grp", notb="not_building", build="building", t_col="turn_t"):
    """Turnover run spreads: Q1a/Q1b building − not building in low / high turnover, Q1c = Q1a − Q1b per season,
    Q2 low − high turnover, Q2b low & building − high."""
    hi, lo = d[t_col].eq("high"), d[t_col].eq("low")
    pairs = {Q1A_KEY: (lo & d[grp].eq(build), lo & d[grp].eq(notb)),
             Q1B_KEY: (hi & d[grp].eq(build), hi & d[grp].eq(notb)),
             Q2T_KEY: (lo, hi),
             Q2BT_KEY: (lo & d[grp].eq(build), hi)}
    rows, series = [], {}
    for col, lab in OUTCOMES:
        s = {name: season_spread(d, a, b, col) for name, (a, b) in pairs.items()}
        s[Q1C_KEY] = (s[Q1A_KEY] - s[Q1B_KEY]).dropna()
        for name in [Q1A_KEY, Q1B_KEY, Q1C_KEY, Q2T_KEY, Q2BT_KEY]:
            series[(name, col)] = s[name]
            rows.append(dict(spread=name, outcome=lab, **nw_mean(s[name])))
    tab = pd.DataFrame(rows).set_index(["spread", "outcome"])
    order = [Q1A_KEY, Q1B_KEY, Q1C_KEY, Q2T_KEY, Q2BT_KEY]
    return tab.reindex(pd.MultiIndex.from_product([order, [lab for _, lab in OUTCOMES]], names=tab.index.names)), series


def run_sorts(ev):
    """All Part 1 sorts for the current sort variable. Tables are also written to output/.../tables."""
    sp = spec()
    ev = prepare(ev)
    srt = lambda df, chg: add_sort(df, chg, rank_col=sp["rank_col"], t_col=sp["t_col"])
    cells = lambda d, grp="chg_grp": cell_table(d, grp, t_col=sp["t_col"])
    if sp["var"] == "dtc":
        spreads = spread_table
    else:
        spreads = lambda d, grp="chg_grp", a="not_building", b="building": spread_table_turnover(d, grp, a, b, sp["t_col"])
    r = {"spec": sp, "ev": ev}
    r["S1"] = srt(ev, "chg_z")
    r["cells"] = cells(r["S1"])
    r["spreads"], r["spread_series"] = spreads(r["S1"])
    r["cells_terciles"] = cells(r["S1"], "chg_t")
    r["spreads_terciles"], _ = spreads(r["S1"], "chg_t", "chg_low", "chg_high")
    sq = srt(ev, "chg_z_q")
    r["cells_quarter"] = cells(sq)
    r["spreads_quarter"], _ = spreads(sq)
    r["spreads_pct_shares"], _ = spreads(srt(ev, "si_pct_shares_chg"))
    size_rows = []
    for sz in ["small", "mid", "large"]:
        st, _ = spreads(srt(ev[ev["size_t"] == sz], "chg_z"))
        size_rows.append(st.xs("mean car_scaled", level=1).assign(size=sz))
    r["spreads_size"] = pd.concat(size_rows).reset_index().set_index(["size", "spread"])
    for k in ["cells", "spreads", "cells_terciles", "spreads_terciles", "cells_quarter", "spreads_quarter",
              "spreads_pct_shares", "spreads_size"]:
        r[k].to_csv(core.TAB / f"sort_{k}.csv")
    return r


# ================================================================ Part 2: regressions
def _zwin(x, p):
    x = x.clip(x.quantile(p), x.quantile(1 - p))
    return (x - x.mean()) / x.std()


def regression_sample(ev):
    """Events with all regressors; controls winsorized 1/99% and standardized (coefficients per 1 SD)."""
    sp = spec()
    R = prepare(ev).dropna(subset=["car_scaled_w", sp["rank_col"], "chg_z"] + sp["controls"]).copy()
    for c in sp["zwin_controls"]:
        R[c] = _zwin(R[c], core.CFG["features"]["control_winsor_pct"])
    R["firm"] = R["ticker"]
    return R


def twoway_cov(scores, bread, g1, g2):
    """Cameron-Gelbach-Miller two-way cluster covariance: V_g1 + V_g2 - V_g1xg2 (negative eigenvalues clipped)."""
    def meat(g):
        S = pd.DataFrame(scores).groupby(np.asarray(g)).sum().values
        G = S.shape[0]
        return G / (G - 1) * S.T @ S
    g12 = pd.Series(list(zip(g1, g2))).astype(str).values
    V = bread @ (meat(g1) + meat(g2) - meat(g12)) @ bread
    w, v = np.linalg.eigh((V + V.T) / 2)
    return v @ np.diag(np.clip(w, 0, None)) @ v.T


def _table(params, V):
    se = pd.Series(np.sqrt(np.diag(V)), index=params.index)
    return pd.DataFrame(dict(coef=params, se=se, t=params / se))


def fit_ols(formula, d):
    m = smf.ols(formula, d).fit()
    X, e = m.model.exog, m.resid.values
    return _table(m.params, twoway_cov(X * e[:, None], np.linalg.pinv(X.T @ X), d["firm"].values, d["season"].values))


def fit_logit(rhs, d):
    """Logit for squeeze; falls back from season FE to year FE to none if the fit separates perfectly."""
    for fe in core.CFG["regression"]["logit_fe_fallbacks"]:
        f = f"squeeze ~ {rhs}" + (f" + C({fe})" if fe != "none" else "")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.logit(f, d).fit(disp=0, maxiter=500)
        except Exception:
            continue
        if m.mle_retvals.get("converged") and np.abs(m.params).max() < 15:
            X, p, y = m.model.exog, m.predict().astype(float), m.model.endog
            H = X.T @ (X * (p * (1 - p))[:, None])
            return _table(m.params, twoway_cov(X * (y - p)[:, None], np.linalg.pinv(H),
                                               d["firm"].values, d["season"].values)), fe
    return None, None


def coef_table(res):
    cols = {}
    for k, r in res.items():
        if r is None:
            continue
        r = r[~r.index.str.startswith("C(season") & ~r.index.str.startswith("C(year") & (r.index != "Intercept")]
        cols[k] = r.apply(lambda x: f"{x.coef:+.3f} ({x.t:.2f})", axis=1)
    return pd.DataFrame(cols).fillna("")


def run_regressions(ev):
    """(a) SI terms, (b) + controls, (c) + size-tercile interactions; squeeze logit; VIF; correlations."""
    sp = spec()
    rk, si_terms, controls = sp["rank_col"], sp["si_terms"], sp["controls"]
    R = regression_sample(ev)
    base = f"{rk} + chg_z + {rk}:chg_z"
    ctrl = " + ".join(controls)
    sz = "C(size_t, Treatment('mid'))"
    models = {"(a) SI only": f"car_scaled_w ~ {base} + C(season)",
              "(b) + controls": f"car_scaled_w ~ {base} + {ctrl} + C(season)",
              "(c) + size interactions": f"car_scaled_w ~ {base} + {ctrl} + {sz} + {rk}:{sz} + chg_z:{sz} + C(season)"}
    out = {"sample": R, "si_terms": si_terms, "models": {k: fit_ols(f, R) for k, f in models.items()}}
    out["logit"], out["logit_fe"] = fit_logit(f"{base} + {ctrl}", R)
    out["table"] = coef_table({**out["models"], f"logit squeeze (FE={out['logit_fe']})": out["logit"]})
    a, b = out["models"]["(a) SI only"], out["models"]["(b) + controls"]
    out["shift"] = pd.DataFrame({"(a) SI only": a.loc[si_terms, "coef"], "(b) + controls": b.loc[si_terms, "coef"]})
    out["shift"]["change"] = out["shift"].iloc[:, 1] - out["shift"].iloc[:, 0]
    feats = [rk, "chg_z", "chg_z_q"] + controls
    Xc = sm.add_constant(R[feats].dropna())
    out["vif"] = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])],
                           index=feats, name="VIF")
    out["corr"] = R[feats + ["car_scaled_w"]].corr()
    out["table"].to_csv(core.TAB / "regressions.csv")
    out["vif"].to_csv(core.TAB / "vif.csv")
    out["corr"].to_csv(core.TAB / "correlations.csv")
    return out


# ================================================================ Part 3: decision tree
class TreeStudy:
    """Walk-forward tree rule + benchmarks + stability checks.

    For season s: train on earlier seasons' events whose -1..+1 window closed before the first event of s
    (embargo for late reporters overlapping early reporters). max_depth / min_samples_leaf are tuned on the last
    `validation_seasons` training seasons (time-based, never random k-fold), scored by the validation L-S spread.
    Leaf value = training mean of the target; long > long_threshold, short < short_threshold, else no trade.
    Per-season P&L = mean car of longs - mean car of shorts (a missing side counts as 0)."""

    def __init__(self, ev):
        self.tc = core.CFG["tree"]
        self.feats, self.target = self.tc["features"], self.tc["target"]
        self.data = add_sort(ev, "chg_z").sort_values("event_day").reset_index(drop=True)
        self.seasons = sorted(self.data["season"].unique())
        self.rng = np.random.default_rng(self.tc["seed"])

    # ---- building blocks
    def to_signal(self, pred):
        pred = np.asarray(pred, float)
        lt, st = self.tc["long_threshold"], self.tc["short_threshold"]
        return np.where(np.isnan(pred), 0, np.where(pred > lt, 1, np.where(pred < st, -1, 0)))

    @staticmethod
    def ls_by_season(d, sig, ret):
        x = d.assign(_s=sig)
        idx = sorted(x["season"].unique())
        L = x[x._s == 1].groupby("season")[ret].mean().reindex(idx).fillna(0)
        S = x[x._s == -1].groupby("season")[ret].mean().reindex(idx).fillna(0)
        return L - S

    def tree(self, depth, leaf):
        return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=self.tc["seed"])

    def tune(self, tr, feats):
        ss = sorted(tr["season"].unique())
        val = ss[-self.tc["validation_seasons"]:]
        inner, v = tr[~tr.season.isin(val)], tr[tr.season.isin(val)]
        best, best_score = (min(self.tc["max_depth_grid"]), max(self.tc["min_samples_leaf_grid"])), -np.inf
        for depth in sorted(self.tc["max_depth_grid"]):
            for leaf in sorted(self.tc["min_samples_leaf_grid"], reverse=True):  # simplest first; ties keep it
                m = self.tree(depth, leaf).fit(inner[feats], inner[self.target])
                score = self.ls_by_season(v, self.to_signal(m.predict(v[feats])), self.target).mean()
                if score > best_score + 1e-12:
                    best, best_score = (depth, leaf), score
        return best

    # ---- strategies: (train, test) -> (signal, meta)
    def tree_strategy(self, feats):
        def strat(train, test):
            tr = train.dropna(subset=feats + [self.target])
            depth, leaf = self.tune(tr, feats)
            m = self.tree(depth, leaf).fit(tr[feats], tr[self.target])
            ok = test[feats].notna().all(axis=1).values
            pred = np.full(len(test), np.nan)
            pred[ok] = m.predict(test.loc[ok, feats])
            return self.to_signal(pred), dict(model=m, params=(depth, leaf), feats=feats)
        return strat

    def lazy_cell_strategy(self, train, test):
        """Only dtc_rank x chg_z: the 6 sort cells, traded if the cell's training mean clears a threshold."""
        cm = train.dropna(subset=["dtc_t", "chg_grp"]).groupby(["dtc_t", "chg_grp"])[self.target].mean()
        return self.to_signal([cm.get((a, b), np.nan) for a, b in zip(test["dtc_t"], test["chg_grp"])]), {}

    @staticmethod
    def no_trade(train, test):
        return np.zeros(len(test), int), {}

    def walk_forward(self, strategy):
        out, info = [], {}
        for s in self.seasons:
            test = self.data[self.data.season == s]
            train = self.data[(self.data.season < s) & (self.data["event_pos"] + 1 < test["event_pos"].min())]
            if train["season"].nunique() < self.tc["min_train_seasons"] or test.empty:
                continue
            sig, meta = strategy(train, test)
            out.append(test.assign(signal=sig))
            info[s] = meta
        return pd.concat(out), info

    def summary(self, o, name):
        traded = o[o.signal != 0]
        hit = ((traded.signal == 1) & (traded.car > 0)) | ((traded.signal == -1) & (traded.car < 0))
        ls = self.ls_by_season(o, o.signal.values, "car_w")
        r = nw_mean(ls)
        return dict(rule=name, oos_seasons=o.season.nunique(), events=len(o), n_long=(o.signal == 1).sum(),
                    n_short=(o.signal == -1).sum(), hit_rate=hit.mean() if len(traded) else np.nan,
                    mean_car_long=o.loc[o.signal == 1, "car_w"].mean(),
                    mean_car_short=o.loc[o.signal == -1, "car_w"].mean(),
                    mean_car_notrade=o.loc[o.signal == 0, "car_w"].mean(),
                    ls_mean_per_season=r["mean"], ls_nw_t=r["t"], ls_share_pos=r["share_pos"]), ls

    # ---- the full Part 3 run
    def run(self):
        F = self.feats
        rules = {"Tree (all features)": self.tree_strategy(F),
                 "Tree, dtc_rank_pit (tradeable rank)": self.tree_strategy(
                     [f if f != "dtc_rank" else "dtc_rank_pit" for f in F]),
                 "Lazy-cell rule (dtc × chg_z)": self.lazy_cell_strategy,
                 "Momentum-only tree": self.tree_strategy(["momentum"]),
                 "Always no trade": self.no_trade}
        self.wf, self.info, self.ls, rows = {}, {}, {}, []
        for name, strat in rules.items():
            self.wf[name], self.info[name] = self.walk_forward(strat)
            row, self.ls[name] = self.summary(self.wf[name], name)
            rows.append(row)
        self.oos = pd.DataFrame(rows).set_index("rule")
        params = pd.Series([v["params"] for v in self.info["Tree (all features)"].values()])
        self.param_counts = params.value_counts()
        self.best = self.param_counts.index[0]
        self.full_data = self.data.dropna(subset=F + [self.target])
        self.permutation_importance()
        self.bootstrap_splits()
        self.drop_one()
        self.full_tree = self.tree(min(self.best[0], 3), self.best[1]).fit(self.full_data[F], self.full_data[self.target])
        self.oos.to_csv(core.TAB / "tree_oos_summary.csv")
        self.perm.to_csv(core.TAB / "tree_permutation_importance.csv")
        self.boot.to_csv(core.TAB / "tree_bootstrap_splits.csv")
        self.drop.to_csv(core.TAB / "tree_drop_one.csv")
        return self

    def permutation_importance(self):
        """Out-of-sample: permute each feature within each test season, re-predict with that season's model."""
        main, models, F = self.wf["Tree (all features)"], self.info["Tree (all features)"], self.feats
        P = main[main[F + [self.target]].notna().all(axis=1)]

        def mse(df_):
            g = list(df_.groupby("season"))
            pred = np.concatenate([models[s]["model"].predict(x[F]) for s, x in g])
            y = np.concatenate([x[self.target].values for _, x in g])
            return np.mean((y - pred) ** 2)

        self.base_mse = mse(P)
        imp = {}
        for f in F:
            vals = []
            for _ in range(self.tc["n_perm_repeats"]):
                Q = P.copy()
                Q[f] = Q.groupby("season")[f].transform(lambda x: self.rng.permutation(x.values))
                vals.append(mse(Q) - self.base_mse)
            imp[f] = (np.mean(vals), np.std(vals))
        self.perm = pd.DataFrame(imp, index=["mse_increase", "sd"]).T.sort_values("mse_increase", ascending=False)

    def bootstrap_splits(self):
        """Block bootstrap by season: how often each feature is the root split / in the top splits (root + children)."""
        F, n = self.feats, self.tc["n_bootstrap"]
        root, top = pd.Series(0, index=F), pd.Series(0, index=F)
        by_season = dict(list(self.full_data.groupby("season")))
        for _ in range(n):
            B = pd.concat([by_season[s] for s in self.rng.choice(list(by_season), size=len(by_season))])
            t = self.tree(*self.best).fit(B[F], B[self.target]).tree_
            if t.feature[0] < 0:
                continue
            root[F[t.feature[0]]] += 1
            for f in {F[t.feature[0]]} | {F[t.feature[c]] for c in (t.children_left[0], t.children_right[0])
                                           if t.feature[c] >= 0}:
                top[f] += 1
        self.boot = pd.DataFrame({"root_split_share": root / n, "in_top_splits_share": top / n}) \
            .sort_values("in_top_splits_share", ascending=False)

    def drop_one(self):
        """Refit without each feature: OOS L-S and which feature becomes the full-sample root."""
        rows = []
        for f in self.feats:
            fs = [x for x in self.feats if x != f]
            o, _ = self.walk_forward(self.tree_strategy(fs))
            r, _ = self.summary(o, f"drop {f}")
            t = self.tree(*self.best).fit(self.full_data[fs], self.full_data[self.target]).tree_
            r["full_sample_root"] = fs[t.feature[0]] if t.feature[0] >= 0 else "(no split)"
            rows.append(r)
        self.drop = pd.DataFrame(rows).set_index("rule")[
            ["ls_mean_per_season", "ls_nw_t", "hit_rate", "n_long", "n_short", "full_sample_root"]]

    def gbm_shap(self):
        """Optional check: shallow gradient boosting + mean |SHAP| (in-sample)."""
        import shap
        from sklearn.ensemble import GradientBoostingRegressor
        X, y = self.full_data[self.feats], self.full_data[self.target]
        gbm = GradientBoostingRegressor(max_depth=2, n_estimators=200, learning_rate=0.03, subsample=0.8,
                                        min_samples_leaf=max(20, self.best[1] // 5), random_state=self.tc["seed"])
        sv = shap.TreeExplainer(gbm.fit(X, y)).shap_values(X)
        return pd.Series(np.abs(sv).mean(0), index=self.feats).sort_values()
