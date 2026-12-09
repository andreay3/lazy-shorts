"""Charts 1-7 (+ optional SHAP). Each function draws, saves a PNG to output/.../figures and returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import gaussian_kde
from sklearn.inspection import partial_dependence
from sklearn.tree import plot_tree

from . import core as C
from .analysis import LAZY_KEY, Q1A_KEY, Q1B_KEY, Q1C_KEY, SI_TERMS, nw_mean, spec

PAL = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", red="#ec4647",
           gray="#9c9c9c", text="#191919", text2="#666666", grid="#ececec")


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "axes.grid": True, "grid.color": PAL["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "text.color": PAL["text"], "axes.labelcolor": PAL["text"],
        "xtick.color": PAL["text2"], "ytick.color": PAL["text2"], "legend.frameon": False, "lines.linewidth": 2,
    })


def _save(fig, name):
    fig.savefig(C.FIG / f"{name}.png")
    return fig


def double_sort(S1):
    """Chart 1: mean car_scaled and squeeze rate per cell, 95% CIs from season-level cell means (NW)."""
    sp = spec()
    lab_nb, lab_b = ("Not building (lazy)", "Building (conviction)") if sp["var"] == "dtc" else ("Not building", "Building")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (col, title) in zip(axes, [("car_scaled_w", "Mean car_scaled (winsorized)"),
                                       ("squeeze", "Squeeze rate (car_scaled > 2)")]):
        ci = {}
        for (dt, g), x in S1[S1["chg_grp"].notna()].groupby([sp["t_col"], "chg_grp"]):
            r = nw_mean(x.groupby("season")[col].mean())
            ci[(dt, g)] = (r["mean"], 1.96 * r["se"])
        xs, w = np.arange(3), 0.36
        for j, (g, lab, c) in enumerate([("not_building", lab_nb, PAL["blue"]),
                                         ("building", lab_b, PAL["orange"])]):
            m = [ci.get((dt, g), (np.nan, np.nan)) for dt in ["low", "mid", "high"]]
            ax.bar(xs + (j - 0.5) * (w + 0.02), [a for a, _ in m], w, color=c, label=lab, yerr=[b for _, b in m],
                   ecolor=PAL["text2"], capsize=3, error_kw=dict(lw=1))
        ax.axhline(0, color="#bbbbbb", lw=1)
        ax.set_xticks(xs, [f"{t} {sp['label']}" for t in ["Low", "Mid", "High"]])
        ax.set_title(title)
    axes[0].legend(loc="upper left" if sp["var"] == "dtc" else "upper right")
    fig.suptitle(f"Double sort by {sp['long_label']} tercile × short-interest change  [{C.PROFILE}]",
                 x=0.01, ha="left", fontsize=10, color=PAL["text2"])
    return _save(fig, "1_double_sort")


def car_distribution(S1):
    """Chart 2: density + right-tail quantiles of car_scaled. DTC run: lazy vs building (high DTC), and low DTC.
    Turnover run: low & building, low & not building, high & building."""
    if spec()["var"] == "turnover":
        groups = [("Low turnover, building", S1[(S1.turn_t == "low") & (S1.chg_grp == "building")], PAL["blue"]),
                  ("Low turnover, not building", S1[(S1.turn_t == "low") & (S1.chg_grp == "not_building")], PAL["orange"]),
                  ("High turnover, building", S1[(S1.turn_t == "high") & (S1.chg_grp == "building")], PAL["aqua"])]
    else:
        groups = [("High DTC, not building (lazy)", S1[(S1.dtc_t == "high") & (S1.chg_grp == "not_building")], PAL["blue"]),
                  ("High DTC, building", S1[(S1.dtc_t == "high") & (S1.chg_grp == "building")], PAL["orange"]),
                  ("Low DTC (all)", S1[S1.dtc_t == "low"], PAL["aqua"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(width_ratios=[2, 1]))
    grid, q = np.linspace(-6, 6, 400), np.linspace(0.5, 0.99, 50)
    for lab, g, c in groups:
        x = g["car_scaled"].clip(-8, 8).dropna()
        axes[0].plot(grid, gaussian_kde(x)(grid), color=c, label=f"{lab}  (n={len(x)}, P>2: {(x > 2).mean():.1%})")
        axes[1].plot(q, np.quantile(x, q), color=c)
    for v in (-2, 2):
        axes[0].axvline(v, color="#bbbbbb", lw=1, ls="--")
    axes[0].set(xlabel="car_scaled", title="Density of car_scaled")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].set(xlabel="quantile", ylabel="car_scaled", title="Right tail (quantiles 50–99%)")
    return _save(fig, "2_car_distribution")


def _binscatter(ax, d, x, y, nbins=20):
    d = d[[x, y]].dropna()
    nb = min(nbins, max(5, len(d) // 15))
    d = d.assign(bin=pd.qcut(d[x].rank(method="first"), nb, labels=False))
    b = d.groupby("bin").agg(x=(x, "mean"), y=(y, "mean"))
    fit = sm.OLS(d[y], sm.add_constant(d[x])).fit(cov_type="HC1")
    xx = np.linspace(d[x].min(), d[x].max(), 50)
    ax.plot(xx, fit.params.iloc[0] + fit.params.iloc[1] * xx, color=PAL["gray"], lw=1.5)
    ax.scatter(b["x"], b["y"], s=42, color=PAL["blue"], edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.set(xlabel=x, ylabel=f"mean {y}")
    ax.text(0.02, 0.95, f"slope {fit.params.iloc[1]:.3f} (t={fit.tvalues.iloc[1]:.2f}), {nb} bins, n={len(d)}",
            transform=ax.transAxes, fontsize=8, color=PAL["text2"], va="top")


def binscatters(S1):
    """Chart 3: chg_z within the high-DTC tercile; dtc_rank across all events (20 equal-count bins).
    Turnover run: chg_z within the low-turnover tercile; turnover_rank across all events."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    if spec()["var"] == "turnover":
        _binscatter(axes[0], S1[S1.turn_t == "low"], "chg_z", "car_scaled_w")
        axes[0].set_title("Low-turnover tercile: car_scaled vs chg_z")
        _binscatter(axes[1], S1, "turnover_rank", "car_scaled_w")
        axes[1].set_title("All events: car_scaled vs turnover_rank")
        return _save(fig, "3_binscatter")
    _binscatter(axes[0], S1[S1.dtc_t == "high"], "chg_z", "car_scaled_w")
    axes[0].set_title("High-DTC tercile: car_scaled vs chg_z")
    _binscatter(axes[1], S1, "dtc_rank", "car_scaled_w")
    axes[1].set_title("All events: car_scaled vs dtc_rank")
    return _save(fig, "3_binscatter")


def spread_by_season(spread_series):
    """Chart 4: the lazy-short spread (mean car_scaled) for each season.
    Turnover run: stacked panels for Q1a, Q1b and Q1c."""
    if spec()["var"] == "turnover":
        return _spread_panels(spread_series, [Q1A_KEY, Q1B_KEY, Q1C_KEY])
    s = spread_series[(LAZY_KEY, "car_scaled_w")]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(range(len(s)), s.values, 0.8, color=np.where(s.values >= 0, PAL["blue"], PAL["red"]))
    ax.axhline(s.mean(), color=PAL["text2"], lw=1.2, ls="--")
    ax.text(len(s) - 0.5, s.mean(), f" mean {s.mean():+.2f}", va="bottom", ha="right", fontsize=8, color=PAL["text2"])
    ax.axhline(0, color="#bbbbbb", lw=1)
    ax.set_xticks(range(len(s)), s.index, rotation=70, fontsize=8)
    ax.set_title("Lazy-short spread by season: high-DTC not-building − building (mean car_scaled)")
    return _save(fig, "4_spread_by_season")


def _spread_panels(spread_series, keys):
    """Stacked by-season spread panels (shared season axis)."""
    series = [spread_series[(k, "car_scaled_w")] for k in keys]
    seasons = sorted(set().union(*[s.index for s in series]))
    fig, axes = plt.subplots(len(keys), 1, figsize=(12, 2.6 * len(keys)), sharex=True)
    for ax, k, s in zip(axes, keys, series):
        s = s.reindex(seasons)
        ax.bar(range(len(s)), s.values, 0.8, color=np.where(s.fillna(0).values >= 0, PAL["blue"], PAL["red"]))
        m = s.mean()
        ax.axhline(m, color=PAL["text2"], lw=1.2, ls="--")
        ax.axhline(0, color="#bbbbbb", lw=1)
        ax.set_title(f"{k} (mean car_scaled; dashed = mean {m:+.2f})", fontsize=10)
    axes[-1].set_xticks(range(len(seasons)), seasons, rotation=70, fontsize=8)
    fig.tight_layout()
    return _save(fig, "4_spread_by_season")


def coefficients(models, si_terms=SI_TERMS):
    """Chart 5: short-interest coefficients with 95% CIs, with and without controls."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for j, (k, c) in enumerate([("(a) SI only", PAL["blue"]), ("(b) + controls", PAL["orange"]),
                                ("(c) + size interactions", PAL["aqua"])]):
        r = models[k].loc[si_terms]
        ax.errorbar(r["coef"], np.arange(len(si_terms)) + (j - 1) * 0.22, xerr=1.96 * r["se"], fmt="o", ms=7,
                    color=c, elinewidth=2, label=k, markeredgecolor="white", markeredgewidth=1.5)
    ax.axvline(0, color="#bbbbbb", lw=1)
    ax.set_yticks(range(len(si_terms)), si_terms)
    ax.invert_yaxis()
    ax.set(xlabel="coefficient on car_scaled (95% CI, two-way clustered)",
           title="Short-interest coefficients with and without controls")
    if si_terms == SI_TERMS:
        ax.legend(fontsize=8, loc="lower right")
    else:  # turnover run: legend below the axis, clear of the CI lines
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    return _save(fig, "5_coefficients")


def tree_diagram(ts):
    """Chart 6a: full-sample tree (depth <= 3)."""
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(ts.full_tree, feature_names=ts.feats, filled=False, impurity=False, precision=2, fontsize=8, ax=ax)
    ax.set_title(f"Decision tree on {ts.target}, full sample (depth {ts.full_tree.get_depth()}, "
                 f"min leaf {ts.best[1]}); leaf value = mean {ts.target}")
    return _save(fig, "6a_tree")


def importance_and_pdp(ts):
    """Chart 6b: OOS permutation importance and 2-D partial dependence of dtc_rank x chg_z."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pi = ts.perm.sort_values("mse_increase")
    axes[0].barh(pi.index, pi["mse_increase"], 0.6, color=PAL["blue"], xerr=pi["sd"], ecolor=PAL["text2"])
    axes[0].axvline(0, color="#bbbbbb", lw=1)
    axes[0].set(title="OOS permutation importance", xlabel="increase in MSE")
    pdr = partial_dependence(ts.full_tree, ts.full_data[ts.feats], ["dtc_rank", "chg_z"], grid_resolution=30)
    gx, gy = pdr["grid_values"]
    z = pdr["average"][0]
    lim = np.abs(z).max()
    im = axes[1].pcolormesh(gx, gy, z.T, cmap="RdBu_r", shading="auto", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=axes[1], label=f"partial dependence ({ts.target})")
    axes[1].set(xlabel="dtc_rank", ylabel="chg_z", title="2-D partial dependence: dtc_rank × chg_z")
    axes[1].grid(False)
    return _save(fig, "6b_importance_pdp")


def oos_cumulative(ts):
    """Chart 7: cumulative out-of-sample long-short CAR of the tree rule vs benchmarks."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    colors = {"Tree (all features)": PAL["blue"], "Lazy-cell rule (dtc × chg_z)": PAL["orange"],
              "Momentum-only tree": PAL["aqua"], "Tree, dtc_rank_pit (tradeable rank)": PAL["yellow"],
              "Always no trade": PAL["gray"]}
    for name, c in colors.items():
        cum = ts.ls[name].cumsum()
        ax.plot(range(len(cum)), cum.values, color=c, label=name, lw=1.5 if name == "Always no trade" else 2)
        if "dtc_rank_pit" not in name:  # near-duplicate of the main tree line; label once
            ax.text(len(cum) - 0.7, cum.values[-1], f"{cum.values[-1]:+.2f}", color=PAL["text2"], fontsize=8,
                    va="center")
    ax.set_xticks(range(len(cum)), cum.index, rotation=70, fontsize=8)
    ax.set(ylabel="cumulative Σ (mean car long − mean car short)",
           title="Out-of-sample long-short earnings CAR per season, cumulated")
    ax.legend(fontsize=8, loc="upper left")
    return _save(fig, "7_oos_cumulative")


def shap_bars(shap_imp, target):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(shap_imp.index, shap_imp.values, 0.6, color=PAL["blue"])
    ax.set(title="GBM (depth 2): mean |SHAP|", xlabel=f"mean |SHAP| on {target}")
    return _save(fig, "8_gbm_shap")
