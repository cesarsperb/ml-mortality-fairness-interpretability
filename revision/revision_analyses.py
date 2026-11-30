"""
Additional analyses for the JECP major revision (JEP-26-02784).

Covers the analyses Reviewer 1 requested that are not in the submitted
version:

  R1.2  Development vs temporal-validation cohort comparison (Debray et al.
        2015): descriptive table with SMDs, membership-model c-statistic,
        and linear-predictor mean/SD in each cohort.
  R1.3  Calibration in depth: calibration-in-the-large (intercept with the
        logit of predictions as offset), calibration slope, O/E ratio,
        ICI/E50/E90 (Austin & Steyerberg 2019), Brier and scaled Brier,
        and a smoothed calibration plot with a bootstrap band and a
        histogram of predictions.
  R1.4  Subgroup discrimination AND calibration, each with a 95% CI;
        bootstrap CIs for between-subgroup differences; precision and
        power diagnostics (events per subgroup, expected CI width, minimum
        detectable difference in sensitivity).
  R1.5  DCA reported as net benefit relative to the best default strategy,
        with bootstrap CIs, at pre-specified thresholds.
  Minor Threshold-based metrics with explicit thresholds and Wilson 95% CIs.
        Fig. 4 is redrawn as small multiples with a clipped y-axis.

Usage inside the existing notebook (obito_EN_strategy.ipynb), after the
cells that create y_prob_full / y_prob_boruta / sens_test_df:

    import sys; sys.path.append('revisao_JECP')
    import revision_analyses as ra
    ra.run_all(
        y_test=y_test.values,
        p_test={'Full (Random Forest)': y_prob_full,
                'Boruta (Extra Trees)': y_prob_boruta},
        groups_test=sens_test_df[variaveis_sensiveis],   # aligned with y_test
        group_labels=labels_sensiveis,
        y_dev=y_treino_aligned.values,                     # optional
        p_dev_oof={'Full (Random Forest)': p_dev_full_oof, # optional, see
                   'Boruta (Extra Trees)': p_dev_bor_oof},  # oof_predictions()
        out_dir='revisao_JECP/output')

    tab = ra.cohort_comparison_table(df_model_treino, df_model_teste,
                                     y_treino, y_teste, num_vars, cat_vars)

Requires numpy, pandas, scipy, scikit-learn, statsmodels and matplotlib.
statsmodels is not in the repository's requirements.txt yet.
"""
from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.proportion import proportion_confint

EPS = 1e-6
SEED = 42
DCA_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _levels(groups, order=None):
    """Subgroup levels present in the data, in `order` if given (e.g.
    ['<50', '50-64', '65-79', '>=80']), otherwise sorted alphabetically."""
    present = [g for g in pd.Series(groups).dropna().unique()]
    if order:
        return [g for g in order if g in present] + sorted([g for g in present if g not in order], key=str)
    return sorted(present, key=str)


def _fmt(est, lo, hi, d=3):
    if est is None or np.isnan(est):
        return "NA"
    return f"{est:.{d}f} [{lo:.{d}f}–{hi:.{d}f}]"


# ---------------------------------------------------------------------------
# Discrimination
# ---------------------------------------------------------------------------
def delong_auc_ci(y, p, alpha=0.05):
    """AUC with DeLong standard error; CI built on the logit scale."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan, np.nan
    psi = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    auc = psi.mean()
    se = np.sqrt(psi.mean(axis=1).var(ddof=1) / m + psi.mean(axis=0).var(ddof=1) / n)
    z = stats.norm.ppf(1 - alpha / 2)
    if 0 < auc < 1 and se > 0:
        l, se_l = np.log(auc / (1 - auc)), se / (auc * (1 - auc))
        lo, hi = 1 / (1 + np.exp(-(l - z * se_l))), 1 / (1 + np.exp(-(l + z * se_l)))
    else:
        lo = hi = auc
    return auc, lo, hi, se


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def calibration_metrics(y, p, alpha=0.05):
    """Calibration-in-the-large, slope, O/E, ICI/E50/E90, Brier, scaled Brier.

    CITL: intercept a in logit(P(y=1)) = a + 1*logit(p)  (ideal 0; a < 0 means
          the model over-predicts risk on average).
    Slope: b in logit(P(y=1)) = a' + b*logit(p)        (ideal 1; b < 1 means
          predictions are too extreme, b > 1 too moderate).
    """
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    lp = _logit(p)
    out = {"n": len(y), "events": int(y.sum())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m0 = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
            ci0 = np.asarray(m0.conf_int(alpha))[0]
            out.update(citl=m0.params[0], citl_lo=ci0[0], citl_hi=ci0[1])
        except Exception:
            out.update(citl=np.nan, citl_lo=np.nan, citl_hi=np.nan)
        try:
            m1 = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
            ci1 = np.asarray(m1.conf_int(alpha))[1]
            out.update(slope=m1.params[1], slope_lo=ci1[0], slope_hi=ci1[1])
        except Exception:
            out.update(slope=np.nan, slope_lo=np.nan, slope_hi=np.nan)
    o, e = y.sum(), p.sum()
    out["mean_pred"], out["obs_rate"] = p.mean(), y.mean()
    out["oe"] = o / e
    if o > 0:
        se_ln = np.sqrt((1 - y.mean()) / o)  # Riley et al. 2021
        z = stats.norm.ppf(1 - alpha / 2)
        out["oe_lo"], out["oe_hi"] = out["oe"] * np.exp(-z * se_ln), out["oe"] * np.exp(z * se_ln)
    else:
        out["oe_lo"] = out["oe_hi"] = np.nan
    smooth = lowess(y, p, frac=0.75, it=0, return_sorted=False)
    d = np.abs(smooth - p)
    out["ici"], out["e50"], out["e90"], out["emax"] = d.mean(), np.median(d), np.quantile(d, 0.9), d.max()
    brier = np.mean((p - y) ** 2)
    prev = y.mean()
    out["brier"] = brier
    out["scaled_brier"] = 1 - brier / (prev * (1 - prev)) if 0 < prev < 1 else np.nan
    return out


def fit_logistic_recalibration(y_dev, p_dev_oof):
    """Logistic (intercept + slope) recalibration fitted on development
    out-of-fold predictions only. Returns a function p -> recalibrated p.
    Use as a sensitivity analysis; the test set is never used for fitting."""
    m = sm.GLM(np.asarray(y_dev).astype(int), sm.add_constant(_logit(p_dev_oof)),
               family=sm.families.Binomial()).fit()
    a, b = m.params

    def recal(p):
        return 1 / (1 + np.exp(-(a + b * _logit(p))))

    recal.params = (a, b)
    return recal


# ---------------------------------------------------------------------------
# Threshold-based metrics
# ---------------------------------------------------------------------------
def _wilson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return k / n, lo, hi


def _f1(y, yhat):
    tp = np.sum((yhat == 1) & (y == 1))
    fp = np.sum((yhat == 1) & (y == 0))
    fn = np.sum((yhat == 0) & (y == 1))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan


def _hm_recall(y, yhat):
    se = np.mean(yhat[y == 1] == 1) if np.any(y == 1) else np.nan
    sp = np.mean(yhat[y == 0] == 0) if np.any(y == 0) else np.nan
    return 2 * se * sp / (se + sp) if (se + sp) else np.nan


def bootstrap_ci(fn, *arrays, n_boot=1000, seed=SEED, alpha=0.05, y_index=0):
    """Non-parametric patient-level bootstrap; replicates with a single
    outcome class are skipped."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(arrays[y_index][idx])) < 2:
            continue
        try:
            v = fn(*[a[idx] for a in arrays])
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    if not vals:
        return np.nan, np.nan
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))


def threshold_metrics(y, p, thr, n_boot=1000):
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= thr).astype(int)
    tp = int(np.sum((yhat == 1) & (y == 1)))
    tn = int(np.sum((yhat == 0) & (y == 0)))
    fp = int(np.sum((yhat == 1) & (y == 0)))
    fn = int(np.sum((yhat == 0) & (y == 1)))
    res = {"threshold": thr, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
           "flagged_%": 100 * yhat.mean()}
    for name, k, n in [("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp),
                       ("PPV", tp, tp + fp), ("NPV", tn, tn + fn), ("accuracy", tp + tn, len(y))]:
        res[name], res[name + "_lo"], res[name + "_hi"] = _wilson(k, n)
    res["F1"] = _f1(y, yhat)
    res["F1_lo"], res["F1_hi"] = bootstrap_ci(_f1, y, yhat, n_boot=n_boot)
    res["HM_recall"] = _hm_recall(y, yhat)
    res["HM_recall_lo"], res["HM_recall_hi"] = bootstrap_ci(_hm_recall, y, yhat, n_boot=n_boot)
    return res


def youden_threshold(y_dev, p_dev_oof):
    """Youden-optimal threshold derived on development OOF predictions."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_dev, p_dev_oof)
    return float(thr[np.argmax(tpr - fpr)])


def oof_predictions(estimator, X, y, n_splits=5, seed=SEED):
    """Out-of-fold development predictions (StratifiedKFold), needed for the
    Youden threshold, recalibration and the Debray linear-predictor
    comparison. TimeSeriesSplit cannot be used here because it leaves the
    first block without an OOF prediction."""
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]


# ---------------------------------------------------------------------------
# Decision curve analysis
# ---------------------------------------------------------------------------
def net_benefit(y, p, t):
    y = np.asarray(y).astype(int)
    yhat = np.asarray(p) >= t
    n = len(y)
    return np.sum(yhat & (y == 1)) / n - np.sum(yhat & (y == 0)) / n * t / (1 - t)


def nb_treat_all(y, t):
    prev = np.mean(y)
    return prev - (1 - prev) * t / (1 - t)


def dca_table(y, p, thresholds=DCA_THRESHOLDS, n_boot=1000, seed=SEED):
    """Net benefit of the model, treat-all and treat-none, plus the model's
    advantage over the best default strategy (max(treat all, treat none))
    with a bootstrap 95% CI. Positive delta with CI excluding 0 = clinically
    useful at that threshold."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    rows = []
    for t in thresholds:
        nbm, nba = net_benefit(y, p, t), nb_treat_all(y, t)
        delta = nbm - max(nba, 0.0)

        def _d(yy, pp, t=t):
            return net_benefit(yy, pp, t) - max(nb_treat_all(yy, t), 0.0)

        lo, hi = bootstrap_ci(_d, y, p, n_boot=n_boot, seed=seed)
        prev = y.mean()
        rows.append({"threshold": t, "NB_model": nbm, "NB_treat_all": nba, "NB_treat_none": 0.0,
                     "delta_vs_best_default": delta, "delta_lo": lo, "delta_hi": hi,
                     # standardized NB (Kerr et al. 2016): NB / prevalence, so subgroups
                     # with different mortality can be compared (raw NB <= prevalence)
                     "sNB_model": nbm / prev if prev > 0 else np.nan,
                     "sNB_treat_all": nba / prev if prev > 0 else np.nan,
                     # interventions avoided per 100 patients vs treat-all, at equal benefit
                     "net_interventions_avoided_per_100": 100 * (nbm - nba) / (t / (1 - t))})
    return pd.DataFrame(rows)


def _dca_curve_band(y, p, grid, n_boot=200, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    n = len(y)
    base = np.array([net_benefit(y, p, t) for t in grid])
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append([net_benefit(y[idx], p[idx], t) for t in grid])
    boots = np.array(boots)
    return base, np.quantile(boots, 0.025, axis=0), np.quantile(boots, 0.975, axis=0)


def plot_dca_panels(y, p, groups, title, out_path=None, t_range=(0.01, 0.60),
                    n_boot=200, ncols=None, order=None):
    """Redesigned Fig. 4: one panel per subgroup, shared and clipped y-axis,
    treat-all drawn only where it is informative (y-axis floor at -0.05)."""
    y, p, groups = np.asarray(y).astype(int), np.asarray(p, float), pd.Series(groups).reset_index(drop=True)
    levels = _levels(groups, order)
    ncols = ncols or min(4, len(levels))
    nrows = int(np.ceil(len(levels) / ncols))
    grid = np.linspace(*t_range, 120)
    ymax = max(np.mean(y[groups.values == g]) for g in levels) + 0.05
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.0 * nrows), sharex=True, sharey=True,
                             squeeze=False)
    for ax, g in zip(axes.ravel(), levels):
        m = (groups.values == g)
        yg, pg = y[m], p[m]
        nb, lo, hi = _dca_curve_band(yg, pg, grid, n_boot=n_boot)
        ax.fill_between(grid * 100, lo, hi, color="#1f77b4", alpha=0.2, lw=0)
        ax.plot(grid * 100, nb, color="#1f77b4", lw=2, label="Model")
        ax.plot(grid * 100, [nb_treat_all(yg, t) for t in grid], color="0.35", ls="--", lw=1.2,
                label="Treat all")
        ax.axhline(0, color="0.35", ls=":", lw=1.2, label="Treat none")
        ax.set_title(f"{g}\nn={m.sum()}, deaths={int(yg.sum())} ({100 * yg.mean():.0f}%)", fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(levels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Threshold probability (%)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Net benefit")
    axes[0, 0].set_ylim(-0.05, ymax)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return fig


def plot_delta_nb(y, p, groups, title, out_path=None, t_range=(0.05, 0.50), order=None):
    """Alternative single-panel view: model NB minus the best default strategy.
    Above zero = the model adds value over treating everyone or no one."""
    y, p, groups = np.asarray(y).astype(int), np.asarray(p, float), pd.Series(groups).reset_index(drop=True)
    grid = np.linspace(*t_range, 100)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for g in _levels(groups, order):
        m = groups.values == g
        d = [net_benefit(y[m], p[m], t) - max(nb_treat_all(y[m], t), 0) for t in grid]
        ax.plot(grid * 100, d, lw=2, label=f"{g} (n={m.sum()})")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("Threshold probability (%)")
    ax.set_ylabel("Δ net benefit vs best default strategy")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Calibration plots
# ---------------------------------------------------------------------------
def _draw_calibration(ax, y, p, color="#1f77b4", n_boot=200, n_bins=10, annotate=True, seed=SEED):
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    lo_g, hi_g = np.quantile(p, [0.01, 0.99])
    grid = np.linspace(lo_g, hi_g, 100)
    fit = lowess(y, p, frac=0.75, it=0, xvals=grid)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(lowess(y[idx], p[idx], frac=0.75, it=0, xvals=grid))
    boots = np.clip(np.array(boots), 0, 1)
    ax.fill_between(grid, np.nanquantile(boots, 0.025, axis=0), np.nanquantile(boots, 0.975, axis=0),
                    color=color, alpha=0.2, lw=0)
    ax.plot(grid, np.clip(fit, 0, 1), color=color, lw=2, label="Flexible calibration (LOESS)")
    # grouped observed vs expected (quantile bins) with Wilson CIs
    q = pd.qcut(p, q=min(n_bins, len(np.unique(p))), duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).agg(
        o=("y", "sum"), n=("y", "size"), pm=("p", "mean"))
    obs = df.o / df.n
    ci = np.array([proportion_confint(o, n, method="wilson") for o, n in zip(df.o, df.n)])
    yerr = [np.clip(obs - ci[:, 0], 0, None), np.clip(ci[:, 1] - obs, 0, None)]
    ax.errorbar(df.pm, obs, yerr=yerr, fmt="s", color=color, ms=4,
                capsize=2, lw=1, label=f"Grouped ({len(df)} quantile bins)")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if annotate:
        c = calibration_metrics(y, p)
        txt = (f"CITL {c['citl']:.2f} [{c['citl_lo']:.2f}, {c['citl_hi']:.2f}]\n"
               f"Slope {c['slope']:.2f} [{c['slope_lo']:.2f}, {c['slope_hi']:.2f}]\n"
               f"O/E {c['oe']:.2f}   ICI {c['ici']:.3f}\nBrier {c['brier']:.3f}")
        ax.text(0.98, 0.02, txt, ha="right", va="bottom", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))


def plot_calibration(y, p, title, out_path=None, n_boot=200):
    """Main-text calibration figure: calibration curve with 95% band plus a
    histogram of predicted risks split by outcome."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.5, 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 1]})
    _draw_calibration(ax, y, p, n_boot=n_boot)
    ax.set_ylabel("Observed proportion of deaths")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    bins = np.linspace(0, 1, 41)
    axh.hist(p[y == 1], bins=bins, color="#d62728", alpha=0.7, label="Died")
    axh.hist(p[y == 0], bins=bins, color="0.5", alpha=0.7, label="Survived")
    axh.set_xlabel("Predicted probability of in-hospital death")
    axh.set_ylabel("n")
    axh.legend(fontsize=7)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return fig


def plot_subgroup_calibration(y, p, groups, title, out_path=None, n_boot=200, ncols=None, order=None):
    y, p, groups = np.asarray(y).astype(int), np.asarray(p, float), pd.Series(groups).reset_index(drop=True)
    levels = _levels(groups, order)
    ncols = ncols or min(4, len(levels))
    nrows = int(np.ceil(len(levels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows), squeeze=False)
    for ax, g in zip(axes.ravel(), levels):
        m = groups.values == g
        if m.sum() < 20 or y[m].sum() < 5 or (m.sum() - y[m].sum()) < 5:
            ax.text(0.5, 0.5, f"{g}\ninsufficient events", ha="center", va="center")
            ax.axis("off")
            continue
        _draw_calibration(ax, y[m], p[m], n_boot=n_boot, n_bins=5)
        flag = "" if y[m].sum() >= 100 else "  †"
        ax.set_title(f"{g} (n={m.sum()}, deaths={int(y[m].sum())}){flag}", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
    for ax in axes.ravel()[len(levels):]:
        ax.axis("off")
    fig.suptitle(title + "\n† fewer than 100 deaths: exploratory", fontsize=10, fontweight="bold")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Global and subgroup performance tables
# ---------------------------------------------------------------------------
def performance_row(y, p, thresholds, n_boot=1000):
    """One row with discrimination, calibration and threshold metrics."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    auc, alo, ahi, _ = delong_auc_ci(y, p)
    c = calibration_metrics(y, p)
    blo, bhi = bootstrap_ci(lambda yy, pp: np.mean((pp - yy) ** 2), y, p, n_boot=n_boot)
    ilo, ihi = bootstrap_ci(lambda yy, pp: calibration_metrics(yy, pp)["ici"], y, p, n_boot=n_boot)
    row = {"N": len(y), "Deaths": int(y.sum()), "Observed mortality": f"{100 * y.mean():.1f}%",
           "Mean predicted risk": f"{100 * p.mean():.1f}%",
           "AUC-ROC": _fmt(auc, alo, ahi),
           "Calibration-in-the-large": _fmt(c["citl"], c["citl_lo"], c["citl_hi"], 2),
           "Calibration slope": _fmt(c["slope"], c["slope_lo"], c["slope_hi"], 2),
           "O/E ratio": _fmt(c["oe"], c["oe_lo"], c["oe_hi"], 2),
           "ICI": _fmt(c["ici"], ilo, ihi),
           "E50 / E90": f"{c['e50']:.3f} / {c['e90']:.3f}",
           "Brier score": _fmt(c["brier"], blo, bhi),
           "Scaled Brier": f"{c['scaled_brier']:.3f}"}
    for tname, t in thresholds.items():
        tm = threshold_metrics(y, p, t, n_boot=n_boot)
        for k in ["sensitivity", "specificity", "PPV", "NPV", "accuracy", "F1", "HM_recall"]:
            row[f"{k} @{tname}"] = _fmt(tm[k], tm[k + "_lo"], tm[k + "_hi"])
    return row


def precision_diagnostics(y, p, groups, ref_level=None, sens_ref=None, alpha=0.05, power=0.80, order=None):
    """Per-subgroup sample-size adequacy for validation (R1.4).

    - events / non-events vs the >=100 events and >=100 non-events minimum
      for validation studies (Vergouwe 2005; Collins 2016; Riley 2021);
    - expected 95% CI width of the AUC (Hanley-McNeil) and of O/E (Riley 2021);
    - minimum detectable difference (MDD) in sensitivity vs the reference
      subgroup at the given power (two-proportion normal approximation).
    """
    y, p, groups = np.asarray(y).astype(int), np.asarray(p, float), pd.Series(groups).reset_index(drop=True)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    rows = []
    levels = _levels(groups, order)
    ref_level = ref_level if ref_level is not None else max(levels, key=lambda g: (groups == g).sum())
    mdd_col = f"MDD in sensitivity vs reference ({int(power * 100)}% power)"
    n1_ref = int(y[groups.values == ref_level].sum())
    for g in levels:
        m = groups.values == g
        n1, n0 = int(y[m].sum()), int(m.sum() - y[m].sum())
        if n1 < 2 or n0 < 2:
            rows.append({"Subgroup": g, "N": int(m.sum()), "Deaths": n1, "Survivors": n0,
                         "Adequacy": "insufficient"})
            continue
        A = delong_auc_ci(y[m], p[m])[0]
        q1, q2 = A / (2 - A), 2 * A ** 2 / (1 + A)
        se_auc = np.sqrt((A * (1 - A) + (n1 - 1) * (q1 - A ** 2) + (n0 - 1) * (q2 - A ** 2)) / (n1 * n0))
        phi = n1 / m.sum()
        se_lnoe = np.sqrt((1 - phi) / n1)
        s = sens_ref if sens_ref is not None else np.mean(p[(y == 1)] >= 0.5)
        mdd = np.nan if g == ref_level else (z_a + z_b) * np.sqrt(s * (1 - s) * (1 / n1 + 1 / n1_ref))
        adequacy = ("adequate (≥100 deaths and ≥100 survivors)" if min(n1, n0) >= 100 else
                    "limited (50–99 in the smaller class): exploratory" if min(n1, n0) >= 50 else
                    "insufficient (<50 in the smaller class): descriptive only")
        rows.append({"Subgroup": g, "Reference": ref_level, "N": int(m.sum()), "Deaths": n1, "Survivors": n0,
                     "Expected AUC 95% CI width": round(2 * z_a * se_auc, 3),
                     "Expected O/E 95% CI": f"{np.exp(-z_a * se_lnoe):.2f}–{np.exp(z_a * se_lnoe):.2f} (if O/E=1)",
                     mdd_col: "reference" if g == ref_level else round(mdd, 3),
                     "Adequacy": adequacy})
    return pd.DataFrame(rows)


def subgroup_differences(y, p, groups, ref_level, thr=0.5, n_boot=1000, seed=SEED):
    """Bootstrap 95% CIs for (subgroup - reference) differences in AUC,
    sensitivity, specificity, CITL, calibration slope and O/E. The whole
    test set is resampled so both groups vary jointly."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    groups = pd.Series(groups).reset_index(drop=True).values

    def stats_for(yy, pp):
        auc = delong_auc_ci(yy, pp)[0]
        c = calibration_metrics(yy, pp)
        yhat = pp >= thr
        return {"AUC": auc,
                "Sensitivity": np.mean(yhat[yy == 1]) if np.any(yy == 1) else np.nan,
                "Specificity": np.mean(~yhat[yy == 0]) if np.any(yy == 0) else np.nan,
                "CITL": c["citl"], "Slope": c["slope"], "O/E": c["oe"]}

    rng = np.random.default_rng(seed)
    levels = [g for g in sorted(pd.unique(groups[~pd.isna(groups)]), key=str) if g != ref_level]
    rows = []
    for g in levels:
        ma, mr = groups == g, groups == ref_level
        point_g, point_r = stats_for(y[ma], p[ma]), stats_for(y[mr], p[mr])
        boots = {k: [] for k in point_g}
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            yb, pb, gb = y[idx], p[idx], groups[idx]
            a, r = gb == g, gb == ref_level
            if len(np.unique(yb[a])) < 2 or len(np.unique(yb[r])) < 2:
                continue
            try:
                sa, sr = stats_for(yb[a], pb[a]), stats_for(yb[r], pb[r])
            except Exception:
                continue
            for k in boots:
                boots[k].append(sa[k] - sr[k])
        for k in point_g:
            arr = np.array(boots[k], float)
            arr = arr[np.isfinite(arr)]
            lo, hi = np.quantile(arr, [0.025, 0.975]) if len(arr) else (np.nan, np.nan)
            rows.append({"Comparison": f"{g} vs {ref_level}", "Metric": k,
                         "Subgroup": round(point_g[k], 3), "Reference": round(point_r[k], 3),
                         "Difference [95% CI]": _fmt(point_g[k] - point_r[k], lo, hi),
                         "CI excludes 0": bool(len(arr)) and (lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Debray et al. (2015): development vs validation case-mix
# ---------------------------------------------------------------------------
def _smd_num(a, b):
    a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else np.nan


def cohort_comparison_table(dev_df, val_df, y_dev, y_val, num_vars, cat_vars, labels=None):
    """Table: development (2022-23) vs temporal validation (2024-25) cohort.
    Numeric: median [IQR], % missing, SMD, Mann-Whitney p.
    Categorical: n (%) per level (missing shown as its own level), SMD per
    level, chi-square p per variable. |SMD| > 0.1 is the usual flag."""
    labels = labels or {}
    rows = []
    yd, yv = pd.Series(np.asarray(y_dev)).astype(int), pd.Series(np.asarray(y_val)).astype(int)
    rows.append({"Variable": "In-hospital death", "Level": "",
                 "Development": f"{yd.sum()} ({100 * yd.mean():.1f}%)",
                 "Validation": f"{yv.sum()} ({100 * yv.mean():.1f}%)",
                 "SMD": round((yd.mean() - yv.mean()) / np.sqrt((yd.var() + yv.var()) / 2), 3),
                 "p": stats.chi2_contingency(pd.crosstab(
                     np.r_[np.zeros(len(yd)), np.ones(len(yv))], np.r_[yd, yv]))[1]})
    for v in num_vars:
        a = pd.to_numeric(dev_df[v], errors="coerce")
        b = pd.to_numeric(val_df[v], errors="coerce")
        fmt = lambda s: (f"{s.median():.1f} [{s.quantile(.25):.1f}–{s.quantile(.75):.1f}]"
                         if len(s) else "all missing")
        try:
            pval = stats.mannwhitneyu(a.dropna(), b.dropna()).pvalue
        except ValueError:
            pval = np.nan
        rows.append({"Variable": labels.get(v, v), "Level": "median [IQR]",
                     "Development": fmt(a.dropna()) + f"; missing {100 * a.isna().mean():.0f}%",
                     "Validation": fmt(b.dropna()) + f"; missing {100 * b.isna().mean():.0f}%",
                     "SMD": round(_smd_num(a, b), 3),
                     "p": pval})
    for v in cat_vars:
        a = dev_df[v].astype("object").fillna("Missing")
        b = val_df[v].astype("object").fillna("Missing")
        tab = pd.crosstab(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a.values, b.values])
        pval = stats.chi2_contingency(tab)[1] if tab.shape[1] > 1 else np.nan
        for i, lev in enumerate(sorted(set(a) | set(b), key=str)):
            pa, pb = (a == lev).mean(), (b == lev).mean()
            den = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
            rows.append({"Variable": labels.get(v, v) if i == 0 else "", "Level": lev,
                         "Development": f"{(a == lev).sum()} ({100 * pa:.1f}%)",
                         "Validation": f"{(b == lev).sum()} ({100 * pb:.1f}%)",
                         "SMD": round((pa - pb) / den, 3) if den > 0 else np.nan,
                         "p": pval if i == 0 else np.nan})
    out = pd.DataFrame(rows)
    out["p"] = out["p"].map(lambda x: "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}"))
    return out


def membership_model(dev_df, val_df, y_dev, y_val, num_vars, cat_vars, n_splits=5, seed=SEED):
    """Debray step 1: how well can predictors + outcome distinguish the two
    cohorts? c close to 0.5 -> similar case-mix (validation tests
    reproducibility); larger c -> different case-mix (tests transportability)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X = pd.concat([dev_df[num_vars + cat_vars], val_df[num_vars + cat_vars]], ignore_index=True)
    X["__outcome"] = np.r_[np.asarray(y_dev), np.asarray(y_val)].astype(int)
    for c in cat_vars:
        X[c] = X[c].astype("object").where(X[c].notna(), "Missing").astype(str)
    member = np.r_[np.zeros(len(dev_df)), np.ones(len(val_df))].astype(int)
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         num_vars + ["__outcome"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_vars)])
    clf = make_pipeline(pre, LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pm = cross_val_predict(clf, X, member, cv=cv, method="predict_proba")[:, 1]
    auc, lo, hi, _ = delong_auc_ci(member, pm)
    return {"membership_c": auc, "lo": lo, "hi": hi}


def linear_predictor_summary(p_dev_oof, p_val):
    """Debray step 1b: mean and SD of the linear predictor (logit of
    predicted risk) in each cohort. A higher SD in validation suggests more
    heterogeneous case-mix (expect higher AUC); a shifted mean, a different
    baseline risk."""
    a, b = _logit(p_dev_oof), _logit(p_val)
    return pd.DataFrame({"Cohort": ["Development (OOF)", "Validation"],
                         "LP mean": [a.mean(), b.mean()], "LP SD": [a.std(ddof=1), b.std(ddof=1)]}).round(3)


# ---------------------------------------------------------------------------
# One-call runner
# ---------------------------------------------------------------------------
def run_all(y_test, p_test, groups_test, group_labels=None, y_dev=None, p_dev_oof=None,
            out_dir="revisao_JECP/output", n_boot=1000, ref_levels=None, primary_threshold=0.5,
            orders=None):
    """Writes every new table (one .xlsx with a sheet per table) and figure.

    p_test     : {model name: test-set predicted probabilities}
    groups_test: DataFrame of sensitive attributes aligned row-by-row with y_test
    p_dev_oof  : optional {model name: development OOF probabilities}; enables
                 the Youden threshold, recalibration and LP comparison
    ref_levels : optional {attribute: reference level}; default = largest group
    orders     : optional {attribute: [level order]} for tables and panels,
                 e.g. {'faixa_etaria': ['<50', '50-64', '65-79', '>=80']}
    """
    os.makedirs(out_dir, exist_ok=True)
    y_test = np.asarray(y_test).astype(int)
    groups_test = groups_test.reset_index(drop=True)
    group_labels = group_labels or {c: c for c in groups_test.columns}
    ref_levels = ref_levels or {}
    orders = orders or {}
    sheets = {}

    for name, p in p_test.items():
        p = np.asarray(p, float)
        tag = name.split()[0].lower()
        thresholds = {"0.50": primary_threshold}
        if y_dev is not None:
            thresholds[f"dev prevalence ({np.mean(y_dev):.2f})"] = float(np.mean(y_dev))
        if p_dev_oof and name in p_dev_oof:
            thresholds["Youden (dev OOF)"] = youden_threshold(y_dev, p_dev_oof[name])

        sheets[f"{tag}_global"] = pd.DataFrame([performance_row(y_test, p, thresholds, n_boot)]).T \
            .reset_index().rename(columns={"index": "Metric", 0: name})
        sheets[f"{tag}_thresholds"] = pd.DataFrame(
            [threshold_metrics(y_test, p, t, n_boot) | {"rule": k} for k, t in thresholds.items()])
        sheets[f"{tag}_dca"] = dca_table(y_test, p, n_boot=n_boot)
        plot_calibration(y_test, p, f"Calibration — {name}, temporal validation",
                         os.path.join(out_dir, f"calibration_{tag}.png"))

        if p_dev_oof and name in p_dev_oof:
            recal = fit_logistic_recalibration(y_dev, p_dev_oof[name])
            pr = recal(p)
            sheets[f"{tag}_recalibrated"] = pd.DataFrame([performance_row(y_test, pr, thresholds, n_boot)]).T \
                .reset_index().rename(columns={"index": "Metric", 0: f"{name} (recalibrated)"})
            plot_calibration(y_test, pr, f"Calibration — {name}, recalibrated on development OOF",
                             os.path.join(out_dir, f"calibration_{tag}_recalibrated.png"))
            sheets[f"{tag}_lp_debray"] = linear_predictor_summary(p_dev_oof[name], p)

        sub_rows, prec, diffs = [], [], []
        for var in groups_test.columns:
            g = groups_test[var]
            label = group_labels.get(var, var)
            order = orders.get(var)
            for lev in _levels(g, order):
                m = (g == lev).values
                if y_test[m].sum() < 5 or (m.sum() - y_test[m].sum()) < 5:
                    continue
                sub_rows.append({"Attribute": label, "Subgroup": lev} |
                                performance_row(y_test[m], p[m], {"0.50": primary_threshold}, n_boot))
            ref = ref_levels.get(var, g.value_counts().idxmax())
            if ref not in set(g.dropna()):
                print(f"  [{var}] reference '{ref}' not found; using largest group instead")
                ref = g.value_counts().idxmax()
            sens_ref = np.mean(p[(y_test == 1)] >= primary_threshold)
            prec.append(precision_diagnostics(y_test, p, g, ref_level=ref, sens_ref=sens_ref, order=order)
                        .assign(Attribute=label))
            diffs.append(subgroup_differences(y_test, p, g, ref, thr=primary_threshold, n_boot=n_boot)
                         .assign(Attribute=label))
            plot_dca_panels(y_test, p, g, f"Decision curves by {label.lower()} — {name}",
                            os.path.join(out_dir, f"dca_{tag}_{var}.png"), order=order)
            plot_delta_nb(y_test, p, g, f"Net benefit over best default strategy, by {label.lower()} — {name}",
                          os.path.join(out_dir, f"dca_delta_{tag}_{var}.png"), order=order)
            plot_subgroup_calibration(y_test, p, g, f"Calibration by {label.lower()} — {name}",
                                      os.path.join(out_dir, f"calibration_{tag}_{var}.png"), order=order)
            plt.close("all")
        sheets[f"{tag}_subgroups"] = pd.DataFrame(sub_rows)
        sheets[f"{tag}_precision"] = pd.concat(prec, ignore_index=True)
        sheets[f"{tag}_differences"] = pd.concat(diffs, ignore_index=True)

    xlsx = os.path.join(out_dir, "revision_tables.xlsx")
    with pd.ExcelWriter(xlsx) as w:
        for k, df in sheets.items():
            df.to_excel(w, sheet_name=k[:31], index=False)
    print(f"Saved {len(sheets)} tables to {xlsx} and figures to {out_dir}/")
    return sheets


# ---------------------------------------------------------------------------
# Synthetic smoke test (no patient data): python revision_analyses.py [out_dir]
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import tempfile
    demo_dir = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="revision_demo_")
    rng = np.random.default_rng(0)
    n = 679
    true_lp = rng.normal(-1.4, 1.6, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-true_lp)))
    p_over = 1 / (1 + np.exp(-(0.6 + 0.9 * true_lp)))  # deliberately over-predicting
    groups = pd.DataFrame({"sex": rng.choice(["Female", "Male"], n, p=[.53, .47]),
                           "age": rng.choice(["<50", "50-64", "65-79", ">=80"], n, p=[.2, .3, .38, .12])})
    y_dev = rng.binomial(1, 0.294, 988)
    p_dev = np.clip(y_dev * 0.35 + rng.uniform(0, 0.6, 988), 0.01, 0.99)
    run_all(y, {"Demo model": p_over}, groups, y_dev=y_dev, p_dev_oof={"Demo model": p_dev},
            out_dir=demo_dir, n_boot=100, orders={"age": ["<50", "50-64", "65-79", ">=80"]})
