"""
Publication figures for the revised manuscript (Figures 2-4), in a single
style sized for a Wiley full-width figure (17.5 cm), plus model checks.

    python make_figures.py <corrected_state.pkl> <out_dir> [<predictions_csv>]

Reads the state saved by run_notebook_cells.py (corrected run). Writes PNG
(600 dpi) and TIFF (LZW) files. If <predictions_csv> is given, also saves the
validation-cohort predictions (outcome, predicted risks and sensitive
attributes; no identifiers) so that figures can be redrawn without re-running
the models. That file is patient-level data: keep it with the source data.
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_analyses as ra  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

warnings.filterwarnings('ignore')


class CastToString(BaseEstimator, TransformerMixin):
    """Copy of the class defined in the notebook (needed to unpickle the Full models)."""
    def fit(self, X, y=None): return self

    def transform(self, X):
        if hasattr(X, 'iloc'): return X.astype(str)
        return pd.DataFrame(X).astype(str).values

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


WIDTH = 6.89  # inches (17.5 cm)
BLUE, GREY, RED = '#1f5f9f', '#555555', '#c0392b'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titlelocation': 'left', 'axes.titleweight': 'bold'})
SEED = 42


def save(fig, out, name):
    for ext in ('png', 'tif'):
        kw = {'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {}
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=600, bbox_inches='tight', **kw)
    plt.close(fig)


def calib_panel(ax, axh, y, p, title, n_boot=500, show_legend=True):
    rng = np.random.default_rng(SEED)
    grid = np.linspace(*np.quantile(p, [0.01, 0.99]), 100)
    fit = np.clip(lowess(y, p, frac=0.75, it=0, xvals=grid), 0, 1)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append(lowess(y[i], p[i], frac=0.75, it=0, xvals=grid))
    boots = np.clip(np.array(boots), 0, 1)
    ax.fill_between(grid, np.nanquantile(boots, .025, 0), np.nanquantile(boots, .975, 0), color=BLUE, alpha=.18, lw=0)
    ax.plot([0, 1], [0, 1], ls='--', color=GREY, lw=0.8, label='Perfect calibration')
    ax.plot(grid, fit, color=BLUE, lw=1.4, label='LOESS curve (95% band)')
    q = pd.qcut(p, 10, duplicates='drop')
    g = pd.DataFrame({'y': y, 'p': p, 'q': q}).groupby('q', observed=True).agg(o=('y', 'sum'), n=('y', 'size'), pm=('p', 'mean'))
    obs = g.o / g.n
    ci = np.array([proportion_confint(o, n, method='wilson') for o, n in zip(g.o, g.n)])
    ax.errorbar(g.pm, obs, yerr=[np.clip(obs - ci[:, 0], 0, None), np.clip(ci[:, 1] - obs, 0, None)],
                fmt='s', ms=3.2, color=BLUE, mfc='white', mew=0.9, elinewidth=0.8, capsize=1.8,
                label='Deciles (95% CI)')
    c = ra.calibration_metrics(y, p)
    txt = (f"CITL {c['citl']:.2f} ({c['citl_lo']:.2f} to {c['citl_hi']:.2f})\n"
           f"Slope {c['slope']:.2f} ({c['slope_lo']:.2f} to {c['slope_hi']:.2f})\n"
           f"O/E {c['oe']:.2f}   ICI {c['ici']:.3f}   Brier {c['brier']:.3f}")
    ax.text(0.98, 0.03, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=7,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#bbbbbb', lw=0.6))
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel='Observed proportion of deaths', title=title)
    ax.tick_params(labelbottom=False)
    if show_legend: ax.legend(loc='upper left', frameon=False, handlelength=1.6)
    bins = np.linspace(0, 1, 41)
    axh.hist(p[y == 0], bins=bins, color='#9a9a9a', alpha=.8, label='Survived')
    axh.hist(p[y == 1], bins=bins, color=RED, alpha=.75, label='Died')
    axh.set(xlim=(0, 1), xlabel='Predicted probability of in-hospital death', ylabel='Patients')
    axh.legend(loc='upper center', frameon=False, ncol=2)


def dca_band(y, p, grid, n_boot=500):
    rng = np.random.default_rng(SEED)
    nb = np.array([ra.net_benefit(y, p, t) for t in grid])
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            boots.append([ra.net_benefit(y[i], p[i], t) for t in grid])
    boots = np.array(boots)
    return nb, np.quantile(boots, .025, 0), np.quantile(boots, .975, 0)


def dca_panels(y, p, groups, levels, labels, ncols, out, name, height):
    grid = np.linspace(0.01, 0.60, 119)
    nrows = int(np.ceil(len(levels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(WIDTH, height), sharex=True, sharey=True, squeeze=False)
    ymax = max(y[groups == g].mean() for g in levels) + 0.05
    for k, (ax, g) in enumerate(zip(axes.ravel(), levels)):
        m = groups == g
        nb, lo, hi = dca_band(y[m], p[m], grid)
        ax.fill_between(grid * 100, lo, hi, color=BLUE, alpha=.18, lw=0)
        ax.plot(grid * 100, nb, color=BLUE, lw=1.4, label='Model')
        ax.plot(grid * 100, [ra.nb_treat_all(y[m], t) for t in grid], color=GREY, ls='--', lw=1, label='Treat all')
        ax.axhline(0, color=GREY, ls=':', lw=1, label='Treat none')
        ax.set_title(f"{'ABCD'[k]}  {labels[g]} (n = {m.sum()}; {int(y[m].sum())} deaths, {100 * y[m].mean():.0f}%)")
        ax.grid(alpha=.25, lw=0.5)
        ax.set_ylim(-0.05, ymax); ax.set_xlim(0, 60)
        if k % ncols == 0: ax.set_ylabel('Net benefit')
        if k >= len(levels) - ncols: ax.set_xlabel('Threshold probability (%)')
        if k == 0: ax.legend(loc='upper right', frameon=False)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, out, name)


def main(state_pkl, out, pred_csv=None):
    os.makedirs(out, exist_ok=True)
    st = pickle.load(open(state_pkl, 'rb'))
    y = np.asarray(st['y_test']).astype(int)
    pf, pb = np.asarray(st['y_prob_full']), np.asarray(st['y_prob_boruta'])
    s = st['sens_test_df']

    # checks used in the manuscript text
    print('elected:', st.get('nome_eleito_full'), '|', st.get('melhor_nome_boruta'))
    print('AUC full %.3f boruta %.3f | deaths %d' % (ra.delong_auc_ci(y, pf)[0], ra.delong_auc_ci(y, pb)[0], y.sum()))
    for pipe, models in [('Full', st.get('melhores_modelos_full', {})), ('Boruta', st.get('melhores_modelos', {}))]:
        for name, m in models.items():
            params = m.get_params()
            cw = {k: v for k, v in params.items() if k.endswith(('class_weight', 'auto_class_weights', 'scale_pos_weight'))}
            print(f'  {pipe:6s} {name:22s} class weighting: {cw or "not applicable"}')

    if pred_csv:
        pd.DataFrame({'death': y, 'p_full': pf, 'p_boruta': pb,
                      **{c: s[c].values for c in ['sexo', 'raca_cor', 'faixa_etaria', 'grau_instrucao',
                                                    'estado_civil_parceiro', 'municipio_pelotas']}}).to_csv(pred_csv, index=False)
        print('predictions saved to', pred_csv)

    # Figure 2: calibration, both models
    fig = plt.figure(figsize=(WIDTH, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1], hspace=0.08, wspace=0.28)
    for k, (p, title) in enumerate([(pf, 'A  Full model (CatBoost, 33 predictors)'), (pb, 'B  Boruta model (CatBoost, 9 predictors)')]):
        ax = fig.add_subplot(gs[0, k]); axh = fig.add_subplot(gs[1, k], sharex=ax)
        calib_panel(ax, axh, y, p, title, show_legend=(k == 0))
    save(fig, out, 'Figure_2')

    # Figures 3 and 4: decision curves by sex and by age (Full model)
    sex = s['sexo'].map({'Feminino': 'Women', 'Masculino': 'Men'}).values
    dca_panels(y, pf, sex, ['Women', 'Men'], {'Women': 'Women', 'Men': 'Men'}, 2, out, 'Figure_3', 2.7)
    age = s['faixa_etaria'].astype(str).values
    dca_panels(y, pf, age, ['<50', '50-64', '65-79', '>=80'],
               {'<50': 'Under 50 years', '50-64': '50–64 years', '65-79': '65–79 years', '>=80': '80 years or older'},
               2, out, 'Figure_4', 5.0)
    print('figures written to', out)


if __name__ == '__main__':
    main(*sys.argv[1:4])
