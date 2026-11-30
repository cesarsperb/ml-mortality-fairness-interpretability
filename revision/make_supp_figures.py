"""Supplementary Figures A1-A4 for the revised manuscript (corrected analysis).

python make_supp_figures.py <revisao_JECP dir> <state.pkl> <predictions.csv> <label_dicts.json> <out_dir>
Prints aggregate checks only.
"""
import json
import os
import pickle
import sys
import warnings

warnings.filterwarnings('ignore')
REV, STATE, PRED, LABELS, OUT = sys.argv[1:6]
sys.path.insert(0, REV)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

import make_figures as mf  # noqa: E402
import __main__  # noqa: E402
__main__.CastToString = mf.CastToString
import revision_analyses as ra  # noqa: E402

os.makedirs(OUT, exist_ok=True)
st = pickle.load(open(STATE, 'rb'))
y = np.asarray(st['y_test']).astype(int)
COLORS = ['#1f5f9f', '#c0392b', '#2e8b57', '#d68910']

# ---------------- Figures A1 and A2: ROC curves of the four optimized models ----------------
for name, models, X, stored, elected in [
        ('Figure_A1', st['melhores_modelos_full'], st['X_full_test'], st['y_prob_full'], st['nome_eleito_full']),
        ('Figure_A2', st['melhores_modelos'], st['X_test'], st['y_prob_boruta'], st['melhor_nome_boruta'])]:
    fig, ax = plt.subplots(figsize=(4.3, 4.1))
    for (nm, m), col in zip(models.items(), COLORS):
        p = m.predict_proba(X)[:, 1]
        if nm == elected:
            assert np.allclose(p, stored), f'{name}: elected model does not reproduce the stored predictions'
        auc, lo, hi = ra.delong_auc_ci(y, p)[:3]
        fpr, tpr, _ = roc_curve(y, p)
        lab = f'{nm}{" (selected)" if nm == elected else ""}: {auc:.3f} ({lo:.3f}–{hi:.3f})'
        ax.plot(fpr, tpr, color=col, lw=1.6 if nm == elected else 1.0, label=lab, zorder=3 if nm == elected else 2)
        print(f'{name} {nm:22s} AUC {auc:.3f} ({lo:.3f}-{hi:.3f})')
    ax.plot([0, 1], [0, 1], ls='--', color=mf.GREY, lw=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='1 − specificity', ylabel='Sensitivity')
    ax.set_aspect('equal')
    ax.legend(title='AUC-ROC (95% CI)', loc='lower right', frameon=False, fontsize=7, title_fontsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    mf.save(fig, OUT, name)

# ---------------- Figure A3: SHAP summary, Full model, validation cohort ----------------
import shap  # noqa: E402

lab = json.load(open(LABELS, encoding='utf8'))
base = {k: v[0] for k, v in lab['base_col_labels'].items()}
vals = {**{k.lower(): v for k, v in lab['_sufixos_pt_en'].items()},
        **{k.lower(): v for k, v in lab['_valores_categoricos_pt_en'].items()}}
model = st['modelo_final_full']
pre, clf = model[:-1], model[-1]
Xt = pre.transform(st['X_full_test'])
Xt = Xt.toarray() if hasattr(Xt, 'toarray') else np.asarray(Xt, float)
names = list(pre.get_feature_names_out())
cols = sorted(st['X_full_test'].columns, key=len, reverse=True)


def label(n):
    kind, rest = n.split('__', 1)
    if kind == 'num':
        return base.get(rest, rest.replace('_', ' ').title())
    for c in cols:
        if rest.startswith(c + '_'):
            v = rest[len(c) + 1:]
            ve = vals.get(v.lower().replace('_', ' ').strip(), v.replace('_', ' ').title())
            return f'{base.get(c, c)} — {ve}'
    return rest


labels = [label(n) for n in names]
sv = shap.TreeExplainer(clf).shap_values(Xt)
sv = sv[1] if isinstance(sv, list) else sv
order = np.argsort(-np.abs(sv).mean(0))
print('SHAP top 12:', [labels[i] for i in order[:12]])
shap.summary_plot(sv, pd.DataFrame(Xt, columns=labels), max_display=20, show=False, plot_size=(mf.WIDTH, 6.4))
fig = plt.gcf()
for ax in fig.axes:
    ax.tick_params(labelsize=7.5)
    ax.xaxis.label.set_size(8)
    ax.set_title('')
fig.axes[0].set_xlabel('SHAP value (log-odds of in-hospital death)', fontsize=8)
if len(fig.axes) > 1:
    fig.axes[1].set_ylabel('Predictor value', fontsize=8)
mf.save(fig, OUT, 'Figure_A3')

# ---------------- Figure A4: calibration by subgroup, Full model ----------------
d = pd.read_csv(PRED)
assert np.allclose(d.p_full.values, st['y_prob_full']) and (d.death.values == y).all()
groups = [('sexo', 'Feminino', 'Women'), ('sexo', 'Masculino', 'Men'),
          ('raca_cor', 'População Branca', 'White Population'), ('raca_cor', 'População Negra', 'Black Population'),
          ('faixa_etaria', '<50', 'Under 50 years'), ('faixa_etaria', '50-64', '50–64 years'),
          ('faixa_etaria', '65-79', '65–79 years'), ('faixa_etaria', '>=80', '80 years or older')]
fig, axes = plt.subplots(4, 2, figsize=(mf.WIDTH, 9.4), sharex=True, sharey=True)
rng = np.random.default_rng(mf.SEED)
for k, ((col, val, title), ax) in enumerate(zip(groups, axes.ravel())):
    m = (d[col].astype(str) == val).values
    yy, pp = d.death.values[m], d.p_full.values[m]
    grid = np.linspace(*np.quantile(pp, [0.02, 0.98]), 80)
    fit = np.clip(lowess(yy, pp, frac=0.8, it=0, xvals=grid), 0, 1)
    boots = []
    for _ in range(300):
        i = rng.integers(0, len(yy), len(yy))
        if 0 < yy[i].sum() < len(i):
            boots.append(lowess(yy[i], pp[i], frac=0.8, it=0, xvals=grid))
    boots = np.clip(np.array(boots), 0, 1)
    ax.fill_between(grid, np.nanquantile(boots, .025, 0), np.nanquantile(boots, .975, 0), color=mf.BLUE, alpha=.18, lw=0)
    ax.plot([0, 1], [0, 1], ls='--', color=mf.GREY, lw=0.8)
    ax.plot(grid, fit, color=mf.BLUE, lw=1.3)
    q = pd.qcut(pp, 5, duplicates='drop')
    g = pd.DataFrame({'y': yy, 'p': pp, 'q': q}).groupby('q', observed=True).agg(o=('y', 'sum'), n=('y', 'size'), pm=('p', 'mean'))
    obs = g.o / g.n
    ci = np.array([proportion_confint(o, n, method='wilson') for o, n in zip(g.o, g.n)])
    ax.errorbar(g.pm, obs, yerr=[np.clip(obs - ci[:, 0], 0, None), np.clip(ci[:, 1] - obs, 0, None)], fmt='s', ms=3,
                color=mf.BLUE, mfc='white', mew=0.9, elinewidth=0.8, capsize=1.6)
    c = ra.calibration_metrics(yy, pp)
    ax.text(0.97, 0.04, f"CITL {c['citl']:.2f} ({c['citl_lo']:.2f} to {c['citl_hi']:.2f})\n"
                        f"Slope {c['slope']:.2f} ({c['slope_lo']:.2f} to {c['slope_hi']:.2f})\nO/E {c['oe']:.2f}",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#bbbbbb', lw=0.5))
    ax.set_title(f'{"ABCDEFGH"[k]}  {title} (n = {m.sum()}; {int(yy.sum())} deaths)', fontsize=8, loc='left')
    ax.set(xlim=(0, 1), ylim=(0, 1))
    print(f'A4 {title:18s} n={m.sum()} deaths={int(yy.sum())} CITL {c["citl"]:.2f} ({c["citl_lo"]:.2f} to {c["citl_hi"]:.2f}) '
          f'slope {c["slope"]:.2f} ({c["slope_lo"]:.2f}-{c["slope_hi"]:.2f})')
for ax in axes[-1]:
    ax.set_xlabel('Predicted probability of in-hospital death')
for ax in axes[:, 0]:
    ax.set_ylabel('Observed proportion')
fig.tight_layout(h_pad=1.0, w_pad=1.2)
mf.save(fig, OUT, 'Figure_A4')
print('written to', OUT)
