"""
Post-processing of the notebook re-runs (JECP revision).

    python postprocess_rerun.py <published_state.pkl> <corrected_state.pkl> <out_dir>

<published_state.pkl>: original code with the dates as read in the paper
                       (expected to reproduce the published tables exactly).
<corrected_state.pkl>: the same code with the date fix (fix_dates_patch.py).

1. Checks the reproduction against Tables 1, A4 and A6 of the submitted paper.
2. Compares published vs corrected (top-4 per pipeline, elected model,
   Boruta features).
3. Runs the revision analyses (revision_analyses.run_all) on both CORRECTED
   final models: calibration, CIs, subgroups, precision, DCA, recalibration.
4. Builds the development x validation table (Debray) on the corrected cohorts.
5. Writes key_numbers.json with the numbers the response letter needs.
Writes ONLY aggregate results to <out_dir>.
"""
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revision_analyses as ra  # noqa: E402
from run_notebook_cells import _catboost_clone_shim  # noqa: E402

warnings.filterwarnings('ignore')
_catboost_clone_shim()  # the corrected models include CatBoost (cloned for the OOF predictions)

from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class CastToString(BaseEstimator, TransformerMixin):
    """Copy of the class defined in cell 60 of the notebook (Full pipeline
    preprocessor), needed to unpickle the Full models saved in state.pkl."""
    def fit(self, X, y=None): return self

    def transform(self, X):
        if hasattr(X, 'iloc'): return X.astype(str)
        return pd.DataFrame(X).astype(str).values

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features must be provided")
        return np.asarray(input_features, dtype=object)

PAPER = {
    'full': pd.DataFrame({'AUC (paper)': [0.927, 0.920, 0.914, 0.898],
                          'Sens (paper)': [0.721, 0.756, 0.716, 0.517],
                          'Spec (paper)': [0.933, 0.895, 0.931, 0.971]},
                         index=['CatBoost', 'Random Forest', 'AdaBoost', 'Extra Trees']),
    'boruta': pd.DataFrame({'AUC (paper)': [0.918, 0.918, 0.905, 0.904],
                            'Sens (paper)': [0.711, 0.697, 0.761, 0.711],
                            'Spec (paper)': [0.948, 0.944, 0.881, 0.937],
                            'Brier (paper)': [0.096, 0.098, 0.115, 0.181]},
                           index=['CatBoost', 'Random Forest', 'Extra Trees', 'AdaBoost']),
}
PAPER_ELECTED = {'full': 'Random Forest', 'boruta': 'Extra Trees'}
PAPER_SEX = {'full': {'Female': (0.917, 0.727), 'Male': (0.926, 0.791)},
             'boruta': {'Female': (0.903, 0.718), 'Male': (0.910, 0.810)}}
PAPER_FEATURES = sorted(['primeiro_albumina', 'ultimo_albumina', 'primeiro_c_reativa',
                         'ultimo_c_reativa', 'ultimo_sodio', 'primeiro_ureia', 'ultimo_ureia',
                         'ultimo_hemoglobina', 'ultimo_creatinina', 'ultimo_leococitos_hemograma'])
TRANSLATION = {
    'Feminino': 'Female', 'Masculino': 'Male', 'População Branca': 'White Population',
    'População Negra': 'Black Population', 'Ensino Fundamental Completo': 'Elementary School Completed',
    'Ensino Médio Completo': 'High School Completed', 'Ensino Superior Completo': 'Higher Education Completed',
    'Não informado': 'Not informed', 'Sem instrução': 'No education', 'Com parceiro': 'With partner',
    'Sem parceiro': 'Without partner', 'Outros': 'Other', 'Pelotas': 'Pelotas'}


def pipeline_objects(st, pipe):
    if pipe == 'full':
        return (st.get('melhores_modelos_full', {}), st.get('X_full_test'),
                st.get('nome_eleito_full'), st.get('y_prob_full'), st.get('melhor_cv_auc_full', {}))
    return (st.get('melhores_modelos', {}), st.get('X_test'), st.get('melhor_nome_boruta'),
            st.get('y_prob_boruta'), st.get('melhor_cv_auc_boruta', {}))


def model_table(st, pipe):
    models, X_test, _, _, cv = pipeline_objects(st, pipe)
    y = np.asarray(st['y_test']).astype(int)
    rows = {}
    for name, m in models.items():
        p, yhat = m.predict_proba(X_test)[:, 1], m.predict(X_test)
        rows[name] = {'CV AUC': cv.get(name, np.nan), 'AUC': roc_auc_score(y, p),
                      'Sens': np.mean(yhat[y == 1] == 1), 'Spec': np.mean(yhat[y == 0] == 0),
                      'Brier': brier_score_loss(y, p)}
    return pd.DataFrame(rows).T.round(3)


def sex_metrics(st, pipe):
    """AUC and sensitivity by sex using the notebook's own predictions
    (predict(), i.e. p > 0.5), for comparison with Table A6."""
    _, _, _, p, _ = pipeline_objects(st, pipe)
    s = st['sens_test_df']
    y = s['y_true'].values
    yhat = np.asarray(st['y_pred_full'] if pipe == 'full' else st['y_pred_boruta'])
    out = {}
    for g, lab in [('Feminino', 'Female'), ('Masculino', 'Male')]:
        m = (s['sexo'] == g).values
        out[lab] = (round(roc_auc_score(y[m], p[m]), 3), round(np.mean(yhat[m][y[m] == 1] == 1), 3))
    return out


def report(st, label):
    y = np.asarray(st['y_test']).astype(int)
    print(f'\n{"=" * 30} {label} {"=" * 30}')
    print(f"development: N={len(st['y_train'])}, deaths={int(np.sum(st['y_train']))} | "
          f"validation: N={len(y)}, deaths={int(y.sum())}")
    print(f"Boruta features ({len(st['features_finais'])}): {sorted(st['features_finais'])}")
    tabs = {}
    for pipe in ['full', 'boruta']:
        if not pipeline_objects(st, pipe)[0]:
            continue
        tabs[pipe] = model_table(st, pipe)
        print(f"\n[{pipe}] elected: {pipeline_objects(st, pipe)[2]}")
        print(tabs[pipe].to_string())
        print(f'[{pipe}] by sex (AUC, sens@0.5):', sex_metrics(st, pipe))
    return tabs


def main(pub_pkl, cor_pkl, out_dir, n_boot=1000):
    os.makedirs(out_dir, exist_ok=True)
    pub = pickle.load(open(pub_pkl, 'rb'))
    cor = pickle.load(open(cor_pkl, 'rb'))
    key = {}

    # 1. Reproduction ----------------------------------------------------------
    tabs_pub = report(pub, 'REPRODUCTION OF THE PAPER (dates as in the submitted analysis)')
    repro = {}
    for pipe, tab in tabs_pub.items():
        cmp = tab.join(PAPER[pipe], how='outer')
        print(f'\n[{pipe}] reproduction vs paper:\n{cmp.to_string()}')
        diff = (cmp['AUC'] - cmp['AUC (paper)']).abs().max()
        repro[pipe] = {'elected_matches': pipeline_objects(pub, pipe)[2] == PAPER_ELECTED[pipe],
                       'max_abs_AUC_diff': float(round(diff, 4)),
                       'sex': sex_metrics(pub, pipe), 'sex_paper': PAPER_SEX[pipe]}
    repro['boruta_features_match'] = sorted(pub['features_finais']) == PAPER_FEATURES
    print('\nReproduction summary:', json.dumps(repro, indent=1, default=str))
    key['reproduction'] = repro

    # 2. Corrected ---------------------------------------------------------------
    tabs_cor = report(cor, 'CORRECTED (dates fixed)')
    for pipe in tabs_cor:
        pd.concat({'submitted (reproduction)': tabs_pub.get(pipe), 'corrected': tabs_cor[pipe]},
                  axis=1).to_csv(os.path.join(out_dir, f'top4_{pipe}_submitted_vs_corrected.csv'))
    feats = pd.DataFrame({'feature': sorted(set(pub['features_finais']) | set(cor['features_finais']))})
    feats['submitted'] = feats.feature.isin(pub['features_finais'])
    feats['corrected'] = feats.feature.isin(cor['features_finais'])
    feats.to_csv(os.path.join(out_dir, 'boruta_features_submitted_vs_corrected.csv'), index=False)
    key['cohorts'] = {'dev_n': int(len(cor['y_train'])), 'dev_deaths': int(np.sum(cor['y_train'])),
                      'val_n': int(len(cor['y_test'])), 'val_deaths': int(np.sum(cor['y_test']))}
    key['elected'] = {p: pipeline_objects(cor, p)[2] for p in ['full', 'boruta']}
    key['boruta_features_corrected'] = sorted(cor['features_finais'])

    # 3. Revision analyses on both corrected models ------------------------------
    y_test = np.asarray(cor['y_test']).astype(int)
    y_dev = np.asarray(cor['y_train']).astype(int)
    p_test, p_dev = {}, {}
    for pipe, X_dev in [('full', cor.get('X_full_train')), ('boruta', cor.get('X_train'))]:
        models, _, elected, p, _ = pipeline_objects(cor, pipe)
        if p is None:
            continue
        name = f"{'Full' if pipe == 'full' else 'Boruta'} ({elected})"
        p_test[name] = np.asarray(p)
        print(f'OOF predictions (development) for {name}...')
        final = cor['modelo_final_full'] if pipe == 'full' else cor['modelo_eleito_boruta']
        p_dev[name] = ra.oof_predictions(final, X_dev, cor['y_train'])
    groups = (cor['sens_test_df'][cor['variaveis_sensiveis']]
              .replace({'raca_cor': {'Outros': np.nan}}).replace(TRANSLATION))
    sheets = ra.run_all(y_test=y_test, p_test=p_test, groups_test=groups,
                        group_labels=cor['labels_sensiveis'], y_dev=y_dev, p_dev_oof=p_dev,
                        ref_levels={'sexo': 'Male'},
                        orders={'faixa_etaria': ['<50', '50-64', '65-79', '>=80']},
                        out_dir=out_dir, n_boot=n_boot)

    for name, p in p_test.items():
        tag = name.split()[0].lower()
        c = ra.calibration_metrics(y_test, p)
        auc = ra.delong_auc_ci(y_test, p)
        dca = sheets[f'{tag}_dca']
        diffs = sheets[f'{tag}_differences']
        sexd = diffs[diffs.Comparison == 'Female vs Male'].set_index('Metric')['Difference [95% CI]'].to_dict()
        prec = sheets[f'{tag}_precision']
        key[name] = {
            'AUC': [round(v, 3) for v in auc[:3]],
            'CITL': [round(c[k], 2) for k in ('citl', 'citl_lo', 'citl_hi')],
            'slope': [round(c[k], 2) for k in ('slope', 'slope_lo', 'slope_hi')],
            'OE': [round(c[k], 2) for k in ('oe', 'oe_lo', 'oe_hi')],
            'ICI': round(c['ici'], 3), 'brier': round(c['brier'], 3),
            'scaled_brier': round(c['scaled_brier'], 3),
            'mean_pred': round(c['mean_pred'], 3), 'obs_rate': round(c['obs_rate'], 3),
            'dca_delta': dca[['threshold', 'delta_vs_best_default', 'delta_lo', 'delta_hi']]
                .round(3).values.tolist(),
            'sex_female_minus_male': sexd,
            'subgroups_adequate': prec.loc[prec.Adequacy.astype(str).str.startswith('adequate'),
                                           ['Attribute', 'Subgroup', 'Deaths']].values.tolist(),
            'deaths_by_subgroup': prec[['Attribute', 'Subgroup', 'Deaths', 'Survivors']].values.tolist(),
        }
        if f'{tag}_recalibrated' in sheets:
            r = sheets[f'{tag}_recalibrated'].set_index('Metric').iloc[:, 0]
            key[name]['recalibrated'] = {k: r.get(k) for k in
                                         ['Calibration-in-the-large', 'Calibration slope', 'O/E ratio', 'ICI']}
        key[name]['lp_debray'] = sheets[f'{tag}_lp_debray'].values.tolist() \
            if f'{tag}_lp_debray' in sheets else None

    # 4. Debray: development x validation ----------------------------------------
    dtr, dte = cor['df_model_treino'], cor['df_model_teste']
    ytr, yte = cor['y_treino'].loc[dtr.index], cor['y_teste'].loc[dte.index]
    Xf = cor.get('X_full_train')
    num = [c for c in Xf.columns if pd.api.types.is_numeric_dtype(Xf[c])]
    cat_pred = [c for c in Xf.columns if c not in num]
    extra_num = [c for c in ['tempo_permanencia'] if c in dtr.columns]
    cat_desc = [c for c in cor['variaveis_sensiveis'] if c in dtr.columns] + cat_pred
    tab1 = ra.cohort_comparison_table(dtr, dte, ytr, yte, num + extra_num, cat_desc,
                                      labels=cor.get('feature_labels', {}))
    tab1.to_csv(os.path.join(out_dir, 'table1_development_vs_validation.csv'), index=False)
    memb = ra.membership_model(dtr, dte, ytr, yte, num, cat_pred)
    key['debray_membership_c'] = {k: round(float(v), 3) for k, v in memb.items()}
    smd = pd.to_numeric(tab1['SMD'], errors='coerce').abs()
    key['debray_largest_smd'] = tab1.assign(absSMD=smd).dropna(subset=['absSMD']) \
        .sort_values('absSMD', ascending=False).head(8)[['Variable', 'Level', 'Development',
                                                         'Validation', 'SMD']].values.tolist()

    with open(os.path.join(out_dir, 'key_numbers.json'), 'w') as f:
        json.dump(key, f, indent=1, default=str, ensure_ascii=False)
    print(f'\nKey numbers written to {out_dir}/key_numbers.json')


if __name__ == '__main__':
    # --quick: 50 bootstrap resamples (pipeline test only; use 1000 for results)
    main(*sys.argv[1:4], n_boot=50 if '--quick' in sys.argv else 1000)
