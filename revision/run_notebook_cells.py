"""
Execute the code cells of obito_EN_strategy.ipynb in order, outside Jupyter,
without changing the authors' code. The only optional change is the date fix
(fix_dates_patch.py) spliced into the loading cell.

    python run_notebook_cells.py <notebook.ipynb> <run_dir> <first>-<last> \
           <state.pkl> [--fix fix_dates_patch.py]

Runs with cwd = <run_dir> (where rebuild_inputs.py wrote the inputs), the Agg
backend (plots saved to disk, never shown) and IPython magics removed. At the
end, saves to <state.pkl> the objects the revision analyses need.
"""
import json
import os
import pickle
import sys
import time
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

LOAD_START = "df_raw_a = _normalizar_colunas(_ler_csv(ARQUIVO_TREINO))"
LOAD_END = "df_concat = df_concat.sort_values('data_internacao').reset_index(drop=True)"

STATE_VARS = [
    'y_test', 'y_prob_boruta', 'y_pred_boruta', 'sens_test_df', 'X_train', 'y_train',
    'X_test', 'modelo_eleito_boruta', 'melhor_nome_boruta', 'melhores_modelos',
    'melhor_cv_auc_boruta', 'df_bench', 'top4_nomes', 'features_confirmadas',
    'features_tentativas', 'features_finais', 'df_model_treino', 'df_model_teste',
    'y_treino', 'y_teste', 'y_treino_aligned', 'variaveis_sensiveis', 'labels_sensiveis',
    'group_labels_translation', 'df_teste_boruta', 'df_subgrupos_boruta', 'df_dca_boruta',
    'leakage_vars', 'num_cols_final', 'cat_cols_final', 'df_rank_boruta', 'df_ranking_boruta',
    # Full pipeline
    'y_prob_full', 'y_pred_full', 'modelo_final_full', 'nome_eleito_full', 'melhores_modelos_full',
    'melhor_cv_auc_full', 'X_full_train', 'X_full_test', 'feature_labels', 'df_teste_full',
]


def _catboost_clone_shim():
    """Compatibility shim (no effect on values): CatBoost returns numpy scalars
    in get_params(), as deep copies, and sklearn.clone (1.8) then fails its
    identity check ('Cannot clone object CatBoostClassifier ... modifies
    parameter l2_leaf_reg'). Converting to Python scalars keeps the same values."""
    import numpy as np
    from catboost import CatBoostClassifier
    original = CatBoostClassifier.get_params

    def get_params(self, deep=True):
        return {k: (v.item() if isinstance(v, np.generic) else v)
                for k, v in original(self, deep=deep).items()}

    CatBoostClassifier.get_params = get_params


def main(nb_path, run_dir, cell_range, state_path, fix_path=None, skip=(), force_features=None):
    _catboost_clone_shim()
    """force_features: list of features that replaces the Boruta selection right
    after the Boruta cell (the published set, for comparability: Boruta flips
    borderline features between software environments)."""
    first, last = map(int, cell_range.split('-'))
    forced = False
    nb = json.load(open(nb_path))
    patch = open(fix_path).read() if fix_path else None
    state_path = os.path.abspath(state_path)
    os.chdir(run_dir)
    plt.show = lambda *a, **k: plt.close('all')
    # Cells run inside a module registered as __main__ (as in Jupyter), so that
    # classes defined in the notebook (e.g. CastToString) can be pickled.
    import types
    nb_module = types.ModuleType('__main__')
    sys.modules['__main__'] = nb_module
    ns = nb_module.__dict__
    t_all = time.time()
    for i in range(first, last + 1):
        cell = nb['cells'][i]
        if cell['cell_type'] != 'code' or i in skip:
            continue
        src = ''.join(cell['source'])
        src = '\n'.join(l for l in src.splitlines() if not l.lstrip().startswith(('%', '!')))
        if patch and LOAD_START in src:
            a, b = src.index(LOAD_START), src.index(LOAD_END) + len(LOAD_END)
            src = src[:a] + patch + src[b:]
            print(f'>>> [cell {i}] date fix applied', flush=True)
        t0 = time.time()
        print(f'\n>>>>>>>>>> CELL {i} <<<<<<<<<<', flush=True)
        try:
            exec(compile(src, f'<cell {i}>', 'exec'), ns)
        except Exception:
            traceback.print_exc()
            print(f'>>> FAILED at cell {i}', flush=True)
            break
        finally:
            plt.close('all')
        if force_features and not forced and 'features_confirmadas' in ns:
            original = list(ns['features_confirmadas'])
            ns['features_confirmadas'] = list(force_features)
            ns['features_tentativas'] = []
            if 'features_rejeitadas' in ns:
                ns['features_rejeitadas'] = [f for f in ns['features_rejeitadas'] if f not in force_features]
            forced = True
            print(f'>>> [cell {i}] Boruta selection in this run: {original}', flush=True)
            print(f'>>> [cell {i}] REPLACED by the published set: {list(force_features)}', flush=True)
        print(f'>>> cell {i} done in {time.time() - t0:.0f}s', flush=True)
    state = {k: ns[k] for k in STATE_VARS if k in ns}
    with open(state_path, 'wb') as f:
        pickle.dump(state, f)
    print(f'\n>>> state saved ({sorted(state)}) in {time.time() - t_all:.0f}s total', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    opts = {}
    for flag in ('--fix', '--skip', '--force-features'):
        if flag in args:
            k = args.index(flag)
            opts[flag] = args[k + 1]
            args = args[:k] + args[k + 2:]
    skip = tuple(int(x) for x in opts['--skip'].split(',')) if '--skip' in opts else ()
    ff = opts['--force-features'].split(',') if '--force-features' in opts else None
    main(*args, fix_path=opts.get('--fix'), skip=skip, force_features=ff)
