# =============================================================================
# FIX for obito_EN_strategy.ipynb: admission-date parsing (found during the
# JECP revision, 2026-11-21)
#
# PROBLEM
#   The loading cell concatenates both files and parses dates once:
#       pd.to_datetime(df_concat['data_internacao'], format='mixed', dayfirst=True)
#   coorte_2022_2023_sinais_reprocessados.csv stores ISO dates (YYYY-MM-DD).
#   With pandas 3.x (the version used for the paper; requirements.txt does not
#   pin pandas), this call reads ISO dates DAY-FIRST: day and month are swapped
#   whenever day <= 12 (verified with pandas 3.1.1: '2022-01-05' -> 1 May 2022).
#   pandas 2.x reads them correctly. That affects 615 of 1,729 admissions. The year is
#   preserved, so the 2024-01-01 cut still looks right (451/537 by year), but
#   the order WITHIN each year is scrambled. Because the index admission is the
#   LAST admission of each patient:
#     - 60 development and 9 validation patients got the wrong index admission;
#     - 22 development and 2 validation patients who died were labelled survivors
#       (published 290 / 201 deaths; correct 312 / 204, the extra validation
#       death coming from an admission duplicated across the two extracts);
#     - predictors for those patients came from the wrong admission;
#     - the chronological order used by TimeSeriesSplit was scrambled.
#   Reproduced exactly from the source extracts: with the swap, all 28 missing-
#   value counts printed by the notebook match; with correct dates, they do not.
#   With the swapped order, 24 patients have admissions dated AFTER their death.
#
# HOW TO APPLY
#   In the loading cell (the one starting "Load and normalise column names"),
#   replace everything from `df_raw_a = ...` down to and including
#   `df_concat = df_concat.sort_values('data_internacao').reset_index(drop=True)`
#   with the code below. Nothing else needs to change. Then re-run the whole
#   notebook (SKIP_* = False): every model, table and figure changes.
# =============================================================================

FORMATOS_ISO   = ['%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S', '%Y-%m-%d']
FORMATOS_BARRA = {'dia_primeiro': ['%d/%m/%Y %H:%M:%S', '%d/%m/%Y'],
                  'mes_primeiro': ['%m/%d/%Y %H:%M:%S', '%m/%d/%Y']}
CATEGORIAS_OBITO_CHECK = ['OBITO +24 HORAS', 'OBITO -24 HORAS']


def _parse_todos(s, formatos):
    """Returns the parsed series if ONE of the formats parses every value."""
    for fmt in formatos:
        d = pd.to_datetime(s, format=fmt, errors='coerce')
        if d.notna().all():
            return d, fmt
    return None, None


def parse_datas_estrito(serie, rotulo):
    """Explicit date parsing for one source file. Refuses ambiguous input
    instead of guessing (no format='mixed', no dayfirst)."""
    s = serie.astype(str).str.strip()
    d, fmt = _parse_todos(s, FORMATOS_ISO)
    if d is None:
        d_dia, f_dia = _parse_todos(s, FORMATOS_BARRA['dia_primeiro'])
        d_mes, f_mes = _parse_todos(s, FORMATOS_BARRA['mes_primeiro'])
        if d_dia is not None and d_mes is not None and not d_dia.equals(d_mes):
            raise ValueError(f'{rotulo}: dates are ambiguous (both DD/MM and MM/DD fit). '
                             'Check the file and set the format manually.')
        d, fmt = (d_dia, f_dia) if d_dia is not None else (d_mes, f_mes)
    if d is None:
        raise ValueError(f'{rotulo}: no known date format parses every value. Examples: '
                         f'{s.head(3).tolist()}')
    print(f'  {rotulo}: data_internacao parsed with format {fmt!r} '
          f'({d.min().date()} to {d.max().date()})')
    return d


df_raw_a = _normalizar_colunas(_ler_csv(ARQUIVO_TREINO))
df_raw_b = _normalizar_colunas(_ler_csv(ARQUIVO_TESTE))

# 1. Parse each file separately, with an explicit and verified format
df_raw_a['data_internacao'] = parse_datas_estrito(df_raw_a['data_internacao'], '2022-2023 file')
df_raw_b['data_internacao'] = parse_datas_estrito(df_raw_b['data_internacao'], '2024-2025 file')
df_raw_a['_arquivo_origem'] = '2022-2023'
df_raw_b['_arquivo_origem'] = '2024-2025'

# 2. Concatenate; the same admission can appear in both extracts (31 cases):
#    keep the copy from the later extract (more complete discharge data)
df_concat = pd.concat([df_raw_a, df_raw_b], axis=0, ignore_index=True)
n_dup = df_concat.duplicated('n_internacao', keep=False).sum() // 2
df_concat = df_concat.drop_duplicates('n_internacao', keep='last')
print(f"\nConcatenated dataset: {df_concat.shape} "
      f"({n_dup} admissions present in both extracts kept once)")

# 3. Stable chronological sort (ties on the same day keep file order)
df_concat = (df_concat.sort_values(['data_internacao', '_arquivo_origem'], kind='stable')
             .drop(columns=['_arquivo_origem'])
             .reset_index(drop=True))

# 4. Sanity check: no admission may be dated after the patient's death
_obito = df_concat[COLUNA_ALVO].isin(CATEGORIAS_OBITO_CHECK)
_data_obito = df_concat[_obito].groupby('prontuario')['data_internacao'].min()
_apos_obito = df_concat['data_internacao'] > df_concat['prontuario'].map(_data_obito)
if _apos_obito.any():
    raise ValueError(f'{_apos_obito.sum()} admissions dated after the patient\'s death: '
                     'the dates are being misread.')
print('✓ Date check: no admission dated after the patient\'s death')

# Expected after the fix (pac_last): 988 development patients (312 deaths) and
# 679 validation patients (204 deaths). Publication: 290 and 201.
