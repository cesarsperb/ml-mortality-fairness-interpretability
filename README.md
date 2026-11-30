# Hospital Mortality Prediction Pipeline

> Temporal Validation · Development 2022–2023 → Validation 2024–2025

This repository contains the analysis code, notebooks, publication figures, and aggregate results for the manuscript:

> **"Development and temporal validation of machine learning models to predict in-hospital mortality in a Brazilian public hospital: calibration and clinical utility across patient subgroups"**

For a detailed summary of the methodological updates introduced during the JECP revision (November 2026)—including the strict admission-date parsing fix, calibration hierarchy, decision curve analysis with bootstrap CIs, Debray cohort comparison, and subgroup precision diagnostics—see [CHANGES_JECP_revision.md](CHANGES_JECP_revision.md).

<p align="center">
  <img src="revision/figures/Graphical_abstract.png" alt="Graphical abstract summarizing study design, CatBoost model performance, subgroup validation, and clinical utility" width="95%">
</p>

> ⚠️ **No raw or patient-level data are included** in this repository. Clinical records are protected under Brazilian data protection law (LGPD — Lei nº 13.709/2018), and trained model pickles (`.pkl`) and patient-level predictions are excluded via `.gitignore`. See [Data Access](#data-access).

---

## Main Results

### 1. Cohort Construction and Temporal Shift

From **2,672** raw admissions extracted from the hospital information system (AGHU, HE-UFPel / HU Brasil) across 2022–2023 (1,729 records) and 2024–2025 (943 records), **31** admissions appearing in both extracts were counted once (**2,641** unique admissions). Retaining only the last admission per patient yielded **1,669** unique patients; removing **2** records dated after 31 December 2025 produced two strictly non-overlapping temporal cohorts (cut-off 1 January 2024):

- **Development cohort (2022–2023):** $n = 988$ patients — 312 deaths (31.6%), 676 survivors (68.4%)
- **Validation cohort (2024–2025):** $n = 679$ patients — 204 deaths (30.0%), 475 survivors (70.0%)

Sociodemographic characteristics and laboratory distributions were stable between periods (all $\text{SMD} < 0.15$). A Debray membership model distinguished the two cohorts with $c = 0.82$ (95% CI 0.80–0.84), largely driven by administrative recoding of admitting specialties between periods (23% of validation patients fell into categories absent from development); excluding specialty lowered $c$ to $0.70$ (0.68–0.73), and using laboratory tests alone lowered it to $0.66$ (0.64–0.69). Linear-predictor distributions remained closely aligned (Full model mean [SD]: −1.66 [3.00] in development OOF vs. −1.51 [2.87] in validation).

<p align="center">
  <img src="revision/figures/Figure_1.png" alt="Figure 1: Flowchart of cohort construction and temporal split into development (2022–2023) and validation (2024–2025) cohorts" width="70%">
</p>

---

### 2. Overall Discrimination and Calibration

Across 29 classifiers benchmarked with temporal cross-validation (`TimeSeriesSplit`, $k=5$), the top-4 models (CatBoost, Random Forest, Gradient Boosting, and HistGradient Boosting) were tuned via `RandomizedSearchCV` (50 iterations). Using the pre-specified multi-metric CV rank criterion (AUC-ROC, Brier Score, and sensitivity at threshold 0.50), **CatBoost was selected in both pipelines**.

| Pipeline | Elected Model | AUC-ROC (95% CI) | CITL (95% CI) | Slope (95% CI) | O/E Ratio | ICI | Brier | Sens / Spec @ 0.50 |
|---|---|---|---|---|---|---|---|---|
| **Full** (33 predictors) | **CatBoost** | **0.926** (0.903–0.944) | −0.06 (−0.32 to 0.20) | 0.90 (0.77–1.04) | 0.98 | 0.015 | 0.098 | 0.711 / 0.926 |
| **Boruta** (9 lab predictors) | **CatBoost** | **0.921** (0.897–0.941) | −0.03 (−0.28 to 0.22) | 0.97 (0.82–1.11) | 0.99 | 0.016 | 0.096 | 0.721 / 0.937 |

Both models retained high discrimination and strong calibration in temporal validation: mean predicted risks were **30.6%** (Full) and **30.3%** (Boruta) against an observed mortality of **30.0%**, LOESS calibration curves tracked the ideal diagonal closely across deciles, and post-hoc logistic recalibration from development OOF predictions did not improve calibration. At the development-derived Youden threshold (0.26 for Full; 0.34 for Boruta), sensitivity increased to **0.853** (specificity 0.832) and **0.779** (specificity 0.888), respectively.

<p align="center">
  <img src="revision/figures/Figure_2.png" alt="Figure 2: Calibration plots and predicted-risk distributions for the Full (A) and Boruta (B) CatBoost models in the validation cohort" width="90%">
</p>

All four tuned tree-based algorithms achieved similar discrimination in the validation cohort (AUC-ROC 0.919–0.929 in the Full pipeline and 0.910–0.921 in the Boruta pipeline), though class-weighted Random Forest exhibited worse probability calibration (higher Brier Score: 0.112 vs. 0.098):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="revision/figures/Figure_A1.png" alt="Figure A1: ROC curves of the top-4 optimized models in the Full pipeline" width="100%"><br>
      <sub><b>Figure A1.</b> ROC curves of the four optimized algorithms — Full pipeline (33 predictors).</sub>
    </td>
    <td align="center" width="50%">
      <img src="revision/figures/Figure_A2.png" alt="Figure A2: ROC curves of the top-4 optimized models in the Boruta pipeline" width="100%"><br>
      <sub><b>Figure A2.</b> ROC curves of the four optimized algorithms — Boruta pipeline (9 predictors).</sub>
    </td>
  </tr>
</table>

---

### 3. Clinical Utility (Decision Curve Analysis)

Overall, both the Full and Boruta models added positive net benefit over both default strategies (*treat all* and *treat none*) at every pre-specified threshold from **5% to 50%**, with bootstrap 95% CIs excluding zero (Full model gain over best default: +0.011 at 5%, +0.034 at 10%, +0.104 at 20%, and +0.204 at 30%). At a **30%** risk threshold, the Full model avoided **48 unnecessary interventions per 100 patients** compared with treating all patients.

- **By sex (Figure 3):** Net benefit curves were broadly comparable in women ($n=362$, 29% mortality) and men ($n=317$, 31% mortality), consistently exceeding default strategies across clinically relevant thresholds (from 10% upwards in men and 5% upwards in women).

<p align="center">
  <img src="revision/figures/Figure_3.png" alt="Figure 3: Decision curves by sex for the Full model in the validation cohort" width="90%">
</p>

- **By age group (Figure 4):** Because baseline mortality rises steeply with age (14% under 50 years vs. 37% in 65–79 years and 34% in ≥80 years), *treating all* is already a strong strategy at very low thresholds in older adults. Consequently, in patients aged **65–79** and **≥80 years**, net benefit at **5% and 10%** thresholds could not be distinguished from *treat all* (95% CIs crossed zero). From **15% upwards**, the model added clear net benefit across every sex, race/color, and age subgroup.

<p align="center">
  <img src="revision/figures/Figure_4.png" alt="Figure 4: Decision curves by age group for the Full model in the validation cohort" width="90%">
</p>

---

### 4. Subgroup Validation, Calibration, and Precision

Only **5 of 17** sociodemographic subgroups met the minimum sample-size adequacy threshold of at least 100 deaths and 100 survivors (women, White Population, no education, without partner, and Pelotas residents); men were just below at 98 deaths, and all other subgroups (6–94 deaths) yielded exploratory estimates.

- **Sex:** Discrimination and calibration were similar between women and men (AUC-ROC 0.919 vs. 0.934, difference −0.016 [−0.059 to 0.025]; CITL 0.07 vs. −0.21, difference +0.29 [−0.28 to 0.80]). Sensitivity at threshold 0.50 was lower in women (**0.651 vs. 0.776**; difference **−0.125**, 95% CI −0.246 to 0.001; Boruta difference −0.066 [−0.183 to 0.056]). With 106 and 98 deaths, the minimum detectable difference at 80% power was 0.18, making this estimate imprecise and motivating prospective sex-stratified monitoring rather than definitive claims of equity or bias.
- **Race/color:** Discrimination was similar in Black and White patients (AUC-ROC 0.941 vs. 0.922), though the Black Population subgroup had only 33 deaths.
- **Age group:** Discrimination was lower in patients aged **65–79 years** (AUC-ROC 0.879) than in those aged 50–64 (0.937) or under 50 (0.983), and the calibration slope in ages 65–79 was **0.74** (95% CI 0.56–0.91), indicating overly extreme risk predictions in this age band while calibration-in-the-large remained near zero across all groups.

<p align="center">
  <img src="revision/figures/Figure_A4.png" alt="Figure A4: Subgroup calibration plots for the Full model by sex, race/color, and age group" width="80%">
</p>

---

### 5. Interpretability (SHAP Analysis)

In the Full CatBoost model, the **five predictors with the largest mean absolute SHAP values were all routine laboratory tests** recorded at the first admission assessment: **last urea**, **last C-reactive protein**, **last leukocytes**, **last hemoglobin**, and **last albumin**. Higher urea, C-reactive protein, and leukocyte values and lower hemoglobin and albumin values shifted predicted risk upward, while administrative and diagnostic variables contributed less. This explains why the parsimonious **9-predictor Boruta laboratory model** closely matches the 33-predictor Full model and offers a practical alternative when full clinical/administrative capture is unavailable.

<p align="center">
  <img src="revision/figures/Figure_A3.png" alt="Figure A3: SHAP summary beeswarm plot of the top 20 predictors in the Full CatBoost model" width="75%">
</p>

---

## Codebase and Analysis Pipeline

### Core Scripts and Notebooks

| File | Role |
|---|---|
| `obito_EN_strategy.ipynb` | Main pipeline notebook (`pac_last` strategy): strict date parsing, deduplication, temporal split, Boruta feature selection, 29-model temporal CV benchmark, top-4 `RandomizedSearchCV` tuning, model election, and baseline figures/tables. |
| `revision/fix_dates_patch.py` | Explicit per-extract date parser (`parse_datas_estrito`) that avoids pandas 3.x day/month swapping on ISO dates, removes 31 cross-extract duplicate admissions, and asserts no admission is dated after death. |
| `revision/run_notebook_cells.py` | Non-interactive runner for `obito_EN_strategy.ipynb` (Agg backend, CatBoost/scikit-learn 1.8 clone shim) that persists fitted models, splits, and predictions into a local `.pkl` state file. |
| `revision/revision_analyses.py` | Statistical evaluation module implementing DeLong AUC-ROC CIs, full calibration hierarchy (CITL, slope, O/E, ICI/E50/E90, LOESS curves, OOF logistic recalibration), DCA with bootstrap CIs & standardized net benefit, Debray cohort comparison (SMDs, membership model, LP distributions), and subgroup difference & power/precision diagnostics. Includes a standalone synthetic smoke test. |
| `revision/postprocess_rerun.py` | End-to-end verification and reporting driver: validates reproduction of the submitted analysis, compares submitted vs. corrected top-4 models and Boruta features, runs `revision_analyses.run_all()`, and writes `revision/results/` tables and `revision/figures/diagnostics/` plots. |
| `revision/make_figures.py` | Generates 600-dpi Wiley-formatted publication figures (`Figure_2`, `Figure_3`, `Figure_4`) from `corrected_state.pkl` and optionally exports local validation predictions (kept gitignored). |
| `revision/make_supp_figures.py` | Generates Supplementary Figures `Figure_A1`–`Figure_A4` (top-4 ROC curves, SHAP beeswarm using `revision/notebook_label_dicts.json`, and 8-panel subgroup calibration). |
| `revision/notebook_label_dicts.json` | Portuguese-to-English feature and category label translation dictionaries used in SHAP and figure plotting. |
| `obito_EN_comparison.ipynb` / `subgroup_top4_evaluation.ipynb` | Cross-strategy (`pac_last`, `pac_first`, `adm`) and top-4 subgroup comparison notebooks from the initial submission (retained for record; not re-run for the JECP revision). |

### Repository Structure

```
.
├── obito_EN_strategy.ipynb            # Main notebook — corrected full pipeline (pac_last strategy)
├── obito_EN_comparison.ipynb          # Cross-strategy comparison notebook (initial submission)
├── subgroup_top4_evaluation.ipynb     # Top-4 subgroup evaluation notebook (initial submission)
├── CHANGES_JECP_revision.md           # Changelog for the JECP revision (November 2026)
├── requirements.txt                   # Pinned Python dependencies (Python 3.13.9)
├── .gitignore                         # Excludes raw data, patient predictions, and model pickles
├── LICENSE                            # MIT License
├── README.md                          # This file
├── revision/                          # JECP revision code, publication figures, and aggregate results
│   ├── fix_dates_patch.py             # Strict admission-date parsing and consistency checks
│   ├── run_notebook_cells.py          # Non-interactive runner for obito_EN_strategy.ipynb
│   ├── revision_analyses.py           # Calibration, DeLong CI, DCA, subgroup precision, Debray comparison
│   ├── postprocess_rerun.py           # Reproducibility verification and revision post-processing
│   ├── make_figures.py                # Generates revised manuscript Figures 2–4
│   ├── make_supp_figures.py           # Generates revised Supplementary Figures A1–A4
│   ├── notebook_label_dicts.json      # Predictor and subgroup PT→EN label dictionaries
│   ├── figures/                       # Revised publication figures (PNG)
│   │   ├── Graphical_abstract.png
│   │   ├── Figure_1.png               # Cohort construction flowchart
│   │   ├── Figure_2.png               # Calibration plots (Full and Boruta CatBoost)
│   │   ├── Figure_3.png               # Decision curves by sex (Full model)
│   │   ├── Figure_4.png               # Decision curves by age group (Full model)
│   │   ├── Figure_A1.png              # Supplementary: ROC curves, Full pipeline
│   │   ├── Figure_A2.png              # Supplementary: ROC curves, Boruta pipeline
│   │   ├── Figure_A3.png              # Supplementary: SHAP summary plot, Full model
│   │   ├── Figure_A4.png              # Supplementary: Subgroup calibration, Full model
│   │   └── diagnostics/               # 40 calibration, recalibration, and subgroup DCA plots
│   └── results/                       # Aggregate revision tables and metrics (no patient-level data)
│       ├── revision_tables.xlsx       # 16 sheets covering global, threshold, DCA, subgroup & precision tables
│       ├── table1_development_vs_validation.csv
│       ├── dca_subgroups_thresholds.csv
│       ├── a11_subgroup_dca.csv
│       ├── top4_full_submitted_vs_corrected.csv
│       ├── top4_boruta_submitted_vs_corrected.csv
│       ├── boruta_features_submitted_vs_corrected.csv
│       └── key_numbers.json
├── pac_last/                          # Main strategy outputs (updated from corrected notebook run)
│   ├── article_figures/               # Regenerated notebook figures and performance tables
│   ├── supplementary/                 # Regenerated supplementary notebook figures and tables
│   └── subgrupos_top4/                # Initial submission top-4 subgroup outputs
├── pac_first/                         # Alternative strategy (first admission; initial submission)
├── adm/                               # Alternative strategy (all admissions; initial submission)
├── comparison/                        # Cross-strategy comparison figures (initial submission)
└── cross_strategy_*.csv               # Cross-strategy summary tables (initial submission)
```

---

## Boruta Pipeline — Selected Features (9 confirmed)

| Variable | Description |
|---|---|
| `primeiro_c_reativa` | First C-reactive protein value |
| `ultimo_c_reativa` | Last C-reactive protein value |
| `primeiro_ureia` | First urea value |
| `ultimo_ureia` | Last urea value |
| `ultimo_albumina` | Last albumin value |
| `ultimo_creatinina` | Last creatinine value |
| `ultimo_hemoglobina` | Last hemoglobin value |
| `ultimo_leococitos_hemograma` | Last leukocyte count (blood count) |
| `ultimo_sodio` | Last sodium value |

---

## Reproducibility

### 1. Clone and install pinned dependencies

```bash
git clone https://github.com/cesarsperb/ml-mortality-fairness-interpretability.git
cd ml-mortality-fairness-interpretability

python3.13 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Verify the revision analytics module (no clinical data required)

`revision/revision_analyses.py` includes a synthetic-data smoke test that verifies calibration, DCA, and subgroup diagnostics without needing access to the restricted cohort:

```bash
python revision/revision_analyses.py /tmp/revision_smoke_test
```

### 3. Reproduce the full clinical pipeline (authorized data required)

Place authorized data files in the following gitignored locations (see [Data Access](#data-access)):

```
dataset_2022-2023/coorte_2022_2023_sinais_reprocessados.csv
dataset_2024-2025/coorte_2024_2025_completo.csv
ListaCIDs.xlsx
```

Run the notebook interactively (`jupyter notebook obito_EN_strategy.ipynb`) or execute the complete non-interactive revision workflow:

```bash
# 1. Execute the corrected notebook and save intermediate state (gitignored .pkl)
python revision/run_notebook_cells.py obito_EN_strategy.ipynb . 0-132 corrected_state.pkl

# 2. Generate publication figures (Figures 2–4) and local validation predictions (gitignored)
python revision/make_figures.py corrected_state.pkl revision/figures predicoes_validacao_corrigida.csv

# 3. Generate Supplementary Figures A1–A4
python revision/make_supp_figures.py revision corrected_state.pkl predicoes_validacao_corrigida.csv revision/notebook_label_dicts.json revision/figures

# 4. Run full revision tables & diagnostic plots (requires both submitted and corrected state pickles)
python revision/postprocess_rerun.py published_state.pkl corrected_state.pkl revision/results
```

---

## Software Versions

Pinned versions used for the corrected analysis (see [requirements.txt](requirements.txt)):

| Library | Version |
|---|---|
| Python | 3.13.9 |
| pandas | 3.1.1 |
| NumPy | 2.3.5 |
| scikit-learn | 1.8.0 |
| XGBoost | 3.2.0 |
| LightGBM | 4.6.0 |
| CatBoost | 1.2.10 |
| SHAP | 0.51.0 |
| statsmodels | 0.14.6 |
| Boruta | 0.4.3 |
| SciPy | 1.16.3 |

---

## Data Access

The clinical datasets are restricted and cannot be made publicly available due to patient privacy and the **Brazilian General Data Protection Law (LGPD — Lei nº 13.709/2018)**. Researchers interested in accessing the data or fitted models for replication purposes should contact the corresponding author and, if approved, sign a Data Use Agreement (DUA).

**Contact:** [XXXXXXXXXXXXXXXXXXXXXXXXXXXX]

## Citation

If you use this code in your research, please cite the associated paper:

```
[XXXXXXXXXXXXXXXXXXXXXXXXXXX]
```

## License

This project is licensed under the [MIT License](LICENSE).

```
MIT License

Copyright (c) 2025 Leandro Farias Rodrigues, Rodrigo Alberto Almeida Wedy,
César Brasil Sperb, Isadora Cosenza Vieira da Silva, Ana Carolina Vilela dos Santos,
Marina Borges Longaray, Frederico Schmitt Kremer, Bruno Pereira Nunes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Authors

Leandro Farias Rodrigues, Rodrigo Alberto Almeida Wedy, César Brasil Sperb, Isadora Cosenza Vieira da Silva, Ana Carolina Vilela dos Santos, Marina Borges Longaray, Frederico Schmitt Kremer, Bruno Pereira Nunes.
