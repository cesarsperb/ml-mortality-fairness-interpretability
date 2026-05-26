# Hospital Mortality Prediction Pipeline

> External Temporal Validation · Training 2022–2023 → Test 2024–2025

This repository contains the analysis code associated with the manuscript "Equity, interpretability, and clinical utility of machine learning models to predict in-hospital mortality".

## Overview

A machine learning pipeline for predicting in-hospital mortality using **external temporal validation**: models trained on 2022–2023 data and evaluated on an independent 2024–2025 cohort. The unit of analysis is the **patient** (last admission only): from 2,672 raw records (1,729 from 2022–2023 and 943 from 2024–2025), 1,669 unique patients were retained after deduplication (removal of 1,003 re-admissions), yielding a training set of 988 patients and a test set of 679 patients with no patient overlap between periods. The study includes fairness analysis across demographic subgroups (sex, race/color, age group, education level, marital status, and municipality).

## Repository Structure

```
.
├── obito_EN_strategy.ipynb            # Main notebook — full pipeline (pac_last strategy)
├── obito_EN_comparison.ipynb          # Pipeline comparison across strategies (Full vs Boruta)
├── subgroup_top4_evaluation.ipynb     # Subgroup evaluation — top-4 benchmark models
├── cross_strategy_all_subgroups.csv   # Subgroup metrics across all three strategies
├── cross_strategy_global_metrics.csv  # Global metrics across all three strategies
├── cross_strategy_subgroup_comparison.csv  # Subgroup comparison summary
├── cross_strategy_global_comparison.csv    # Global comparison summary
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Files excluded from the repository
├── README.md                          # This file
├── pac_last/                          # Results — patient-level, last admission (main strategy)
│   ├── article_figures/               # Figures 1–4 and Tables 1–2 (main manuscript)
│   │   ├── figure_1_roc_full.png
│   │   ├── figure_2_shap_global_full.png
│   │   ├── figure_3_shap_sensitive_full.png
│   │   ├── figure_4_dca_sex_full.png
│   │   ├── table_1_full_test_performance.csv
│   │   ├── table_1_full_test_performance.xlsx
│   │   ├── table_2_boruta_test_performance.csv
│   │   └── table_2_boruta_test_performance.xlsx
│   └── supplementary/                 # Figures S1–S10 and Tables S1–S4
│       ├── figure_S1_roc_boruta.png
│       ├── figure_S2a_consistency_AUC.png
│       ├── figure_S2b_consistency_Sensitivity.png
│       ├── figure_S2c_consistency_Specificity.png
│       ├── figure_S2d_consistency_F1.png
│       ├── figure_S3_shap_heatmap_boruta.png
│       ├── figure_S4a_shap_beeswarm_sexo_comparative.png
│       ├── figure_S4b_shap_dotplot_faixa_etaria.png
│       ├── figure_S5_dca_sexo_boruta.png
│       ├── figure_S6_dca_raca_cor_boruta.png
│       ├── figure_S7_dca_faixa_etaria_boruta.png
│       ├── figure_S8_dca_grau_instrucao_boruta.png
│       ├── figure_S9_dca_estado_civil_parceiro_boruta.png
│       ├── figure_S10_dca_municipio_pelotas_boruta.png
│       ├── table_S1_variables.csv
│       ├── table_S2_search_spaces.csv
│       ├── table_S3_benchmark_full.csv
│       └── table_S4_boruta_test_performance.csv
├── pac_first/                         # Results — patient-level, first admission (alternative strategy)
│   ├── article_figures/
│   └── supplementary/
├── adm/                               # Results — all admissions, no deduplication (alternative strategy)
│   ├── article_figures/
│   └── supplementary/
└── comparison/                        # Cross-strategy comparison figures and outputs
```

> ⚠️ **Raw data files are not included** in this repository as they contain protected clinical information subject to Brazilian data protection law (LGPD — Lei nº 13.709/2018). See the [Data Access](#data-access) section below.

## Methods

### Unit of Analysis
Each patient is represented by their **last (most recent) admission** in the study period. Records were sorted chronologically and deduplicated by patient ID (`prontuario`), retaining only the last admission. This ensures independence between observations and converts the unit of analysis from admissions to patients. Two alternative strategies were also evaluated (first admission per patient and all admissions) and presented similar results in the stratified bootstrap analysis, with few differences between pipelines, subgroups, and evaluated metrics.

### Dataset Partitioning
- **Training set:** 988 patients, last admission in 2022–2023 (mortality prevalence: 29.4%)
- **Test set:** 679 patients, last admission in 2024–2025 (mortality prevalence: 29.6%)
- **Patient overlap between sets:** 0 (no data leakage)

### Feature Selection
- **Boruta** (Random Forest wrapper) → 10 confirmed laboratory features
- Alternative pipeline using **all available clinical variables** (33 features) for comparison

### Models
29 classifiers were evaluated via temporal cross-validation (TimeSeriesSplit, k=5). The top-4 by AUC in the benchmark were selected automatically and optimised via `RandomizedSearchCV` (50 iterations):

- CatBoost
- AdaBoost
- Random Forest
- Extra Trees

### Model Selection Criterion
The final model was selected by the **lowest mean aggregate rank** across three metrics computed per fold in temporal cross-validation (TimeSeriesSplit, k=5): AUC-ROC, Brier Score, and sensitivity (threshold 0.5). Equal weights were assigned to each metric. In case of ties, the model with the highest mean CV AUC-ROC was elected. The same criterion and the same cross-validation scheme (TimeSeriesSplit, k=5) were used both for hyperparameter optimisation (RandomizedSearchCV) and for final model election, ensuring no temporal leakage at any stage of the pipeline.

- **Elected model — Full pipeline:** Random Forest (AUC = 0.920)
- **Elected model — Boruta pipeline:** Extra Trees (AUC = 0.905)

### Performance Metrics
- AUC-ROC
- Sensitivity and specificity
- F1-score
- Harmonic mean of sensitivity/specificity (MH-Recall)
- Brier Score
- Decision Curve Analysis (DCA), AUC-DCA summarised over 5–50% threshold range

### Fairness Analysis
Forest plots, calibration curves by subgroup, DCA by subgroup, and SHAP analysis per sensitive variable. Confidence intervals via stratified bootstrap (n=1,000 resamples). Subgroups with fewer than 5 events in any class were excluded from bootstrap estimates.

### SHAP Interpretability
- **Full pipeline (Random Forest):** top-3 predictors — Last C-Reactive Protein (0.080), Last Urea (0.076), Last Leukocytes (0.045)
- **Boruta pipeline (Extra Trees):** top-3 predictors — Last Urea (0.124), Last C-Reactive Protein (0.118), Last Albumin (0.041)

## Reproducibility

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Prepare the data

Data files must be placed in the following structure (not included — see [Data Access](#data-access)):

```
dataset_2022-2023/
└── coorte_2022_2023_sinais_reprocessados.csv

dataset_2024-2025/
└── coorte_2024_2025_completo.csv

ListaCIDs.xlsx
```

### 4. Run the notebook

```bash
jupyter notebook obito_EN_strategy.ipynb
```

Execute cells sequentially. The flags `SKIP_BORUTA`, `SKIP_BENCHMARK`, `SKIP_OTIMIZACAO`, and `SKIP_FULL_TRAIN` can be set to `True` to load pre-trained models instead of re-running time-consuming steps. After running `obito_EN_strategy.ipynb` for all three strategies (`pac_last`, `pac_first`, `adm`), run `obito_EN_comparison.ipynb` for cross-strategy comparison and `subgroup_top4_evaluation.ipynb` for subgroup benchmark evaluation.

## Data Access

The original data are restricted and cannot be made publicly available due to the **Brazilian General Data Protection Law (LGPD — Lei nº 13.709/2018)**. Researchers interested in accessing the data for replication purposes should contact the corresponding author and, if approved, sign a Data Use Agreement (DUA).

**Contact:** [XXXXXXXXXXXXXXXXXXXXXXXXXXXX]

## Boruta Pipeline — Selected Features (10 confirmed)

| Variable | Description |
|---|---|
| `ultimo_albumina` | Last albumin value |
| `primeiro_c_reativa` | First C-reactive protein value |
| `ultimo_c_reativa` | Last C-reactive protein value |
| `ultimo_sodio` | Last sodium value |
| `primeiro_ureia` | First urea value |
| `ultimo_ureia` | Last urea value |
| `ultimo_hemoglobina` | Last hemoglobin value |
| `ultimo_creatinina` | Last creatinine value |
| `primeiro_leococitos_hemograma` | First leukocyte count (blood count) |
| `ultimo_leococitos_hemograma` | Last leukocyte count (blood count) |

## Software Versions

| Library | Version |
|---|---|
| Python | 3.x |
| scikit-learn | 1.8.0 |
| xgboost | 3.2.0 |
| lightgbm | 4.6.0 |
| catboost | 1.2.10 |
| shap | 0.51.0 |

## Citation

If you use this code in your research, please cite the associated paper:

```
[XXXXXXXXXXXXXXXXXXXXXXXXXXX]
```

## License
 
This project is licensed under the [MIT License](LICENSE).
 
```
MIT License
 
Copyright (c) 2025 Leandro Farias Rodrigues, Rodrigo Albertho Almeida Wedy,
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

Leandro Farias Rodrigues, Rodrigo Albertho Almeida Wedy, César Brasil Sperb, Isadora Cosenza Vieira da Silva, Ana Carolina Vilela dos Santos, Marina Borges Longaray, Frederico Schmitt Kremer, Bruno Pereira Nunes.

