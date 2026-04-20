# Hospital Mortality Prediction Pipeline

> External Temporal Validation · Training 2022–2023 → Test 2024–2025

This repository contains the analysis code associated with the paper [**XXXXXXXXXXXXXXXXXXXXXXXXXXX**].

## Overview

A machine learning pipeline for predicting in-hospital mortality using **external temporal validation**: models trained on 2022–2023 data (N=1,591) and evaluated on an independent 2024–2025 cohort (N=862, after removal of patients present in both periods). The study includes fairness analysis across demographic subgroups (sex, race/ethnicity, age group, education level, marital status, and municipality).

## Repository Structure

```
.
├── obito_final_EN_verified.ipynb  # Main notebook — full pipeline
├── requirements.txt               # Python dependencies
├── .gitignore                     # Files excluded from the repository
├── README.md                      # This file
├── article_figures/               # Figures 1–4 and Tables 1–2 (main manuscript)
│   ├── figure_1_roc_full.png
│   ├── figure_2_shap_global_full.png
│   ├── figure_3_shap_sensitive_full.png
│   ├── figure_4_dca_sex_full.png
│   ├── table_1_full_test_performance.csv
│   ├── table_1_full_test_performance.xlsx
│   ├── table_2_boruta_test_performance.csv
│   └── table_2_boruta_test_performance.xlsx
└── supplementary/                 # Figures S1–S10 and Tables S1–S4
    ├── figure_S1_roc_boruta.png
    ├── figure_S2a_consistency_AUC.png
    ├── figure_S3_shap_heatmap_boruta.png
    ├── figure_S4a_shap_beeswarm_sexo_comparative.png
    ├── figure_S4b_shap_dotplot_faixa_etaria.png
    ├── figure_S5_dca_sexo_boruta.png
    ├── figure_S6_dca_raca_cor_boruta.png
    ├── figure_S7_dca_faixa_etaria_boruta.png
    ├── figure_S8_dca_grau_instrucao_boruta.png
    ├── figure_S9_dca_estado_civil_parceiro_boruta.png
    ├── figure_S10_dca_municipio_pelotas_boruta.png
    ├── table_S1_variables.csv
    ├── table_S2_search_spaces.csv
    ├── table_S3_benchmark_full.csv
    └── table_S4_boruta_test_performance.csv
```

> ⚠️ **Raw data files are not included** in this repository as they contain protected clinical information subject to Brazilian data protection law (LGPD — Lei nº 13.709/2018). See the [Data Access](#data-access) section below.

## Methods

### Feature Selection
- **Boruta** (Random Forest wrapper) → 10 confirmed laboratory features
- Alternative pipeline using **all available clinical variables** (39 features) for comparison

### Models
The top-4 classifiers by AUC in the benchmark (14 classifiers evaluated) were selected automatically and optimised via `RandomizedSearchCV`:

- Random Forest *(elected model — Boruta pipeline)*
- Extra Trees
- Gradient Boosting
- XGBoost *(elected model — Full pipeline)*

Hyperparameters optimized via `RandomizedSearchCV` (50 iterations, temporal 5-fold CV).

### Performance Metrics
- AUC-ROC
- Sensitivity and specificity
- F1-score
- Harmonic mean of sensitivity/specificity (MH-Recall)
- Brier Score
- Decision Curve Analysis (DCA)

### Fairness Analysis
Forest plots, calibration curves by subgroup, DCA by subgroup, and SHAP analysis per sensitive variable. Confidence intervals via stratified bootstrap (n=1,000 resamples). Subgroups with fewer than 5 events per class were excluded from bootstrap estimates.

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
jupyter notebook obito_final_EN_verified.ipynb
```

Execute cells sequentially. The flags `SKIP_BORUTA`, `SKIP_BENCHMARK`, `SKIP_OTIMIZACAO`, and `SKIP_FULL_TRAIN` can be set to `True` to load pre-trained models instead of re-running time-consuming steps.

## Data Access

The original data are restricted and cannot be made publicly available due to the **Brazilian General Data Protection Law (LGPD — Lei nº 13.709/2018)**. Researchers interested in accessing the data for replication purposes should contact the corresponding author and, if approved, sign a Data Use Agreement (DUA).

**Contact:** [XXXXXXXXXXXXXXXXXXXXXXXXXXXX]

## Boruta Pipeline — Selected Features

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
| scikit-learn | 1.8.0 |
| xgboost | 3.2.0 |
| shap | 0.51.0 |

## Citation

If you use this code in your research, please cite the associated paper:

```
[XXXXXXXXXXXXXXXXXXXXXXXXXXX]
```

## License

[XXXXXXXXXXXX]

## Authors

[XXXXXXXXXXX]
