# Hospital Mortality Prediction Pipeline

> External Temporal Validation · Training 2022–2023 → Test 2024–2025

This repository contains the analysis code associated with the paper [**XXXXXXXXXXXXXXXXXXXXXXXXXXX**].

## Overview

A machine learning pipeline for predicting in-hospital mortality using **external temporal validation**: models trained on 2022–2023 data (N=1,729) and evaluated on an independent 2024–2025 cohort (N=943). The study includes fairness analysis across demographic subgroups (sex, race/ethnicity, age group, education level, marital status, and municipality).

## Repository Structure

```
.
├── obito_hospitalar_final.ipynb   # Main notebook — full pipeline
├── requirements.txt               # Python dependencies
├── .gitignore                     # Files excluded from the repository
└── README.md                      # This file
```

> ⚠️ **Raw data files are not included** in this repository as they contain protected clinical information subject to Brazilian data protection law (LGPD — Lei nº 13.709/2018). See the [Data Access](#data-access) section below.

## Methods

### Feature Selection
- **Boruta** (Random Forest wrapper) → 9 confirmed features
- Alternative pipeline using **all available clinical variables** (39 features) for comparison

### Models
- Random Forest
- Gradient Boosting
- HistGradient Boosting
- XGBoost

Hyperparameters optimized via `RandomizedSearchCV` (50 iterations, temporal 5-fold CV).

### Performance Metrics
- AUC-ROC
- Sensitivity and specificity
- Harmonic mean of sensitivity/specificity (MH-Recall)
- Brier Score
- Decision Curve Analysis (DCA)

### Fairness Analysis
Forest plots, calibration curves by subgroup, DCA by subgroup, and SHAP analysis per sensitive variable. Confidence intervals via stratified bootstrap (n=1,000 resamples).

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
jupyter notebook obito_hospitalar_final.ipynb
```

Execute cells sequentially. The flags `SKIP_BORUTA`, `SKIP_BENCHMARK`, `SKIP_OTIMIZACAO`, and `SKIP_FULL_TRAIN` can be set to `True` to load pre-trained models instead of re-running time-consuming steps.

## Data Access

The original data are restricted and cannot be made publicly available due to the **Brazilian General Data Protection Law (LGPD — Lei nº 13.709/2018)**. Researchers interested in accessing the data for replication purposes should contact the corresponding author and, if approved, sign a Data Use Agreement (DUA).

**Contact:** [XXXXXXXXXXXXXXXXXXXXXXXXXXXX]

## Boruta Pipeline — Selected Features

| Variable | Description |
|---|---|
| `tempo_permanencia` | Length of hospital stay (days) |
| `tempo_ultima_internacao_internacao_atual` | Days since last hospitalization |
| `internacoes_ultimos_365_dias` | Hospitalizations in the last 365 days |
| `internacoes_ultimos_30_dias` | Hospitalizations in the last 30 days |
| `internacoes_ultimos_7_dias` | Hospitalizations in the last 7 days |
| `primeiro_albumina` | First albumin value |
| `ultimo_albumina` | Last albumin value |
| `ultimo_ureia` | Last urea value |
| `ultimo_pcr` | Last C-reactive protein value |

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
