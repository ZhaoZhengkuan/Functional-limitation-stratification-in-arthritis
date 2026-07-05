# Interpretable Risk Stratification for Severe Physical Functional Limitation in Adults With Arthritis

Reproducible analysis code for an interpretable, non-proximal machine-learning
model that risk-stratifies severe physical functional limitation in adults with
doctor-diagnosed arthritis, using routinely available variables from the
National Health and Nutrition Examination Survey (NHANES).

The pipeline develops and temporally validates the model, evaluates
discrimination, calibration, decision-curve utility, threshold behaviour,
subgroup performance, and SHAP/permutation interpretability, and performs an
updated-cycle (2021–2023 NHANES Functioning questionnaire, FNQ440) bridge
analysis with cross-fitted recalibration.

---

## Repository structure

```
.
├── src/
│   ├── config.py                                  # Centralised paths & settings (edit via env vars)
│   ├── model_utils.py                             # Data cleaning, feature engineering, pipelines, calibration
│   ├── step1_model_development_validation.py      # Train + temporally validate the main model
│   ├── step2_performance_fairness_interpretability.py  # Thresholds, subgroups, permutation/SHAP, sensitivity
│   └── step3_bridge_recalibration_artifacts.py    # FNQ440 bridge, recalibration, variable dictionary, artifacts
├── data/                                          # Input CSVs (not distributed; see Data section)
│   └── post2021/                                  # Converted 2021–2023 component CSVs for the bridge analysis
├── outputs/                                       # All generated tables, source data, and model artifacts
├── requirements.txt
├── LICENSE
├── CITATION.cff
└── README.md
```

## Requirements

- Python ≥ 3.10
- Dependencies pinned in [`requirements.txt`](requirements.txt)

Install into a fresh virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

This repository contains **analysis code only**. It does not include raw or
harmonised NHANES data, manuscript text, or figures. NHANES data are publicly
available from the U.S. National Center for Health Statistics
(https://wwwn.cdc.gov/nchs/nhanes/).

> **Scope note.** By design, this repository performs model development,
> validation, evaluation, and interpretability, and writes the numerical
> **source data** (CSV) underlying every table and figure panel to `outputs/`.
> Figure *rendering* is intentionally out of scope: the publication-ready
> figures and their source data are distributed separately with the manuscript
> submission package. This keeps the repository a clean, dependency-light
> reproduction of the analysis itself.

The scripts expect two prepared inputs (produced by upstream harmonisation that
is outside the scope of this repository):

| Path | Description |
| --- | --- |
| `data/main_preliminary_analytic_dataset.csv` | Harmonised multi-cycle (2003–2018) analytic dataset with the primary outcome, survey weights, and candidate predictors. |
| `data/post2021/*_L__2021-2022.csv` | Converted 2021–2023 NHANES component files (e.g. `DEMO_L__2021-2022.csv`, `FNQ_L__2021-2022.csv`) used for the FNQ440 bridge analysis. |

### Configuring paths

All paths are resolved in [`src/config.py`](src/config.py) and can be overridden
with environment variables — **no source edits are required**:

```bash
export ARTHRITIS_DATA_DIR=/path/to/data
export ARTHRITIS_POST2021_DIR=/path/to/data/post2021
export ARTHRITIS_OUTPUT_DIR=/path/to/outputs
```

If unset, the defaults are `data/`, `data/post2021/`, and `outputs/` relative to
the repository root.

## How to run

Run the three steps in order from the `src/` directory:

```bash
cd src
python step1_model_development_validation.py
python step2_performance_fairness_interpretability.py
python step3_bridge_recalibration_artifacts.py
```

Step 1 writes intermediate predictions consumed by Steps 2 and 3, so the order
matters. All results are written under `outputs/`:

- `outputs/intermediate/` — temporal-validation predictions, metrics, calibration bins, decision-curve data
- `outputs/tables/` — manuscript tables and figure source data
- `outputs/supplementary_tables/` — supplementary tables, bootstrap CIs, variable dictionary, pipeline summary, logistic coefficients
- `outputs/model_artifacts/` — serialised `joblib` pipelines (main model and bridge ensemble)
- `outputs/model_reproducibility_manifest.json` — artifact manifest and random seed

## Model overview

- **Outcome:** severe physical functional limitation — much difficulty or
  inability in walking a quarter mile, climbing 10 steps, or
  stooping/crouching/kneeling.
- **Predictors:** routinely available, non-proximal demographic, socioeconomic,
  anthropometric, clinical, and laboratory variables plus derived ratios and
  interaction terms. Activity-difficulty items, special-equipment items,
  outcome derivatives, survey design variables, and identifiers are excluded.
- **Main model:** equal-weight soft-voting ensemble of L2-penalised logistic
  regression and a histogram gradient boosting classifier.
- **Validation:** five-fold cross-validation and temporal validation
  (train 2003–2014, validate 2015–2018), plus the FNQ440 bridge analysis.

## Reproducibility

A fixed random seed (`20260613`) is used throughout. Confidence intervals are
generated by participant-level percentile bootstrap. Because some metrics depend
on bootstrap resampling and the SHAP background sample, minor numerical
variation across machines is expected.

## License

Released under the MIT License — see [`LICENSE`](LICENSE).

## Citation

If you use this code, please cite the associated manuscript:

> Interpretable stratification of severe physical functional limitation in
> adults with arthritis using NHANES data: a cross-sectional
> prediction-modelling study. *Arthritis Research & Therapy* (under review).

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).
