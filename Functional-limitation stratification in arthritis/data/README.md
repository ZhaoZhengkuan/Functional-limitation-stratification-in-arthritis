# Data directory

This repository does **not** distribute raw or harmonised NHANES data. Place the
prepared input files here before running the pipeline.

## Required files

- `main_preliminary_analytic_dataset.csv`
  Harmonised multi-cycle (2003–2018) analytic dataset containing the primary
  outcome (`primary_outcome`), survey weights (`wt_mec_16yr`), the cycle label
  (`cycle`), and the candidate predictor columns referenced in
  `src/model_utils.py` and `src/step1_model_development_validation.py`.

- `post2021/` (subdirectory)
  Converted 2021–2023 NHANES component CSV files used for the FNQ440 bridge
  analysis, named `<COMPONENT>_L__2021-2022.csv`, for example:
  `DEMO_L__2021-2022.csv`, `MCQ_L__2021-2022.csv`, `BMX_L__2021-2022.csv`,
  `FNQ_L__2021-2022.csv`, and the relevant laboratory components.

## Source

NHANES data are publicly available from the U.S. National Center for Health
Statistics: https://wwwn.cdc.gov/nchs/nhanes/

## Path configuration

The location of this directory can be overridden with the `ARTHRITIS_DATA_DIR`
and `ARTHRITIS_POST2021_DIR` environment variables (see `src/config.py`).
