#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 3 - updated-cycle bridge, recalibration, and model-artifact analyses.

Implements the final bridge analysis and final reproducibility outputs used in
the manuscript.
"""

from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import (
    ARTIFACTS_DIR,
    OUTPUT_DIR,
    POST2021_DIR,
    RANDOM_STATE,
    SUPP_TABLES_DIR,
    TABLES_DIR,
    ensure_output_dirs,
)
from model_utils import calibration_slope, clean_data, make_pipeline
from step1_model_development_validation import feature_spec, prepare_main_dataset
from step2_performance_fairness_interpretability import bootstrap_ci, weighted_metrics

warnings.filterwarnings("ignore", category=RuntimeWarning)

RNG = np.random.default_rng(RANDOM_STATE)


def weighted_quantile(values, weights, quantiles):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights)
    values, weights = values[mask], weights[mask]
    sorter = np.argsort(values)
    values, weights = values[sorter], weights[sorter]
    cdf = np.cumsum(weights) / np.sum(weights)
    return np.interp(quantiles, cdf, values)


def calibration_table(df, y_col, p_col, w_col, n_bins=10, label="model"):
    d = df[[y_col, p_col, w_col]].copy()
    d = d.dropna()
    y = d[y_col].astype(int).to_numpy()
    p = d[p_col].astype(float).to_numpy()
    w = d[w_col].astype(float).to_numpy()
    cuts = weighted_quantile(p, w, np.linspace(0, 1, n_bins + 1))
    cuts[0] = -np.inf
    cuts[-1] = np.inf
    internal = np.unique(cuts[1:-1])
    d["calibration_bin"] = np.digitize(p, internal, right=True) + 1
    rows = []
    for i, (_, g) in enumerate(d.groupby("calibration_bin", sort=True), 1):
        yy = g[y_col].astype(float).to_numpy()
        pp = g[p_col].astype(float).to_numpy()
        ww = g[w_col].astype(float).to_numpy()
        obs = np.average(yy, weights=ww)
        pred = np.average(pp, weights=ww)
        rows.append(
            {
                "model": label,
                "bin": i,
                "n_unweighted": int(len(g)),
                "events_unweighted": int(yy.sum()),
                "weighted_n_relative": float(ww.sum()),
                "mean_predicted_risk": float(pred),
                "observed_risk": float(obs),
                "calibration_error": float(obs - pred),
                "observed_to_expected_ratio": float(obs / pred) if pred > 0 else np.nan,
                "predicted_min": float(np.min(pp)),
                "predicted_max": float(np.max(pp)),
            }
        )
    return pd.DataFrame(rows)


def add_calibration_bootstrap_ci(table_df, pred_df, y_col, p_col, w_col, n_boot=300):
    rows = []
    bin_ranges = table_df[["bin", "predicted_min", "predicted_max"]].copy()
    for b in range(n_boot):
        idx = RNG.integers(0, len(pred_df), len(pred_df))
        g = pred_df.iloc[idx]
        p = g[p_col].astype(float)
        yy = g[y_col].astype(float)
        ww = g[w_col].astype(float)
        for _, br in bin_ranges.iterrows():
            mask = (p >= br["predicted_min"]) & (p <= br["predicted_max"])
            if not mask.any():
                continue
            rows.append(
                {
                    "bin": int(br["bin"]),
                    "bootstrap": b + 1,
                    "observed_risk": float(np.average(yy[mask], weights=ww[mask])),
                }
            )
    if not rows:
        table_df["observed_risk_ci_lower"] = np.nan
        table_df["observed_risk_ci_upper"] = np.nan
        return table_df
    boot = pd.DataFrame(rows)
    cis = (
        boot.groupby("bin")["observed_risk"]
        .quantile([0.025, 0.975])
        .unstack()
        .rename(columns={0.025: "observed_risk_ci_lower", 0.975: "observed_risk_ci_upper"})
        .reset_index()
    )
    return table_df.merge(cis, on="bin", how="left")


def cross_fitted_logistic_recalibration(y, p, w, n_splits=5):
    y = pd.Series(y).astype(int).reset_index(drop=True)
    p = pd.Series(p).astype(float).reset_index(drop=True)
    w = pd.Series(w).astype(float).reset_index(drop=True)
    eps = 1e-6
    lp = np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1 - eps)).to_numpy().reshape(-1, 1)
    out = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for tr, te in skf.split(lp, y):
        cal = LogisticRegression(max_iter=3000)
        cal.fit(lp[tr], y.iloc[tr], sample_weight=w.iloc[tr])
        out[te] = cal.predict_proba(lp[te])[:, 1]
    return out


def main_calibration_details():
    df = pd.read_csv(SUPP_TABLES_DIR / "supp_table_temporal_validation_predictions_with_subgroups.csv")
    tab = calibration_table(df, "primary_outcome", "predicted_probability", "wt_mec_16yr", label="main_temporal_validation")
    tab = add_calibration_bootstrap_ci(tab, df, "primary_outcome", "predicted_probability", "wt_mec_16yr", n_boot=300)
    tab.to_csv(TABLES_DIR / "table8_main_calibration_deciles.csv", index=False)


def add_derivations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in [
        "RIDAGEYR", "INDFMPIR", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "vitamin_d", "hdl",
        "LBXSCR", "LBXSUA", "LBXGH", "LBXWBCSI", "LBXLYPCT", "LBXNEPCT", "LBXPLTSI", "LBXTC",
        "primary_outcome", "wt_mec_16yr"
    ]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if {"BMXWAIST", "BMXHT"}.issubset(df):
        df["waist_height_ratio"] = df["BMXWAIST"] / df["BMXHT"].replace(0, np.nan)
    if {"BMXWAIST", "BMXBMI"}.issubset(df):
        df["waist_bmi_ratio"] = df["BMXWAIST"] / df["BMXBMI"].replace(0, np.nan)
    if {"BMXWT", "BMXHT"}.issubset(df):
        df["weight_height_ratio"] = df["BMXWT"] / df["BMXHT"].replace(0, np.nan)
    if {"LBXSUA", "LBXSCR"}.issubset(df):
        df["urate_creatinine_ratio"] = df["LBXSUA"] / df["LBXSCR"].replace(0, np.nan)
    if {"LBXNEPCT", "LBXLYPCT"}.issubset(df):
        df["nlr_proxy"] = df["LBXNEPCT"] / df["LBXLYPCT"].replace(0, np.nan)
    if {"LBXTC", "hdl"}.issubset(df):
        df["tc_hdl_ratio"] = df["LBXTC"] / df["hdl"].replace(0, np.nan)
    if {"RIDAGEYR", "BMXBMI"}.issubset(df):
        df["age_sq"] = df["RIDAGEYR"] ** 2
        df["bmi_sq"] = df["BMXBMI"] ** 2
        df["age_bmi_interaction"] = df["RIDAGEYR"] * df["BMXBMI"]
    if {"RIDAGEYR", "BMXWAIST"}.issubset(df):
        df["waist_sq"] = df["BMXWAIST"] ** 2
        df["age_waist_interaction"] = df["RIDAGEYR"] * df["BMXWAIST"]
    if {"RIAGENDR", "BMXWAIST"}.issubset(df):
        sex_num = pd.to_numeric(df["RIAGENDR"], errors="coerce")
        df["female_waist_interaction"] = (sex_num == 2).astype(float) * df["BMXWAIST"]
    if {"RIAGENDR", "BMXBMI"}.issubset(df):
        sex_num = pd.to_numeric(df["RIAGENDR"], errors="coerce")
        df["female_bmi_interaction"] = (sex_num == 2).astype(float) * df["BMXBMI"]
    for col in ["LBXSCR", "LBXSUA", "LBXGH", "LBXWBCSI", "LBXPLTSI", "LBXTC", "hdl", "vitamin_d", "LBXLYPCT", "LBXNEPCT"]:
        if col in df:
            x = pd.to_numeric(df[col], errors="coerce")
            min_x = np.nanmin(x)
            shift = 1 - min_x if np.isfinite(min_x) and min_x <= 0 else 0
            df[f"log_{col}"] = np.log(x + shift)
    return df


def read_post2021_dataset() -> pd.DataFrame:
    def read(name):
        path = POST2021_DIR / f"{name}_L__2021-2022.csv"
        if path.exists():
            return pd.read_csv(path, low_memory=False)
        return pd.DataFrame(columns=["SEQN"])
    demo = read("DEMO")
    df = demo.copy()
    for name in ["MCQ", "BMX", "CBC", "GHB", "VID", "TCHOL", "HDL", "BIOPRO", "FNQ"]:
        comp = read(name)
        cols = [c for c in comp.columns if c not in ["cycle", "component", "source_file"]]
        comp = comp[cols]
        duplicate_cols = [c for c in comp.columns if c != "SEQN" and c in df.columns]
        comp = comp.drop(columns=duplicate_cols)
        df = df.merge(comp, on="SEQN", how="left")
    df["arthritis"] = pd.to_numeric(df.get("MCQ160A"), errors="coerce").eq(1)
    df["age40"] = pd.to_numeric(df.get("RIDAGEYR"), errors="coerce").ge(40)
    df["fnq440_severe"] = pd.to_numeric(df.get("FNQ440"), errors="coerce").isin([3, 4]).astype(float)
    df.loc[~pd.to_numeric(df.get("FNQ440"), errors="coerce").isin([1, 2, 3, 4]), "fnq440_severe"] = np.nan
    df["race_code"] = df.get("RIDRETH3", df.get("RIDRETH1"))
    df["arthritis_type"] = df.get("MCQ195")
    df["vitamin_d"] = df.get("LBXVIDMS", df.get("LBDVIDMS"))
    df["hdl"] = df.get("LBDHDD", df.get("LBDHDDSI"))
    df["wt_mec_16yr"] = pd.to_numeric(df.get("WTMEC2YR"), errors="coerce")
    df["wt_int_16yr"] = pd.to_numeric(df.get("WTINT2YR"), errors="coerce")
    df["cycle"] = "2021-2023"
    df["cycle_order"] = 2021
    df["gout"] = np.nan
    df["MCQ190"] = np.nan
    df["MCQ160N"] = np.nan
    df = add_derivations(df)
    for c in ["RIAGENDR", "race_code", "DMDEDUC2", "arthritis_type", "MCQ190", "MCQ195", "MCQ160N", "gout"]:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[df[c].isin([7, 9, 77, 99]), c] = np.nan
        df[c] = df[c].astype("string")
    return df


def corrected_bridge_training_data():
    main = clean_data()
    b = pd.to_numeric(main.get("PFQ061B_severe"), errors="coerce")
    c = pd.to_numeric(main.get("PFQ061C_severe"), errors="coerce")
    main["mobility_bridge_outcome_corrected"] = np.where(
        b.isna() & c.isna(),
        np.nan,
        ((b == 1) | (c == 1)).astype(float),
    )
    return main


def bridge_datasets():
    cont, cat = feature_spec()
    train = corrected_bridge_training_data().dropna(subset=["mobility_bridge_outcome_corrected", "wt_mec_16yr"]).copy()
    post = read_post2021_dataset()
    valid = post[post["age40"] & post["arthritis"]].dropna(subset=["fnq440_severe", "wt_mec_16yr"]).copy()
    for c in cont + cat:
        if c not in valid.columns:
            valid[c] = np.nan
    for c in cat:
        if c in train:
            train[c] = train[c].astype(object).where(train[c].notna(), "Missing")
        if c in valid:
            valid[c] = valid[c].astype(object).where(valid[c].notna(), "Missing")
    common_cont = [c for c in cont if c in train.columns and c in valid.columns]
    common_cat = [c for c in cat if c in train.columns and c in valid.columns]
    core_cont = [
        c
        for c in common_cont
        if c
        in [
            "RIDAGEYR",
            "INDFMPIR",
            "BMXWT",
            "BMXHT",
            "BMXBMI",
            "BMXWAIST",
            "waist_height_ratio",
            "waist_bmi_ratio",
            "weight_height_ratio",
            "age_sq",
            "bmi_sq",
            "waist_sq",
            "age_bmi_interaction",
            "age_waist_interaction",
            "female_waist_interaction",
            "female_bmi_interaction",
            "vitamin_d",
            "hdl",
            "LBXSCR",
            "LBXGH",
            "LBXWBCSI",
            "LBXLYPCT",
            "LBXNEPCT",
            "LBXPLTSI",
            "LBXTC",
            "tc_hdl_ratio",
            "nlr_proxy",
            "log_LBXSCR",
            "log_LBXGH",
            "log_LBXWBCSI",
            "log_LBXPLTSI",
            "log_LBXTC",
            "log_hdl",
            "log_vitamin_d",
            "log_LBXLYPCT",
            "log_LBXNEPCT",
        ]
    ]
    core_cat = [c for c in common_cat if c in ["RIAGENDR", "race_code", "DMDEDUC2", "arthritis_type"]]
    return train, valid, core_cont, core_cat


def bridge_recalibration_analysis():
    train, valid, cont, cat = bridge_datasets()
    x_train = train[cont + cat]
    y_train = train["mobility_bridge_outcome_corrected"].astype(int)
    w_train = train["wt_mec_16yr"].astype(float)
    x_valid = valid[cont + cat]
    y = valid["fnq440_severe"].astype(int).reset_index(drop=True)
    w = valid["wt_mec_16yr"].astype(float).reset_index(drop=True)
    models = ["logistic_l2_c1", "hgb_balanced", "gb_shallow", "extra_trees_conservative"]
    preds = {}
    members = {}
    rows = []
    for name in models:
        pipe = make_pipeline(name, cont, cat)
        pipe.fit(x_train, y_train, model__sample_weight=w_train)
        p = pipe.predict_proba(x_valid)[:, 1]
        preds[name] = p
        members[name] = pipe
        inter, slope = calibration_slope(y, p, w)
        rows.append(
            {
                "scenario": "PFQ-era corrected mobility model applied to updated-cycle FNQ440",
                "feature_set": "core_common_nonproximal",
                "model": name,
                "auroc": roc_auc_score(y, p, sample_weight=w),
                "auprc": average_precision_score(y, p, sample_weight=w),
                "brier": np.average((y - p) ** 2, weights=w),
                "calibration_intercept": inter,
                "calibration_slope": slope,
            }
        )
    p_ens = np.mean([preds[m] for m in models], axis=0)
    p_recal = cross_fitted_logistic_recalibration(y, p_ens, w, n_splits=5)
    bridge = pd.DataFrame(
        {
            "SEQN": valid["SEQN"].to_numpy(),
            "fnq440_severe": y,
            "wt_mec_16yr": w,
            "predicted_probability_optimized": p_ens,
            "predicted_probability_recalibrated": p_recal,
        }
    )
    bridge.to_csv(SUPP_TABLES_DIR / "supp_table_post2021_bridge_predictions_optimized.csv", index=False)
    for label, col in [
        ("optimized_external_bridge", "predicted_probability_optimized"),
        ("cross_fitted_recalibrated_bridge", "predicted_probability_recalibrated"),
    ]:
        m = weighted_metrics(bridge["fnq440_severe"], bridge[col], bridge["wt_mec_16yr"], threshold=0.30)
        m.update({"scenario": label, "feature_set": "core_common_nonproximal", "model": "equal_weight_4_model_ensemble"})
        rows.append(m)
    pd.DataFrame(rows).to_csv(TABLES_DIR / "table7_bridge_model_optimization.csv", index=False)
    bootstrap_ci(
        bridge.rename(columns={"predicted_probability_optimized": "p"}),
        "fnq440_severe",
        "p",
        "wt_mec_16yr",
        threshold=0.30,
        n_boot=500,
    ).to_csv(SUPP_TABLES_DIR / "supp_table_post2021_bridge_optimized_bootstrap_ci.csv", index=False)
    # Replace the earlier bridge summary with the corrected optimised bridge as the manuscript table.
    m = weighted_metrics(bridge["fnq440_severe"], bridge["predicted_probability_optimized"], bridge["wt_mec_16yr"], threshold=0.30)
    pd.DataFrame([m]).to_csv(TABLES_DIR / "table5_post2021_bridge_validation.csv", index=False)
    tab_raw = calibration_table(bridge, "fnq440_severe", "predicted_probability_optimized", "wt_mec_16yr", label="optimized_external_bridge")
    tab_raw = add_calibration_bootstrap_ci(tab_raw, bridge.rename(columns={"predicted_probability_optimized": "p"}), "fnq440_severe", "p", "wt_mec_16yr", n_boot=300)
    tab_rec = calibration_table(bridge, "fnq440_severe", "predicted_probability_recalibrated", "wt_mec_16yr", label="cross_fitted_recalibrated_bridge")
    tab_rec = add_calibration_bootstrap_ci(tab_rec, bridge.rename(columns={"predicted_probability_recalibrated": "p"}), "fnq440_severe", "p", "wt_mec_16yr", n_boot=300)
    pd.concat([tab_raw, tab_rec], ignore_index=True).to_csv(TABLES_DIR / "table9_post2021_bridge_calibration_deciles.csv", index=False)
    joblib.dump({"members": members, "ensemble_weights": {m: 0.25 for m in models}, "continuous_features": cont, "categorical_features": cat}, ARTIFACTS_DIR / "post2021_bridge_core_common_4model_ensemble.joblib")


def variable_dictionary_and_artifacts():
    sub, cont, cat = prepare_main_dataset()
    x = sub[cont + cat]
    y = sub["primary_outcome"].astype(int)
    w = sub["wt_mec_16yr"].astype(float)
    members = {}
    for name in ["logistic_l2_c1", "hgb_balanced"]:
        pipe = make_pipeline(name, cont, cat)
        pipe.fit(x, y, model__sample_weight=w)
        members[name] = pipe
    joblib.dump(
        {"members": members, "ensemble_weights": {"logistic_l2_c1": 0.5, "hgb_balanced": 0.5}, "continuous_features": cont, "categorical_features": cat},
        ARTIFACTS_DIR / "main_nonproximal_soft_voting_pipeline.joblib",
    )
    rows = []
    labels = {
        "RIDAGEYR": "Age at screening",
        "RIAGENDR": "Sex",
        "race_code": "Race/ethnicity",
        "DMDEDUC2": "Education",
        "INDFMPIR": "Income-to-poverty ratio",
        "BMXBMI": "Body mass index",
        "BMXWAIST": "Waist circumference",
        "vitamin_d": "25-hydroxyvitamin D",
        "hdl": "HDL cholesterol",
        "LBXSCR": "Serum creatinine",
        "LBXSUA": "Serum uric acid",
        "LBXGH": "Haemoglobin A1c",
        "LBXWBCSI": "White blood cell count",
        "LBXLYPCT": "Lymphocyte percentage",
        "LBXNEPCT": "Neutrophil percentage",
        "LBXPLTSI": "Platelet count",
        "LBXTC": "Total cholesterol",
    }
    for f in cont + cat:
        rows.append(
            {
                "variable": f,
                "label_or_derivation": labels.get(f, "Derived predictor or harmonised questionnaire variable"),
                "type": "continuous" if f in cont else "categorical",
                "domain": (
                    "demographic"
                    if f in ["RIDAGEYR", "RIAGENDR", "race_code"]
                    else "socioeconomic"
                    if f in ["DMDEDUC2", "INDFMPIR"]
                    else "anthropometry"
                    if "BMX" in f or "waist" in f or "bmi" in f or "weight" in f
                    else "laboratory/metabolic"
                    if f.startswith("LB") or f in ["vitamin_d", "hdl", "tc_hdl_ratio", "urate_creatinine_ratio", "nlr_proxy"]
                    else "clinical"
                ),
                "main_model_use": "included",
                "preprocessing": "median imputation plus missingness indicator and standardisation" if f in cont else "missing category plus one-hot encoding",
                "leakage_screen": "not a PFQ activity, equipment item, outcome derivative, survey design variable, or participant identifier",
            }
        )
    pd.DataFrame(rows).to_csv(SUPP_TABLES_DIR / "supp_table_final_variable_dictionary.csv", index=False)
    steps = pd.DataFrame(
        [
            {"step": 1, "component": "continuous preprocessing", "implementation": "SimpleImputer(strategy='median', add_indicator=True)"},
            {"step": 2, "component": "continuous scaling", "implementation": "StandardScaler"},
            {"step": 3, "component": "categorical preprocessing", "implementation": "SimpleImputer(strategy='constant', fill_value='Missing')"},
            {"step": 4, "component": "categorical encoding", "implementation": "OneHotEncoder(handle_unknown='ignore')"},
            {"step": 5, "component": "main logistic member", "implementation": "LogisticRegression(max_iter=5000, C=1.0, L2 penalty)"},
            {"step": 6, "component": "main tree member", "implementation": "HistGradientBoostingClassifier(max_iter=260, learning_rate=0.025, max_leaf_nodes=15, l2_regularization=0.10)"},
            {"step": 7, "component": "main ensemble", "implementation": "equal-weight average of logistic and gradient-boosting predicted probabilities"},
            {"step": 8, "component": "bridge ensemble", "implementation": "equal-weight average of logistic, histogram gradient boosting, shallow gradient boosting, and conservative extra trees"},
        ]
    )
    steps.to_csv(SUPP_TABLES_DIR / "supp_table_preprocessing_and_model_pipeline.csv", index=False)
    # Export transformed logistic coefficients for interpretability and reproducibility.
    log_pipe = members["logistic_l2_c1"]
    names = log_pipe.named_steps["preprocess"].get_feature_names_out()
    coef = log_pipe.named_steps["model"].coef_[0]
    pd.DataFrame({"transformed_feature": names, "coefficient": coef, "abs_coefficient": np.abs(coef)}).sort_values("abs_coefficient", ascending=False).to_csv(SUPP_TABLES_DIR / "supp_table_logistic_component_coefficients.csv", index=False)
    meta = {
        "main_pipeline_artifact": str(ARTIFACTS_DIR / "main_nonproximal_soft_voting_pipeline.joblib"),
        "bridge_pipeline_artifact": str(ARTIFACTS_DIR / "post2021_bridge_core_common_4model_ensemble.joblib"),
        "python_script": "step3_bridge_recalibration_artifacts.py",
        "random_seed": RANDOM_STATE,
    }
    (OUTPUT_DIR / "model_reproducibility_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    ensure_output_dirs()
    main_calibration_details()
    bridge_recalibration_analysis()
    variable_dictionary_and_artifacts()
    print("Step 3 outputs written.")


if __name__ == "__main__":
    main()
