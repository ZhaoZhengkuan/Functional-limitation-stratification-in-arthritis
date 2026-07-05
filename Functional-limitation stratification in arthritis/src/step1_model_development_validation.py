#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1 - model development and temporal validation.

Fits the final selected non-proximal soft-voting model, evaluates it in the
temporal-validation set, and exports prediction, calibration, and
decision-curve source data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import INTERMEDIATE_DIR, RANDOM_STATE, ensure_output_dirs
from model_utils import calibration_slope, clean_data, make_pipeline, weighted_brier

warnings.filterwarnings("ignore", category=RuntimeWarning)


def feature_spec() -> tuple[list[str], list[str]]:
    base_cont = ["RIDAGEYR", "INDFMPIR", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST"]
    lab_cont = [
        "vitamin_d",
        "hdl",
        "LBXSCR",
        "LBXSUA",
        "LBXGH",
        "LBXWBCSI",
        "LBXLYPCT",
        "LBXNEPCT",
        "LBXPLTSI",
        "LBXTC",
    ]
    derived_cont = [
        "waist_height_ratio",
        "waist_bmi_ratio",
        "weight_height_ratio",
        "urate_creatinine_ratio",
        "nlr_proxy",
        "tc_hdl_ratio",
        "age_sq",
        "bmi_sq",
        "waist_sq",
        "age_bmi_interaction",
        "age_waist_interaction",
        "female_waist_interaction",
        "female_bmi_interaction",
    ] + [
        f"log_{c}"
        for c in [
            "LBXSCR",
            "LBXSUA",
            "LBXGH",
            "LBXWBCSI",
            "LBXPLTSI",
            "LBXTC",
            "hdl",
            "vitamin_d",
            "LBXLYPCT",
            "LBXNEPCT",
        ]
    ]
    cat_common = [
        "RIAGENDR",
        "race_code",
        "DMDEDUC2",
        "arthritis_type",
        "MCQ190",
        "MCQ195",
        "MCQ160N",
        "gout",
    ]
    return base_cont + lab_cont + derived_cont, cat_common


def prepare_main_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    df = clean_data()
    cont, cat = feature_spec()
    cols = ["SEQN", "primary_outcome", "wt_mec_16yr", "cycle_order", "cycle"] + cont + cat
    sub = df[[c for c in cols if c in df.columns]].copy()
    sub = sub.dropna(subset=["primary_outcome", "wt_mec_16yr"])
    present_cont = [c for c in cont if c in sub.columns]
    present_cat = [c for c in cat if c in sub.columns]
    for c in present_cat:
        sub[c] = sub[c].astype(object).where(sub[c].notna(), "Missing")
    return sub, present_cont, present_cat


def predict_main_model() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    sub, cont, cat = prepare_main_dataset()
    x = sub[cont + cat]
    y = sub["primary_outcome"].astype(int)
    w = sub["wt_mec_16yr"].astype(float)
    members = ["logistic_l2_c1", "hgb_balanced"]
    full_info = {"full_n": int(len(sub)), "full_events": int(y.sum())}

    train_mask = sub["cycle_order"] <= 2014
    test_mask = sub["cycle_order"] >= 2015
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise RuntimeError("Temporal validation split is unavailable in the analytic dataset.")

    print(f"Training temporal-validation main model: train={int(train_mask.sum())}, validation={int(test_mask.sum())}", flush=True)
    member_preds: dict[str, np.ndarray] = {}
    metric_rows = []
    for model_name in members:
        print(f"  fitting {model_name}", flush=True)
        pipe = make_pipeline(model_name, cont, cat)
        pipe.fit(x.loc[train_mask], y.loc[train_mask], model__sample_weight=w.loc[train_mask])
        pred = pipe.predict_proba(x.loc[test_mask])[:, 1]
        member_preds[model_name] = pred
        metric_rows.append(
            {
                "model": model_name,
                "validation": "temporal_validation",
                "fold": "train_2003_2014_validate_2015_2018",
                "n_train": int(train_mask.sum()),
                "n_validation": int(test_mask.sum()),
                "events_validation": int(y.loc[test_mask].sum()),
                "weighted_auc": float(roc_auc_score(y.loc[test_mask], pred, sample_weight=w.loc[test_mask])),
                "weighted_brier": weighted_brier(y.loc[test_mask], pred, w.loc[test_mask]),
            }
        )

    ensemble_pred = np.mean(np.vstack([member_preds[m] for m in members]), axis=0)
    y_test = y.loc[test_mask]
    w_test = w.loc[test_mask]
    intercept, slope = calibration_slope(y_test, ensemble_pred, w_test)
    metric_rows.append(
        {
            "model": "soft_voting_nonproximal",
            "validation": "temporal_validation",
            "fold": "train_2003_2014_validate_2015_2018",
            "n_train": int(train_mask.sum()),
            "n_validation": int(test_mask.sum()),
            "events_validation": int(y_test.sum()),
            "weighted_auc": float(roc_auc_score(y_test, ensemble_pred, sample_weight=w_test)),
            "weighted_brier": weighted_brier(y_test, ensemble_pred, w_test),
            "calibration_intercept": intercept,
            "calibration_slope": slope,
        }
    )

    test_sub = sub.loc[test_mask].copy()
    pred_df = pd.DataFrame(
        {
            "SEQN": test_sub["SEQN"].values if "SEQN" in test_sub.columns else np.arange(len(test_sub)),
            "primary_outcome": y_test.values,
            "wt_mec_16yr": w_test.values,
            "cycle": test_sub["cycle"].values if "cycle" in test_sub.columns else "",
            "cycle_order": test_sub["cycle_order"].values,
            "predicted_probability": ensemble_pred,
            "pred_logistic_l2_c1": member_preds["logistic_l2_c1"],
            "pred_hgb_balanced": member_preds["hgb_balanced"],
        }
    )
    pred_df.to_csv(INTERMEDIATE_DIR / "main_model_temporal_predictions.csv", index=False)
    fold_df = pd.DataFrame(metric_rows)
    fold_df.to_csv(INTERMEDIATE_DIR / "main_model_prediction_metrics.csv", index=False)
    return pred_df, fold_df, full_info


def weighted_calibration_bins(pred_df: pd.DataFrame, n_bins: int = 10) -> pd.DataFrame:
    df = pred_df.copy().sort_values("predicted_probability")
    df["bin"] = pd.qcut(df["predicted_probability"].rank(method="first"), q=n_bins, labels=False)
    rows = []
    for b, g in df.groupby("bin", observed=True):
        w = g["wt_mec_16yr"].astype(float)
        rows.append(
            {
                "bin": int(b) + 1,
                "n": int(len(g)),
                "events": int(g["primary_outcome"].sum()),
                "mean_predicted": float(np.average(g["predicted_probability"], weights=w)),
                "observed_risk": float(np.average(g["primary_outcome"], weights=w)),
            }
        )
    cal = pd.DataFrame(rows)
    cal.to_csv(INTERMEDIATE_DIR / "main_model_calibration_bins.csv", index=False)
    return cal


def decision_curve(pred_df: pd.DataFrame) -> pd.DataFrame:
    y = pred_df["primary_outcome"].to_numpy(dtype=float)
    p = pred_df["predicted_probability"].to_numpy(dtype=float)
    w = pred_df["wt_mec_16yr"].to_numpy(dtype=float)
    total_w = np.sum(w)
    prevalence = np.sum(w * y) / total_w
    rows = []
    for threshold in np.arange(0.05, 0.61, 0.01):
        positive = p >= threshold
        tp = np.sum(w * positive * y) / total_w
        fp = np.sum(w * positive * (1 - y)) / total_w
        net_benefit_model = tp - fp * threshold / (1 - threshold)
        net_benefit_all = prevalence - (1 - prevalence) * threshold / (1 - threshold)
        rows.append(
            {
                "threshold": float(threshold),
                "model": float(net_benefit_model),
                "treat_all": float(net_benefit_all),
                "treat_none": 0.0,
            }
        )
    dca = pd.DataFrame(rows)
    dca.to_csv(INTERMEDIATE_DIR / "decision_curve_data.csv", index=False)
    return dca


def main() -> None:
    ensure_output_dirs()
    pred_df, fold_df, full_info = predict_main_model()
    cal = weighted_calibration_bins(pred_df)
    dca = decision_curve(pred_df)
    inventory = pd.DataFrame([
        {"output": "main_model_temporal_predictions.csv", "role": "temporal validation predictions"},
        {"output": "main_model_prediction_metrics.csv", "role": "final model temporal metrics"},
        {"output": "main_model_calibration_bins.csv", "role": "final model calibration source data"},
        {"output": "decision_curve_data.csv", "role": "decision-curve source data"},
    ])
    inventory.to_csv(INTERMEDIATE_DIR / "step1_output_inventory.csv", index=False)
    print(f"Step 1 outputs written to {INTERMEDIATE_DIR}")


if __name__ == "__main__":
    main()
