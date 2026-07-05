#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2 - performance, fairness, interpretability, and sensitivity analyses.

Uses the final temporal-validation predictions and final selected model only.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from config import (
    INTERMEDIATE_DIR,
    OUTPUT_DIR,
    RANDOM_STATE,
    SUPP_TABLES_DIR,
    TABLES_DIR,
    ensure_output_dirs,
)
from model_utils import calibration_slope, clean_data, make_pipeline, weighted_brier
from step1_model_development_validation import feature_spec, prepare_main_dataset

warnings.filterwarnings("ignore", category=RuntimeWarning)

RNG = np.random.default_rng(RANDOM_STATE)


def weighted_metrics(y, p, w, threshold=0.30) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    total_w = np.sum(w)
    tp_w = np.sum(w * (pred == 1) * (y == 1))
    tn_w = np.sum(w * (pred == 0) * (y == 0))
    fp_w = np.sum(w * (pred == 1) * (y == 0))
    fn_w = np.sum(w * (pred == 0) * (y == 1))
    sens = tp_w / (tp_w + fn_w) if (tp_w + fn_w) else np.nan
    spec = tn_w / (tn_w + fp_w) if (tn_w + fp_w) else np.nan
    ppv = tp_w / (tp_w + fp_w) if (tp_w + fp_w) else np.nan
    npv = tn_w / (tn_w + fn_w) if (tn_w + fn_w) else np.nan
    acc = (tp_w + tn_w) / total_w
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else np.nan
    prevalence = np.sum(w * y) / total_w
    net_benefit = (tp_w / total_w) - (fp_w / total_w) * threshold / (1 - threshold)
    treat_all = prevalence - (1 - prevalence) * threshold / (1 - threshold)
    out = {
        "n": int(len(y)),
        "events": int(np.sum(y)),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p, sample_weight=w)) if len(np.unique(y)) == 2 else np.nan,
        "auprc": float(average_precision_score(y, p, sample_weight=w)) if len(np.unique(y)) == 2 else np.nan,
        "brier": float(np.average((y - p) ** 2, weights=w)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "accuracy": float(acc),
        "net_benefit": float(net_benefit),
        "net_benefit_treat_all": float(treat_all),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    try:
        intercept, slope = calibration_slope(pd.Series(y), p, pd.Series(w))
        out["calibration_intercept"] = intercept
        out["calibration_slope"] = slope
    except Exception:
        out["calibration_intercept"] = np.nan
        out["calibration_slope"] = np.nan
    return out


def bootstrap_ci(df: pd.DataFrame, y_col: str, p_col: str, w_col: str, threshold=0.30, n_boot=300) -> pd.DataFrame:
    rows = []
    n = len(df)
    for b in range(n_boot):
        idx = RNG.integers(0, n, n)
        g = df.iloc[idx]
        if g[y_col].nunique() < 2:
            continue
        m = weighted_metrics(g[y_col], g[p_col], g[w_col], threshold=threshold)
        m["bootstrap"] = b + 1
        rows.append(m)
    boot = pd.DataFrame(rows)
    point = weighted_metrics(df[y_col], df[p_col], df[w_col], threshold=threshold)
    out = []
    for metric, value in point.items():
        if metric in ["n", "events", "threshold", "tp", "fp", "tn", "fn"]:
            continue
        if metric not in boot:
            continue
        out.append(
            {
                "metric": metric,
                "point_estimate": value,
                "ci_lower": boot[metric].quantile(0.025),
                "ci_upper": boot[metric].quantile(0.975),
                "n_bootstrap_successful": boot[metric].notna().sum(),
                "ci_method": "participant-level percentile bootstrap; approximate",
            }
        )
    return pd.DataFrame(out)


def get_temporal_predictions_with_features() -> pd.DataFrame:
    sub, _, _ = prepare_main_dataset()
    pred = pd.read_csv(INTERMEDIATE_DIR / "main_model_temporal_predictions.csv")
    keep = [
        "SEQN", "RIAGENDR", "RIDAGEYR", "race_code", "DMDEDUC2", "INDFMPIR", "BMXBMI", "BMXWAIST",
        "MCQ190", "MCQ195", "MCQ160N", "gout", "cycle_order"
    ]
    merged = pred.merge(sub[[c for c in keep if c in sub.columns]], on="SEQN", how="left")
    merged["sex_group"] = merged["RIAGENDR"].astype(str).map({"1.0": "Male", "1": "Male", "2.0": "Female", "2": "Female"}).fillna("Unknown")
    merged["age_group"] = pd.cut(merged["RIDAGEYR"], bins=[39, 59, 69, 79, 200], labels=["40-59", "60-69", "70-79", "80+"])
    merged["bmi_group"] = pd.cut(merged["BMXBMI"], bins=[0, 25, 30, 35, 200], labels=["<25", "25-<30", "30-<35", ">=35"])
    race_map = {"1.0": "Mexican American", "2.0": "Other Hispanic", "3.0": "Non-Hispanic White", "4.0": "Non-Hispanic Black", "6.0": "Non-Hispanic Asian", "7.0": "Other/Multi"}
    merged["race_ethnicity_group"] = merged["race_code"].astype(str).map(race_map).fillna("Other/Unknown")
    merged["pir_group"] = pd.cut(merged["INDFMPIR"], bins=[-np.inf, 1.3, 3.5, np.inf], labels=["Low PIR", "Middle PIR", "High PIR"])
    merged["diabetes_group"] = merged["MCQ160N"].astype(str).map({"1.0": "Diabetes", "1": "Diabetes", "2.0": "No diabetes", "2": "No diabetes"}).fillna("Unknown")
    merged["gout_group"] = merged["gout"].astype(str).map({"1.0": "Gout", "1": "Gout", "2.0": "No gout", "2": "No gout"}).fillna("Unknown")
    return merged


def curves_and_thresholds(df: pd.DataFrame) -> None:
    y = df["primary_outcome"].to_numpy()
    p = df["predicted_probability"].to_numpy()
    w = df["wt_mec_16yr"].to_numpy()
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    prec, rec, _ = precision_recall_curve(y, p, sample_weight=w)
    auroc = roc_auc_score(y, p, sample_weight=w)
    auprc = average_precision_score(y, p, sample_weight=w)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(TABLES_DIR / "figure2a_roc_curve_data.csv", index=False)
    pd.DataFrame({"recall": rec, "precision": prec}).to_csv(TABLES_DIR / "figure2b_pr_curve_data.csv", index=False)

    rows = []
    for thr in [0.20, 0.30, 0.40, 0.50, 0.60]:
        rows.append(weighted_metrics(y, p, w, threshold=thr))
    thresholds = pd.DataFrame(rows)
    thresholds["clinical_scenario"] = [
        "high-sensitivity screening",
        "recommended triage threshold",
        "balanced triage",
        "higher-specificity prioritization",
        "resource-constrained high-risk review",
    ]
    thresholds.to_csv(TABLES_DIR / "table3_clinical_threshold_metrics.csv", index=False)

    ci = bootstrap_ci(df, "primary_outcome", "predicted_probability", "wt_mec_16yr", threshold=0.30, n_boot=500)
    ci.to_csv(TABLES_DIR / "table3_recommended_threshold_bootstrap_ci.csv", index=False)

    cm_rows = []
    for thr in [0.20, 0.30, 0.40, 0.50, 0.60]:
        m = weighted_metrics(y, p, w, threshold=thr)
        cm_rows.append({k: m[k] for k in ["threshold", "tp", "fp", "tn", "fn"]})
    pd.DataFrame(cm_rows).to_csv(SUPP_TABLES_DIR / "supp_table_threshold_confusion_matrices.csv", index=False)


def subgroup_performance(df: pd.DataFrame) -> None:
    groups = {
        "sex": "sex_group",
        "age": "age_group",
        "race_ethnicity": "race_ethnicity_group",
        "bmi": "bmi_group",
        "income": "pir_group",
        "diabetes": "diabetes_group",
        "gout": "gout_group",
    }
    rows = []
    ci_rows = []
    for domain, col in groups.items():
        for level, g in df.dropna(subset=[col]).groupby(col, observed=True):
            if len(g) < 80 or g["primary_outcome"].nunique() < 2:
                continue
            m = weighted_metrics(g["primary_outcome"], g["predicted_probability"], g["wt_mec_16yr"], threshold=0.30)
            m.update({"subgroup_domain": domain, "subgroup_level": str(level)})
            rows.append(m)
            ci = bootstrap_ci(g, "primary_outcome", "predicted_probability", "wt_mec_16yr", threshold=0.30, n_boot=250)
            for _, r in ci.iterrows():
                if r["metric"] in ["auroc", "auprc", "sensitivity", "specificity", "ppv", "npv", "calibration_slope"]:
                    ci_rows.append({"subgroup_domain": domain, "subgroup_level": str(level), **r.to_dict()})
    perf = pd.DataFrame(rows)
    perf.to_csv(TABLES_DIR / "table4_subgroup_fairness_performance.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(SUPP_TABLES_DIR / "supp_table_subgroup_bootstrap_ci.csv", index=False)


def train_component_models():
    sub, cont, cat = prepare_main_dataset()
    train_mask = sub["cycle_order"] <= 2014
    test_mask = sub["cycle_order"] >= 2015
    x = sub[cont + cat]
    y = sub["primary_outcome"].astype(int)
    w = sub["wt_mec_16yr"].astype(float)
    pipes = {}
    preds = {}
    for name in ["logistic_l2_c1", "hgb_balanced"]:
        pipe = make_pipeline(name, cont, cat)
        pipe.fit(x.loc[train_mask], y.loc[train_mask], model__sample_weight=w.loc[train_mask])
        pipes[name] = pipe
        preds[name] = pipe.predict_proba(x.loc[test_mask])[:, 1]
    return sub, cont, cat, train_mask, test_mask, pipes, preds


def interpretability() -> None:
    sub, cont, cat, train_mask, test_mask, pipes, preds = train_component_models()
    x_test = sub.loc[test_mask, cont + cat]
    y_test = sub.loc[test_mask, "primary_outcome"].astype(int)
    w_test = sub.loc[test_mask, "wt_mec_16yr"].astype(float)
    ensemble_pred = (preds["logistic_l2_c1"] + preds["hgb_balanced"]) / 2
    perm_est = pipes["hgb_balanced"]
    result = permutation_importance(
        perm_est,
        x_test,
        y_test,
        n_repeats=12,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        sample_weight=w_test,
        n_jobs=-1,
    )
    imp = pd.DataFrame({"feature": cont + cat, "importance_mean": result.importances_mean, "importance_sd": result.importances_std})
    imp = imp.sort_values("importance_mean", ascending=False)
    imp.to_csv(TABLES_DIR / "table5_global_permutation_importance.csv", index=False)

    try:
        import shap

        hgb = pipes["hgb_balanced"]
        pre = hgb.named_steps["preprocess"]
        model = hgb.named_steps["model"]
        x_train_t = pre.transform(sub.loc[train_mask, cont + cat])
        x_test_t = pre.transform(x_test)
        names = pre.get_feature_names_out()
        sample_idx = RNG.choice(np.arange(x_test_t.shape[0]), size=min(600, x_test_t.shape[0]), replace=False)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(x_test_t[sample_idx])
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_df = pd.DataFrame(shap_values, columns=names)
        val_df = pd.DataFrame(x_test_t[sample_idx], columns=names)
        shap_mean = shap_df.abs().mean().sort_values(ascending=False).reset_index()
        shap_mean.columns = ["transformed_feature", "mean_abs_shap"]
        shap_mean.to_csv(TABLES_DIR / "table6_shap_global_importance.csv", index=False)

        candidate = None
        for c in ["BMXBMI", "BMXWAIST", "RIDAGEYR", "INDFMPIR", "vitamin_d"]:
            if c in names:
                candidate = c
                break
        if candidate is None:
            candidate = shap_mean.iloc[0]["transformed_feature"]

        # Local explanation for the highest-risk validation participant.
        local_i = int(np.argmax(ensemble_pred))
        xt_local = pre.transform(x_test.iloc[[local_i]])
        sv_local = explainer.shap_values(xt_local)
        if isinstance(sv_local, list):
            sv_local = sv_local[-1]
        local = pd.DataFrame({"feature": names, "shap_value": sv_local[0], "feature_value": xt_local[0]})
        local["abs_shap"] = local["shap_value"].abs()
        local.sort_values("abs_shap", ascending=False).head(20).to_csv(SUPP_TABLES_DIR / "supp_table_local_shap_example.csv", index=False)
    except Exception as exc:
        (OUTPUT_DIR / "shap_status.txt").write_text(f"SHAP generation failed; permutation importance completed. Reason: {exc}\n", encoding="utf-8")


def sensitivity_analyses(df: pd.DataFrame) -> None:
    rows = []
    y = df["primary_outcome"]
    p = df["predicted_probability"]
    w = df["wt_mec_16yr"]
    rows.append({"analysis": "main_temporal_weighted", **weighted_metrics(y, p, w, threshold=0.30)})
    rows.append({"analysis": "main_temporal_unweighted", **weighted_metrics(y, p, np.ones(len(df)), threshold=0.30)})
    if "BMXBMI" in df:
        g = df[(df["BMXBMI"] >= 15) & (df["BMXBMI"] <= 60)].copy()
        rows.append({"analysis": "exclude_extreme_bmi_15_60", **weighted_metrics(g["primary_outcome"], g["predicted_probability"], g["wt_mec_16yr"], threshold=0.30)})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "table6_sensitivity_analyses.csv", index=False)


def main() -> None:
    ensure_output_dirs()
    df = get_temporal_predictions_with_features()
    df.to_csv(SUPP_TABLES_DIR / "supp_table_temporal_validation_predictions_with_subgroups.csv", index=False)
    curves_and_thresholds(df)
    subgroup_performance(df)
    interpretability()
    sensitivity_analyses(df)
    print(f"Step 2 outputs written to {OUTPUT_DIR}")
    for p in sorted(OUTPUT_DIR.rglob("*")):
        if p.is_file():
            print(p.relative_to(OUTPUT_DIR))


if __name__ == "__main__":
    main()
