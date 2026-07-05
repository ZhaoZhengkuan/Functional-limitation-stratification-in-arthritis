#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model utilities for the manuscript analysis.

Contains only data cleaning, feature engineering, preprocessing pipelines,
final selected model classes, and calibration helpers used by the final
manuscript analyses.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from config import ANALYTIC_INPUT, RANDOM_STATE

warnings.filterwarnings("ignore", category=RuntimeWarning)


def clean_data() -> pd.DataFrame:
    df = pd.read_csv(ANALYTIC_INPUT, low_memory=False)

    numeric_cols = [
        "RIDAGEYR",
        "INDFMPIR",
        "BMXWT",
        "BMXHT",
        "BMXBMI",
        "BMXWAIST",
        "vitamin_d",
        "LBDVIDMS",
        "LBXVIDMS",
        "hdl",
        "LBDHDD",
        "LBDHDDSI",
        "LBXSCR",
        "LBDSCRSI",
        "LBXSUA",
        "LBDSUASI",
        "LBXGH",
        "LBXWBCSI",
        "LBXLYPCT",
        "LBXNEPCT",
        "LBXPLTSI",
        "LBXTC",
        "primary_outcome",
        "wt_mec_16yr",
    ]
    for col in numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Match the primary manuscript cohort definition.
    if "RIDAGEYR" in df:
        df = df.loc[df["RIDAGEYR"] >= 40].copy()

    categorical_cols = ["RIAGENDR", "RIDRETH1", "RIDRETH3", "race_code", "DMDEDUC2", "arthritis_type", "MCQ190", "MCQ195", "MCQ160N", "gout", "cycle"]
    for col in categorical_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce") if col != "cycle" else df[col]
            if col != "cycle":
                df.loc[df[col].isin([7, 9, 77, 99]), col] = np.nan
            df[col] = df[col].astype("string")

    # Anthropometric and laboratory transformations. These are non-proximal
    # risk markers rather than direct functional-status items.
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
            x = df[col]
            min_x = np.nanmin(x)
            shift = 1 - min_x if np.isfinite(min_x) and min_x <= 0 else 0
            df[f"log_{col}"] = np.log(x + shift)

    df["cycle_order"] = df["cycle"].astype("string").str[:4].astype(float)
    return df


def make_pipeline(model_name: str, cont: list[str], cat: list[str]) -> Pipeline:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num_pipe, cont), ("cat", cat_pipe, cat)], remainder="drop", verbose_feature_names_out=False)

    if model_name == "logistic_l2_c1":
        clf = LogisticRegression(max_iter=5000, C=1.0)
    elif model_name == "hgb_balanced":
        clf = HistGradientBoostingClassifier(max_iter=260, learning_rate=0.025, max_leaf_nodes=15, l2_regularization=0.10, random_state=RANDOM_STATE)
    elif model_name == "gb_shallow":
        clf = GradientBoostingClassifier(n_estimators=220, learning_rate=0.025, max_depth=2, min_samples_leaf=35, random_state=RANDOM_STATE)
    elif model_name == "extra_trees_conservative":
        clf = ExtraTreesClassifier(n_estimators=320, min_samples_leaf=25, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1)
    else:
        raise ValueError(f"Unknown final manuscript model: {model_name}")
    return Pipeline([("preprocess", pre), ("model", clf)])


def weighted_brier(y: pd.Series, pred: np.ndarray, w: pd.Series) -> float:
    return float(np.average((np.asarray(y) - pred) ** 2, weights=np.asarray(w)))


def calibration_slope(y: pd.Series, pred: np.ndarray, w: pd.Series) -> tuple[float, float]:
    eps = 1e-6
    lp = np.log(np.clip(pred, eps, 1 - eps) / np.clip(1 - pred, eps, 1 - eps)).reshape(-1, 1)
    cal = LogisticRegression(max_iter=3000)
    cal.fit(lp, y, sample_weight=w)
    return float(cal.intercept_[0]), float(cal.coef_[0][0])
