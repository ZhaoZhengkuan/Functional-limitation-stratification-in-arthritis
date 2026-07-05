#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Centralised configuration for the analysis pipeline.

All filesystem locations are resolved here so that the scripts can be run on
any machine without editing source code. Paths can be overridden with
environment variables; otherwise sensible defaults relative to the repository
root are used.

Environment variables
---------------------
ARTHRITIS_DATA_DIR
    Directory containing the harmonised analytic input CSV files
    (default: ``<repo>/data``).
ARTHRITIS_OUTPUT_DIR
    Directory where derived tables, artifacts, and source data are written
    (default: ``<repo>/outputs``).
ARTHRITIS_POST2021_DIR
    Directory containing the converted updated-cycle (2021-2023) CSV files
    (default: ``<repo>/data/post2021``).
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (this file lives in <repo>/src/config.py)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve(env_var: str, default: Path) -> Path:
    value = os.environ.get(env_var)
    return Path(value).expanduser().resolve() if value else default


# --- Input data ---------------------------------------------------------------
# Directory holding harmonised analytic CSV files produced by upstream
# harmonisation (not distributed with this repository).
DATA_DIR = _resolve("ARTHRITIS_DATA_DIR", REPO_ROOT / "data")

# Primary harmonised analytic dataset (multi-cycle, 2003-2018).
ANALYTIC_INPUT = DATA_DIR / "main_preliminary_analytic_dataset.csv"

# Converted updated-cycle (August 2021-August 2023) component CSV files
# used for the FNQ440 bridge analysis.
POST2021_DIR = _resolve("ARTHRITIS_POST2021_DIR", DATA_DIR / "post2021")


# --- Outputs ------------------------------------------------------------------
OUTPUT_DIR = _resolve("ARTHRITIS_OUTPUT_DIR", REPO_ROOT / "outputs")

# Intermediate prediction/metric files (Step 1).
INTERMEDIATE_DIR = OUTPUT_DIR / "intermediate"

# Manuscript tables.
TABLES_DIR = OUTPUT_DIR / "tables"

# Supplementary tables.
SUPP_TABLES_DIR = OUTPUT_DIR / "supplementary_tables"

# Serialised model artifacts.
ARTIFACTS_DIR = OUTPUT_DIR / "model_artifacts"


# --- Reproducibility ----------------------------------------------------------
RANDOM_STATE = 20260613


def ensure_output_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for d in [OUTPUT_DIR, INTERMEDIATE_DIR, TABLES_DIR, SUPP_TABLES_DIR, ARTIFACTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
