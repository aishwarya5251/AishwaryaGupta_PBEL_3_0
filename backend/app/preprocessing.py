"""
Preprocessing pipeline that mirrors the training notebook
(creditcard_-_with_outlier_suppression.ipynb).

Steps applied at training time, in order:
  1. Drop duplicate rows (not applicable at inference time, single-row/batch predict)
  2. IQR-based outlier clipping on every numeric column (Time, V1-V28, Amount)
  3. StandardScaler applied to the 'Amount' column only

IMPORTANT CAVEAT (read before deploying to production):
The IQR bounds below are the exact values printed by the training notebook, so
clipping is reproduced faithfully. The Amount StandardScaler, however, was
fit inline in the notebook and never saved to disk -- only the fitted
LGBMClassifier (fraud_model.pkl) was persisted. We do not have the original
creditcard.csv here to refit it.

Consequences:
  - Amount is clipped correctly (bounds below).
  - Amount is NOT re-scaled by default (`amount_scaler` is None), because we
    have no legitimate way to recover the exact mean/std used at training
    time without the original dataset. Since the shipped model reads a
    scaled Amount, predictions in this default "demo mode" will be
    directionally reasonable but not numerically calibrated for the Amount
    feature specifically.
  - Run `backend/train_pipeline.py` with the real creditcard.csv (Kaggle:
    mlg-ulb/creditcardfraud) to fit a fresh, correctly-scaled pipeline and
    write `artifacts/amount_scaler.pkl`. When that file is present, this
    module picks it up automatically and demo_mode flips to False.

This is called out explicitly (rather than silently guessing a scaler) so
nobody mistakes demo-mode predictions for calibrated production output.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
AMOUNT_SCALER_PATH = ARTIFACTS_DIR / "amount_scaler.pkl"

# Model's expected input columns/order (from model.feature_name_)
FEATURE_ORDER = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Exact IQR clip bounds captured from the training notebook's printed output
IQR_BOUNDS = {
    "Time": (-73435.125, 266937.875),
    "V1": (-4.263979957375013, 4.66409638031512),
    "V2": (-2.7012257535647324, 2.901188080680856),
    "V3": (-3.7646449731967664, 3.901922942775768),
    "V4": (-3.2348066128229642, 3.1243191108670314),
    "V5": (-2.6429012689627394, 2.565289501788516),
    "V6": (-2.517765132942298, 2.1455265045234526),
    "V7": (-2.236984407382578, 2.2549488340082777),
    "V8": (-1.0106267049372626, 1.127501917245117),
    "V9": (-2.504517212462476, 2.4562733021698424),
    "V10": (-2.019373365934702, 1.937413985079625),
    "V11": (-3.013492029375163, 2.991421924993211),
    "V12": (-1.940959067195664, 2.1517378233445275),
    "V13": (-2.6144226683861955, 2.6297389030325533),
    "V14": (-1.802834475317419, 1.8694375506322691),
    "V15": (-2.428785787237029, 2.4974380585726976),
    "V16": (-1.952416410433839, 2.0090683754969976),
    "V17": (-1.8082765194756663, 1.7233206514410115),
    "V18": (-1.997969244031534, 2.0019106106399303),
    "V19": (-1.8284841911416798, 1.8307032086348136),
    "V20": (-0.7284838654918867, 0.6502217079234472),
    "V21": (-0.8500526757143614, 0.8079413701109317),
    "V22": (-2.1491170627897875, 2.1346625540285644),
    "V23": (-0.6258812915555879, 0.6119262842552472),
    "V24": (-1.5457413287661317, 1.63102637301134),
    "V25": (-1.3197144770106826, 1.3528964721899515),
    "V26": (-1.1773004551337805, 1.0907983567473634),
    "V27": (-0.3134143028572532, 0.3339816451473099),
    "V28": (-0.2494592299657585, 0.2749172881886554),
    "Amount": (-102.26500000000001, 185.375),
}


def _load_amount_scaler():
    if AMOUNT_SCALER_PATH.exists():
        return joblib.load(AMOUNT_SCALER_PATH)
    return None


class Preprocessor:
    def __init__(self):
        self.amount_scaler = _load_amount_scaler()
        self.demo_mode = self.amount_scaler is None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(FEATURE_ORDER) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df = df[FEATURE_ORDER].copy()

        # 1. IQR clipping, identical bounds to training
        for col, (lower, upper) in IQR_BOUNDS.items():
            df[col] = df[col].clip(lower=lower, upper=upper)

        # 2. Amount scaling (only if we have a real fitted scaler)
        if self.amount_scaler is not None:
            df["Amount"] = self.amount_scaler.transform(df[["Amount"]])

        return df

    def transform_row(self, row: dict) -> pd.DataFrame:
        return self.transform(pd.DataFrame([row]))
