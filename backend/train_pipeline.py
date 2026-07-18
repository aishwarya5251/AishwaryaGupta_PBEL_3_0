"""
Retrain the fraud model correctly from the original dataset.

This fixes two real bugs found in creditcard_-_with_outlier_suppression.ipynb:

1. Data leakage: the notebook computed IQR outlier bounds and fit the Amount
   StandardScaler on the *entire* dataset before doing train/test split.
   Here we split first, then fit both on the training split only.

2. Wrong model shipped: the notebook's own comparison table shows
   RandomOverSampler gave the best classical-ML result (F1 0.804, AUC 0.898),
   but a bug in the notebook re-fit the final saved model on the raw
   imbalanced data instead (F1 0.271, AUC 0.752). This script trains on the
   RandomOverSampler-balanced data as the notebook's own results recommend.

Usage:
    python train_pipeline.py --csv /path/to/creditcard.csv

Dataset: Kaggle "Credit Card Fraud Detection" (mlg-ulb/creditcardfraud).
Not included in this repo -- download it yourself and pass its path.

Writes:
    artifacts/fraud_model.pkl       (overwrites the demo model)
    artifacts/amount_scaler.pkl     (enables non-demo-mode predictions)
    artifacts/model_metadata.json   (updated with real metrics from this run)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
NUMERIC_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def compute_iqr_bounds(df: pd.DataFrame, columns: list[str]) -> dict:
    bounds = {}
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return bounds


def apply_iqr_clip(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    df = df.copy()
    for col, (lower, upper) in bounds.items():
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def main(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates()

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=85
    )

    # Fit outlier bounds + Amount scaler on TRAIN split only (fixes leakage)
    bounds = compute_iqr_bounds(X_train, NUMERIC_COLUMNS)
    X_train = apply_iqr_clip(X_train, bounds)
    X_test = apply_iqr_clip(X_test, bounds)

    amount_scaler = StandardScaler()
    X_train["Amount"] = amount_scaler.fit_transform(X_train[["Amount"]])
    X_test["Amount"] = amount_scaler.transform(X_test[["Amount"]])

    # Balance with RandomOverSampler (the notebook's own best-performing
    # classical-ML configuration)
    ros = RandomOverSampler(random_state=85)
    X_train_ros, y_train_ros = ros.fit_resample(X_train, y_train)

    model = lgb.LGBMClassifier()
    model.fit(X_train_ros, y_train_ros)

    y_pred = model.predict(X_test)
    metrics = {
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, y_pred),
    }
    print("Retrained model metrics:", metrics)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / "fraud_model.pkl")
    joblib.dump(amount_scaler, ARTIFACTS_DIR / "amount_scaler.pkl")

    metadata_path = ARTIFACTS_DIR / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    metadata["shipped_model"] = {
        "file": "fraud_model.pkl",
        "algorithm": "LGBMClassifier",
        "trained_on": "RandomOverSampler-balanced X_train/y_train (bounds + scaler fit on train split only)",
        "known_bug": None,
        "metrics": metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(f"Wrote artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to creditcard.csv")
    args = parser.parse_args()
    main(args.csv)
