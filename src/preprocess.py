"""
preprocess.py — Data Cleaning, Filtering, and Scaling
=====================================================

Pipeline:
  1. Load raw CSV
  2. Drop identifier columns (flow_id, IPs, timestamps)
  3. Drop columns with >80% missing values
  4. Fill remaining numeric NAs with median
  5. Encode categorical columns (label_category -> numeric)
  6. Select numeric features
  7. Scale with StandardScaler
  8. Save preprocessed data and scaler artifact
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

from utils import get_logger

logger = get_logger(__name__)

# Columns typically dropped (identifiers, not features)
DROP_COLS = ["flow_id", "src_ip", "dst_ip", "timestamp"]

# Label column name (kept separately for evaluation, not scaled)
LABEL_COL = "label"


def load_csv(path, nrows=None):
    """Load a CSV file, optionally limiting rows."""
    logger.info(f"Loading {path}" + (f" (nrows={nrows})" if nrows else ""))
    df = pd.read_csv(path, nrows=nrows)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


def basic_clean(df):
    """
    Drop identifier columns, remove high-NA columns, fill remaining NAs.
    """
    # Drop identifier columns
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    if cols_to_drop:
        logger.info(f"Dropping identifier columns: {cols_to_drop}")
        df = df.drop(columns=cols_to_drop)

    # Drop columns with >80% missing values
    thresh = int(0.2 * len(df))
    before = set(df.columns)
    df = df.dropna(thresh=thresh, axis=1)
    dropped = before - set(df.columns)
    if dropped:
        logger.info(f"Dropped high-NA columns: {dropped}")

    # Fill numeric NAs with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for c in numeric_cols:
        na_count = df[c].isna().sum()
        if na_count > 0:
            df[c] = df[c].fillna(df[c].median())
            logger.debug(f"Filled {na_count} NAs in '{c}' with median")

    # Replace infinities with NaN, then fill with median
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for c in df.select_dtypes(include=[np.number]).columns:
        na_count = df[c].isna().sum()
        if na_count > 0:
            df[c] = df[c].fillna(df[c].median())

    return df


def encode_categoricals(df):
    """Encode non-numeric columns with LabelEncoder."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    cat_cols = [c for c in cat_cols if c != LABEL_COL]

    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        logger.info(f"Encoded categorical '{col}' ({len(le.classes_)} classes)")
    return df, encoders


def select_features(df, features=None):
    """
    Select numeric features for model input.
    If `features` is None, auto-selects all numeric columns except 'label'.
    """
    if features is None:
        features = [
            c
            for c in df.columns
            if df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
            and c != LABEL_COL
        ]
    logger.info(f"Selected {len(features)} features: {features[:10]}{'...' if len(features) > 10 else ''}")
    return df[features]


def scale_features(X, scaler_path=None):
    """
    Fit StandardScaler and transform features.
    Optionally saves scaler to disk.
    """
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    if scaler_path:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        logger.info(f"Saved scaler to {scaler_path}")
    return Xs, scaler


def preprocess_pipeline(infile, outfile, nrows=None, scaler_path="models/scaler.joblib"):
    """
    Full preprocessing pipeline: load -> clean -> encode -> select -> scale -> save.
    Returns the preprocessed DataFrame and labels (if available).
    """
    # Load
    df = load_csv(infile, nrows=nrows)

    # Extract labels if present
    labels = None
    if LABEL_COL in df.columns:
        labels = df[LABEL_COL].copy()
        logger.info(f"Label distribution:\n{labels.value_counts()}")

    # Also save label_text / label_category if present for evaluation
    label_text_col = None
    for candidate in ["label_text", "label_category", "attack_cat", "category", "subcategory"]:
        if candidate in df.columns:
            label_text_col = candidate
            break

    # Clean
    df = basic_clean(df)

    # Encode categoricals
    df, encoders = encode_categoricals(df)

    # Select numeric features
    features_df = select_features(df)

    # Scale
    Xs, scaler = scale_features(features_df, scaler_path=scaler_path)

    # Save preprocessed features
    os.makedirs(os.path.dirname(outfile), exist_ok=True)
    out_df = pd.DataFrame(Xs, columns=features_df.columns)
    out_df.to_csv(outfile, index=False)
    logger.info(f"Saved preprocessed data to {outfile} ({len(out_df)} rows × {len(out_df.columns)} cols)")

    # Save labels alongside for evaluation
    if labels is not None:
        labels_path = outfile.replace(".csv", "_labels.csv")
        labels_df = pd.DataFrame({"label": labels.values})
        if label_text_col and label_text_col in df.columns:
            labels_df["label_text"] = df[label_text_col].values[: len(labels)]
        labels_df.to_csv(labels_path, index=False)
        logger.info(f"Saved labels to {labels_path}")

    return out_df, labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Preprocess IoT network flow data")
    ap.add_argument("--in", dest="infile", required=True, help="Input CSV path")
    ap.add_argument("--out", dest="outfile", required=True, help="Output preprocessed CSV path")
    ap.add_argument("--nrows", type=int, default=None, help="Limit number of rows loaded")
    ap.add_argument("--scaler", default="models/scaler.joblib", help="Path to save scaler")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("data/preprocessed", exist_ok=True)

    preprocess_pipeline(args.infile, args.outfile, nrows=args.nrows, scaler_path=args.scaler)
    print("Preprocessing complete.")
