"""
features.py — Lightweight Feature Extraction
============================================

Derives edge-friendly features from IoT network flow data.
Keeps feature dimensionality small (8–25 features) for
constrained gateway deployment.

Typical derived features:
  - bytes_per_pkt   : average bytes per packet
  - pkts_per_sec    : packets per second
  - bytes_per_sec   : bytes per second
  - src_byte_ratio  : fraction of bytes from source
"""

import numpy as np
import pandas as pd

from utils import get_logger

logger = get_logger(__name__)

# Small epsilon to avoid division by zero
EPS = 1e-6

# Maximum value for clipping derived features (avoid overflow on edge)
CLIP_MAX = 1e6


def derive_features(df):
    """
    Add derived features from base flow columns.

    Expected columns (at least some of):
      tot_bytes, tot_pkts, duration, src_bytes, dst_bytes,
      src_pkts, dst_pkts, src_port, dst_port, protocol

    Missing columns are silently skipped.
    """
    derived_count = 0

    # Bytes per packet
    if "tot_bytes" in df.columns and "tot_pkts" in df.columns:
        df["bytes_per_pkt"] = (df["tot_bytes"] / (df["tot_pkts"] + EPS)).clip(0, CLIP_MAX)
        derived_count += 1

    # Packets per second
    if "tot_pkts" in df.columns and "duration" in df.columns:
        df["pkts_per_sec"] = (df["tot_pkts"] / (df["duration"] + EPS)).clip(0, CLIP_MAX)
        derived_count += 1

    # Bytes per second
    if "tot_bytes" in df.columns and "duration" in df.columns:
        df["bytes_per_sec"] = (df["tot_bytes"] / (df["duration"] + EPS)).clip(0, CLIP_MAX)
        derived_count += 1

    # Source bytes ratio
    if "src_bytes" in df.columns and "tot_bytes" in df.columns:
        df["src_byte_ratio"] = (df["src_bytes"] / (df["tot_bytes"] + EPS)).clip(0, 1)
        derived_count += 1

    # Source packets ratio
    if "src_pkts" in df.columns and "tot_pkts" in df.columns:
        df["src_pkt_ratio"] = (df["src_pkts"] / (df["tot_pkts"] + EPS)).clip(0, 1)
        derived_count += 1

    # Mean packet size from destination
    if "dst_bytes" in df.columns and "dst_pkts" in df.columns:
        df["dst_bytes_per_pkt"] = (df["dst_bytes"] / (df["dst_pkts"] + EPS)).clip(0, CLIP_MAX)
        derived_count += 1

    logger.info(f"Derived {derived_count} new features. Total columns: {len(df.columns)}")
    return df


def drop_low_variance(df, threshold=0.01):
    """
    Drop features with variance below threshold.
    Useful for removing near-constant features.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    variances = df[numeric_cols].var()
    low_var = variances[variances < threshold].index.tolist()
    if low_var:
        logger.info(f"Dropping {len(low_var)} low-variance features: {low_var}")
        df = df.drop(columns=low_var)
    return df


def select_top_k(df, labels=None, k=12):
    """
    Select top K features by variance (unsupervised) or by
    mutual information (if labels are provided).

    Parameters
    ----------
    df : pd.DataFrame — numeric features only
    labels : array-like, optional — target labels for supervised selection
    k : int — number of features to keep

    Returns
    -------
    pd.DataFrame with top K features selected
    """
    from sklearn.feature_selection import SelectKBest, mutual_info_classif, VarianceThreshold

    numeric_df = df.select_dtypes(include=[np.number])

    if labels is not None:
        selector = SelectKBest(score_func=mutual_info_classif, k=min(k, len(numeric_df.columns)))
        Xs = selector.fit_transform(numeric_df, labels)
        mask = selector.get_support()
        selected = numeric_df.columns[mask].tolist()
    else:
        # Unsupervised: select by variance
        variances = numeric_df.var().sort_values(ascending=False)
        selected = variances.head(k).index.tolist()

    logger.info(f"Selected top {len(selected)} features: {selected}")
    return df[selected]


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Derive features from flow data")
    ap.add_argument("--in", dest="infile", required=True, help="Input CSV path")
    ap.add_argument("--out", dest="outfile", required=True, help="Output CSV path")
    ap.add_argument("--top-k", type=int, default=None, help="Select top K features by variance")
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")

    df = derive_features(df)
    df = drop_low_variance(df)

    if args.top_k:
        df = select_top_k(df, k=args.top_k)

    os.makedirs(os.path.dirname(args.outfile) or ".", exist_ok=True)
    df.to_csv(args.outfile, index=False)
    logger.info(f"Saved features to {args.outfile}")
    print(f"Feature extraction complete. Shape: {df.shape}")
