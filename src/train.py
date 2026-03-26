"""
train.py — Train Anomaly Detection Models
==========================================

Supported models:
  - iforest     : Isolation Forest (preferred for edge)
  - lof         : Local Outlier Factor
  - ocsvm       : One-Class SVM
  - autoencoder : Shallow Keras Autoencoder (optional)

Edge-friendly hyperparameters are used by default:
  - n_estimators   : 50 (small forest for fast inference)
  - max_samples    : 0.5 or 'auto'
  - n_jobs          : 1 (simulate single-core gateway)
"""

import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

# Add parent dir to path so we can import utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_logger, save_model, Timer, ensure_dirs

logger = get_logger(__name__)


# ─── Isolation Forest ─────────────────────────────────────────────────

def train_iforest(X, outpath="models/iforest.joblib",
                  n_estimators=50, max_samples="auto",
                  contamination='auto', random_state=42):
    """
    Train an Isolation Forest model.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    outpath : str — path to save the trained model
    n_estimators : int — number of trees (keep low for edge)
    max_samples : 'auto' or float — fraction of samples per tree
    contamination : float — expected anomaly fraction
    random_state : int
    """
    logger.info(f"Training IsolationForest (n_estimators={n_estimators}, "
                f"contamination={contamination})")

    clf = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,  # simulate single-core edge gateway
    )

    with Timer("IsolationForest training") as t:
        clf.fit(X)

    save_model(clf, outpath)
    logger.info(f"IsolationForest trained in {t.elapsed:.2f}s on {X.shape[0]} samples")
    return clf, t.elapsed


# ─── Local Outlier Factor ─────────────────────────────────────────────

def train_lof(X, outpath="models/lof.joblib",
              n_neighbors=20, contamination='auto'):
    """
    Train Local Outlier Factor (novelty detection mode).

    Note: LOF with novelty=True can be used for prediction on new data.
    """
    logger.info(f"Training LOF (n_neighbors={n_neighbors}, "
                f"contamination={contamination})")

    clf = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True,  # enable predict/decision_function
        n_jobs=1,
    )

    with Timer("LOF training") as t:
        clf.fit(X)

    save_model(clf, outpath)
    logger.info(f"LOF trained in {t.elapsed:.2f}s on {X.shape[0]} samples")
    return clf, t.elapsed


# ─── One-Class SVM ────────────────────────────────────────────────────

def train_ocsvm(X, outpath="models/ocsvm.joblib",
                kernel="rbf", nu=0.01, max_samples=5000):
    """
    Train One-Class SVM.

    Warning: OCSVM is O(n²) — use max_samples to limit training data.
    """
    if len(X) > max_samples:
        logger.warning(f"OCSVM: subsampling from {len(X)} to {max_samples} rows")
        idx = np.random.RandomState(42).choice(len(X), max_samples, replace=False)
        X_train = X[idx]
    else:
        X_train = X

    logger.info(f"Training OneClassSVM (kernel={kernel}, nu={nu}, "
                f"samples={len(X_train)})")

    clf = OneClassSVM(kernel=kernel, nu=nu)

    with Timer("OneClassSVM training") as t:
        clf.fit(X_train)

    save_model(clf, outpath)
    logger.info(f"OneClassSVM trained in {t.elapsed:.2f}s")
    return clf, t.elapsed


# ─── Autoencoder ──────────────────────────────────────────────────────

def train_autoencoder(X, outpath="models/autoencoder.h5",
                      latent_dim=8, epochs=50, batch_size=256):
    """
    Train a shallow Keras autoencoder.

    Requires TensorFlow. Falls back gracefully if not installed.
    """
    try:
        from autoencoder import build_shallow_ae
    except ImportError:
        logger.error("Could not import autoencoder module. "
                     "Ensure src/autoencoder.py exists and TensorFlow is installed.")
        return None, 0

    input_dim = X.shape[1]
    model = build_shallow_ae(input_dim, latent_dim=latent_dim)
    logger.info(f"Training Autoencoder (input={input_dim}, latent={latent_dim}, "
                f"epochs={epochs})")

    with Timer("Autoencoder training") as t:
        model.fit(X, X, epochs=epochs, batch_size=batch_size,
                  validation_split=0.1, verbose=0)

    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    model.save(outpath)
    logger.info(f"Autoencoder saved to {outpath}")
    return model, t.elapsed


# ─── Main ─────────────────────────────────────────────────────────────

MODEL_TRAINERS = {
    "iforest": train_iforest,
    "lof": train_lof,
    "ocsvm": train_ocsvm,
    "autoencoder": train_autoencoder,
}


def main():
    ap = argparse.ArgumentParser(description="Train anomaly detection models")
    ap.add_argument("--in", dest="infile", required=True,
                    help="Path to preprocessed CSV")
    ap.add_argument("--model", default="iforest",
                    choices=list(MODEL_TRAINERS.keys()),
                    help="Model type to train")
    ap.add_argument("--out", default=None,
                    help="Override output model path")
    ap.add_argument("--contamination", type=str, default='auto',
                    help="Expected anomaly fraction ('auto' or float)")
    ap.add_argument("--n-estimators", type=int, default=50,
                    help="Number of trees (IsolationForest)")
    ap.add_argument("--latent-dim", type=int, default=8,
                    help="Latent dimension (Autoencoder)")
    ap.add_argument("--epochs", type=int, default=50,
                    help="Training epochs (Autoencoder)")
    args = ap.parse_args()

    ensure_dirs("models", "results")

    # Load data
    logger.info(f"Loading preprocessed data from {args.infile}")
    df = pd.read_csv(args.infile)
    X = df.values
    logger.info(f"Data shape: {X.shape}")

    # Default output paths
    default_paths = {
        "iforest": "models/iforest.joblib",
        "lof": "models/lof.joblib",
        "ocsvm": "models/ocsvm.joblib",
        "autoencoder": "models/autoencoder.h5",
    }
    outpath = args.out or default_paths[args.model]

    # Train
    if args.model == "iforest":
        model, elapsed = train_iforest(
            X, outpath=outpath,
            n_estimators=args.n_estimators,
            contamination=args.contamination,
        )
    elif args.model == "lof":
        model, elapsed = train_lof(X, outpath=outpath, contamination=args.contamination)
    elif args.model == "ocsvm":
        model, elapsed = train_ocsvm(X, outpath=outpath)
    elif args.model == "autoencoder":
        model, elapsed = train_autoencoder(
            X, outpath=outpath,
            latent_dim=args.latent_dim,
            epochs=args.epochs,
        )
    else:
        logger.error(f"Unknown model: {args.model}")
        sys.exit(1)

    print(f"\n{'='*50}")
    print(f"Training complete: {args.model}")
    print(f"  Elapsed   : {elapsed:.2f}s")
    print(f"  Model path: {outpath}")
    if os.path.exists(outpath):
        print(f"  Model size: {os.path.getsize(outpath) / 1024:.1f} KB")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
