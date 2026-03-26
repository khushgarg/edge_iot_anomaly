"""
infer.py — Inference Loop & Anomaly Scoring
============================================

Runs a trained model on preprocessed data and produces
anomaly scores. Measures per-sample latency.

Supported model types:
  - IsolationForest (.joblib)
  - LOF (.joblib)
  - OneClassSVM (.joblib)
  - Autoencoder (.h5)
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_logger, save_scores, Timer, ensure_dirs
from resource_profiler import measure_memory_cpu_during_function, model_size

logger = get_logger(__name__)


# ─── Scoring functions ────────────────────────────────────────────────

def score_iforest(model, X):
    """
    IsolationForest scoring.
    decision_function: higher = more normal → invert for anomaly score.
    """
    return -model.decision_function(X)


def score_lof(model, X):
    """
    LOF scoring (novelty=True mode).
    decision_function: higher = more normal → invert for anomaly score.
    """
    return -model.decision_function(X)


def score_ocsvm(model, X):
    """
    One-Class SVM scoring.
    decision_function: higher = more normal → invert for anomaly score.
    """
    return -model.decision_function(X)


def score_autoencoder(model, X):
    """
    Autoencoder scoring: reconstruction MSE (higher = more anomalous).
    """
    from autoencoder import ae_anomaly_scores
    return ae_anomaly_scores(model, X)


# ─── Model loading ────────────────────────────────────────────────────

def load_model(path):
    """Load model from disk. Detects type by extension."""
    if path.endswith(".h5"):
        import tensorflow as tf
        model = tf.keras.models.load_model(path)
        model_type = "autoencoder"
    elif path.endswith(".tflite"):
        model = path  # just pass the path for TFLite
        model_type = "autoencoder_tflite"
    else:
        model = joblib.load(path)
        # Detect model type from class name
        cls_name = type(model).__name__
        if "IsolationForest" in cls_name:
            model_type = "iforest"
        elif "LocalOutlierFactor" in cls_name:
            model_type = "lof"
        elif "OneClassSVM" in cls_name:
            model_type = "ocsvm"
        else:
            model_type = "unknown"

    logger.info(f"Loaded model from {path} (type: {model_type})")
    return model, model_type


# ─── Inference pipeline ───────────────────────────────────────────────

SCORERS = {
    "iforest": score_iforest,
    "lof": score_lof,
    "ocsvm": score_ocsvm,
    "autoencoder": score_autoencoder,
}


def run_inference(model, model_type, X, batch_size=None):
    """
    Run inference and return anomaly scores + timing info.

    Parameters
    ----------
    model : trained model object
    model_type : str — model identifier
    X : array-like, shape (n_samples, n_features)
    batch_size : int, optional — for batch timing

    Returns
    -------
    scores : np.ndarray — anomaly scores (higher = more anomalous)
    timing : dict — timing statistics
    """
    n_samples = len(X)

    if model_type == "autoencoder_tflite":
        from autoencoder import infer_tflite
        with Timer("TFLite inference") as t:
            X_pred = infer_tflite(model, X)
            scores = np.mean((X - X_pred) ** 2, axis=1)
    elif model_type in SCORERS:
        scorer = SCORERS[model_type]
        with Timer(f"{model_type} inference") as t:
            scores = scorer(model, X)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    timing = {
        "total_seconds": t.elapsed,
        "per_sample_ms": (t.elapsed / n_samples) * 1000,
        "n_samples": n_samples,
    }

    logger.info(
        f"Inference complete: {n_samples} samples in {t.elapsed:.4f}s "
        f"({timing['per_sample_ms']:.3f} ms/sample)"
    )

    return scores, timing


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Run anomaly detection inference")
    ap.add_argument("--model", required=True, help="Path to saved model")
    ap.add_argument("--data", required=True, help="Path to preprocessed CSV")
    ap.add_argument("--output", default="results/scores.npy",
                    help="Path to save anomaly scores")
    ap.add_argument("--profile", action="store_true",
                    help="Also profile memory and CPU usage")
    args = ap.parse_args()

    ensure_dirs("results")

    # Load model
    model, model_type = load_model(args.model)

    # Load data
    df = pd.read_csv(args.data)
    X = df.values.astype(np.float32)
    logger.info(f"Data shape: {X.shape}")

    # Run inference
    if args.profile:
        def run():
            return run_inference(model, model_type, X)

        (scores, timing), resources = measure_memory_cpu_during_function(run)
        # Merge profiling info
        timing.update(resources)
    else:
        scores, timing = run_inference(model, model_type, X)

    # Model size
    if os.path.exists(args.model):
        timing["model_size_bytes"] = model_size(args.model)
        timing["model_size_kb"] = timing["model_size_bytes"] / 1024

    # Save scores
    save_scores(scores, args.output)

    # Print summary
    print(f"\n{'='*55}")
    print(f"  Inference Summary — {model_type}")
    print(f"{'='*55}")
    print(f"  Samples        : {timing['n_samples']}")
    print(f"  Total time     : {timing['total_seconds']:.4f}s")
    print(f"  Per-sample     : {timing['per_sample_ms']:.3f} ms")
    if "model_size_kb" in timing:
        print(f"  Model size     : {timing['model_size_kb']:.1f} KB")
    if "mem_rss_bytes" in timing:
        print(f"  Peak RAM (RSS) : {timing['mem_rss_bytes'] / (1024*1024):.1f} MB")
    if "cpu_percent" in timing:
        print(f"  CPU usage      : {timing['cpu_percent']:.1f}%")
    print(f"  Scores saved   : {args.output}")
    print(f"  Score range    : [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
