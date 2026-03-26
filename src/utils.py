"""
utils.py — Shared Helpers
========================

Logging, save/load utilities, and common functions
used across the project.
"""

import os
import sys
import logging
import time
import json
import joblib
import numpy as np
import pandas as pd


# ─── Logging ──────────────────────────────────────────────────────────

def get_logger(name, level=logging.INFO):
    """
    Create a logger with console output.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        fmt = logging.Formatter(
            "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ─── Model I/O ────────────────────────────────────────────────────────

def save_model(model, path, compress=3):
    """Save a scikit-learn model with joblib compression."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(model, path, compress=compress)
    size_kb = os.path.getsize(path) / 1024
    print(f"[utils] Model saved to {path} ({size_kb:.1f} KB)")


def load_model(path):
    """Load a scikit-learn model from disk."""
    model = joblib.load(path)
    print(f"[utils] Model loaded from {path}")
    return model


# ─── Data I/O ─────────────────────────────────────────────────────────

def save_scores(scores, path):
    """Save anomaly scores as .npy file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.save(path, scores)
    print(f"[utils] Scores saved to {path} ({len(scores)} samples)")


def load_scores(path):
    """Load anomaly scores from .npy file."""
    scores = np.load(path)
    print(f"[utils] Scores loaded from {path} ({len(scores)} samples)")
    return scores


def save_results(results_dict, path):
    """Save experiment results dict to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results_dict, f, indent=2, default=str)
    print(f"[utils] Results saved to {path}")


def load_results(path):
    """Load experiment results from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def append_experiment_row(csv_path, row_dict):
    """
    Append a result row to the experiments CSV.
    Creates the file with headers if it doesn't exist.
    """
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    row_df = pd.DataFrame([row_dict])
    if os.path.exists(csv_path):
        row_df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        row_df.to_csv(csv_path, index=False)
    print(f"[utils] Appended row to {csv_path}")


# ─── Timing ───────────────────────────────────────────────────────────

class Timer:
    """Simple context-manager timer."""

    def __init__(self, label=""):
        self.label = label
        self.elapsed = 0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start
        if self.label:
            print(f"[timer] {self.label}: {self.elapsed:.4f}s")


# ─── Misc ─────────────────────────────────────────────────────────────

def model_file_size(path):
    """Return the file size of a model in bytes."""
    return os.path.getsize(path)


def ensure_dirs(*dirs):
    """Create multiple directories if they don't exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
