"""
evaluate.py — Compute Detection Metrics
=======================================

Computes evaluation metrics for anomaly detection:
  - ROC AUC (area under ROC curve)
  - Average Precision (area under PR curve)
  - F1 Score at given threshold
  - False Positive Rate
  - Confusion Matrix
  - Precision-Recall curve data

Labels are only used for evaluation (not training).
For unsupervised models, thresholds are set by percentile.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    f1_score,
    confusion_matrix,
    classification_report,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_logger, save_results, ensure_dirs, append_experiment_row

logger = get_logger(__name__)


def evaluate(scores, true_labels, pos_label=1, threshold_percentile=99):
    """
    Evaluate anomaly detection performance.

    Parameters
    ----------
    scores : array-like — anomaly scores (higher = more anomalous)
    true_labels : array-like — ground truth (1=anomaly, 0=normal)
    pos_label : int — label for the positive (anomaly) class
    threshold_percentile : float — percentile for threshold (e.g., 99 = top 1%)

    Returns
    -------
    dict with evaluation metrics
    """
    scores = np.array(scores)
    true_labels = np.array(true_labels)

    # Binarize labels if not already
    if set(np.unique(true_labels)) != {0, 1}:
        # Try to convert: anything != 0 is anomaly
        binary_labels = (true_labels != 0).astype(int)
        logger.info(f"Converted labels to binary: {np.unique(true_labels)} -> {{0, 1}}")
    else:
        binary_labels = true_labels.astype(int)

    # Check for invalid cases
    n_pos = binary_labels.sum()
    n_neg = len(binary_labels) - n_pos
    logger.info(f"Evaluation: {n_pos} anomalies, {n_neg} normal ({n_pos/(len(binary_labels)+1e-9)*100:.1f}% anomaly rate)")

    if n_pos == 0 or n_neg == 0:
        logger.warning("Only one class present in labels — cannot compute ROC AUC")
        return {
            "roc_auc": float("nan"),
            "avg_precision": float("nan"),
            "f1": float("nan"),
            "fpr": float("nan"),
            "threshold": float("nan"),
            "n_anomalies": int(n_pos),
            "n_normal": int(n_neg),
        }

    # ROC AUC
    auc = roc_auc_score(binary_labels, scores)

    # Average Precision
    ap = average_precision_score(binary_labels, scores)

    # Threshold: top percentile
    threshold = np.percentile(scores, threshold_percentile)
    preds = (scores >= threshold).astype(int)

    # F1 Score
    f1 = f1_score(binary_labels, preds, zero_division=0)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(binary_labels, preds).ravel()
    fpr = fp / (fp + tn + 1e-9)
    tpr = tp / (tp + fn + 1e-9)
    precision = tp / (tp + fp + 1e-9)
    recall = tpr

    results = {
        "roc_auc": float(auc),
        "avg_precision": float(ap),
        "f1": float(f1),
        "fpr": float(fpr),
        "tpr": float(tpr),
        "precision": float(precision),
        "recall": float(recall),
        "threshold": float(threshold),
        "threshold_percentile": threshold_percentile,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n_anomalies": int(n_pos),
        "n_normal": int(n_neg),
    }

    return results


def evaluate_at_multiple_thresholds(scores, true_labels, percentiles=None):
    """
    Evaluate at multiple threshold percentiles.

    Returns list of result dicts, one per threshold.
    """
    if percentiles is None:
        percentiles = [90, 95, 97, 99, 99.5]

    all_results = []
    for p in percentiles:
        res = evaluate(scores, true_labels, threshold_percentile=p)
        all_results.append(res)
        logger.info(f"  @{p}th pctl: F1={res['f1']:.3f}, FPR={res['fpr']:.4f}, AUC={res['roc_auc']:.3f}")

    return all_results


def find_optimal_threshold(scores, true_labels, metric='f1'):
    """
    Find the optimal threshold that maximizes the specified metric.
    
    Parameters
    ----------
    scores : array-like — anomaly scores (higher = more anomalous)
    true_labels : array-like — ground truth (1=anomaly, 0=normal)
    metric : str — 'f1' (default) or 'youden' (for Youden's J statistic)
    
    Returns
    -------
    dict with optimal threshold and corresponding metrics
    """
    scores = np.array(scores)
    binary_labels = (np.array(true_labels) != 0).astype(int)
    
    # Use precision-recall curve to get thresholds
    precision, recall, thresholds = precision_recall_curve(binary_labels, scores)
    
    # Calculate F1 for each threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    if metric == 'f1':
        # Find threshold that maximizes F1
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
        best_f1 = f1_scores[best_idx]
        best_precision = precision[best_idx]
        best_recall = recall[best_idx]
    else:
        # Youden's J: maximize (sensitivity + specificity - 1) = TPR - FPR
        fpr, tpr, roc_thresholds = roc_curve(binary_labels, scores)
        youden_j = tpr - fpr
        best_idx = np.argmax(youden_j)
        best_threshold = roc_thresholds[best_idx]
        best_f1 = f1_scores[best_idx] if best_idx < len(f1_scores) else 0
        best_precision = precision[best_idx] if best_idx < len(precision) else 0
        best_recall = recall[best_idx] if best_idx < len(recall) else 0
    
    # Calculate predictions at optimal threshold
    preds = (scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(binary_labels, preds).ravel()
    
    results = {
        "optimal_threshold": float(best_threshold),
        "optimal_f1": float(best_f1),
        "optimal_precision": float(best_precision),
        "optimal_recall": float(best_recall),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    
    logger.info(f"Optimal threshold: {best_threshold:.4f} (F1={best_f1:.3f}, Recall={best_recall:.3f}, Precision={best_precision:.3f})")
    
    return results


# ─── Plotting ─────────────────────────────────────────────────────────

def plot_roc_curve(scores, true_labels, save_path="results/roc_curve.png"):
    """Plot and save ROC curve."""
    binary_labels = (np.array(true_labels) != 0).astype(int)
    fpr, tpr, _ = roc_curve(binary_labels, scores)
    auc = roc_auc_score(binary_labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Anomaly Detection")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"ROC curve saved to {save_path}")


def plot_precision_recall_curve(scores, true_labels, save_path="results/pr_curve.png"):
    """Plot and save Precision-Recall curve."""
    binary_labels = (np.array(true_labels) != 0).astype(int)
    precision, recall, _ = precision_recall_curve(binary_labels, scores)
    ap = average_precision_score(binary_labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="#FF5722", lw=2, label=f"PR (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Anomaly Detection")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"PR curve saved to {save_path}")


def plot_score_distribution(scores, true_labels, save_path="results/score_dist.png"):
    """Plot anomaly score distribution for normal vs anomaly classes."""
    binary_labels = (np.array(true_labels) != 0).astype(int)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores[binary_labels == 0], bins=50, alpha=0.6, color="#4CAF50",
            label="Normal", density=True)
    ax.hist(scores[binary_labels == 1], bins=50, alpha=0.6, color="#F44336",
            label="Anomaly", density=True)
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Density")
    ax.set_title("Anomaly Score Distribution")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Score distribution saved to {save_path}")


def plot_confusion_matrix(scores, true_labels, threshold_percentile=99,
                          save_path="results/confusion_matrix.png"):
    """Plot confusion matrix heatmap."""
    binary_labels = (np.array(true_labels) != 0).astype(int)
    threshold = np.percentile(scores, threshold_percentile)
    preds = (scores >= threshold).astype(int)
    cm = confusion_matrix(binary_labels, preds)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (@{threshold_percentile}th percentile)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Evaluate anomaly detection results")
    ap.add_argument("--scores", required=True, help="Path to scores .npy file")
    ap.add_argument("--labels", required=True, help="Path to labels CSV with 'label' column")
    ap.add_argument("--threshold", type=float, default=99,
                    help="Threshold percentile (default: 99)")
    ap.add_argument("--plots", action="store_true", default=True,
                    help="Generate evaluation plots")
    ap.add_argument("--model-name", default="model",
                    help="Model name for results logging")
    args = ap.parse_args()

    ensure_dirs("results")

    # Load scores
    scores = np.load(args.scores)
    logger.info(f"Loaded {len(scores)} scores from {args.scores}")

    # Load labels
    labels_df = pd.read_csv(args.labels)
    if "label" in labels_df.columns:
        true_labels = labels_df["label"].values
    else:
        # Try first column
        true_labels = labels_df.iloc[:, 0].values
    logger.info(f"Loaded {len(true_labels)} labels from {args.labels}")

    # Ensure same length
    min_len = min(len(scores), len(true_labels))
    scores = scores[:min_len]
    true_labels = true_labels[:min_len]

    # Evaluate
    results = evaluate(scores, true_labels, threshold_percentile=args.threshold)

    # Print results
    print(f"\n{'='*55}")
    print(f"  Evaluation Results — {args.model_name}")
    print(f"{'='*55}")
    for key, val in results.items():
        if isinstance(val, float):
            print(f"  {key:<22}: {val:.4f}")
        else:
            print(f"  {key:<22}: {val}")
    print(f"{'='*55}")

    # Multi-threshold evaluation
    print("\nMulti-threshold evaluation:")
    multi_results = evaluate_at_multiple_thresholds(scores, true_labels)

    # Save results
    save_results(results, f"results/{args.model_name}_eval.json")

    # Generate plots
    if args.plots:
        plot_roc_curve(scores, true_labels, f"results/{args.model_name}_roc.png")
        plot_precision_recall_curve(scores, true_labels, f"results/{args.model_name}_pr.png")
        plot_score_distribution(scores, true_labels, f"results/{args.model_name}_score_dist.png")
        plot_confusion_matrix(scores, true_labels, args.threshold,
                              f"results/{args.model_name}_confusion.png")
        print(f"\nPlots saved to results/")


if __name__ == "__main__":
    main()
