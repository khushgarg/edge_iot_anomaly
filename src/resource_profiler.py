"""
resource_profiler.py — Measure Latency, RAM, and CPU
====================================================

Tools for profiling model inference on edge-like environments:
  - Memory (RSS) tracking via psutil
  - CPU % sampling
  - Per-sample and batch latency
  - Model file size measurement

For constrained simulation, use Docker:
  docker run --rm -it --memory=512m --cpus=0.5 ...
"""

import os
import time
import psutil
import numpy as np

from utils import get_logger

logger = get_logger(__name__)


def measure_memory_cpu_during_function(func, *args, **kwargs):
    """
    Execute a function while measuring memory (RSS) and CPU usage.

    Parameters
    ----------
    func : callable — function to profile
    *args, **kwargs — arguments to pass to func

    Returns
    -------
    result : return value of func
    metrics : dict with 'elapsed', 'mem_rss_bytes', 'cpu_percent'
    """
    process = psutil.Process()

    # Record baseline
    mem_before = process.memory_info().rss

    # Execute
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    t1 = time.perf_counter()

    # Record after
    mem_after = process.memory_info().rss
    cpu_percent = psutil.cpu_percent(interval=0.1)

    metrics = {
        "elapsed": t1 - t0,
        "mem_rss_bytes": mem_after,
        "mem_delta_bytes": mem_after - mem_before,
        "cpu_percent": cpu_percent,
    }

    logger.info(
        f"Profile: {t1-t0:.4f}s, "
        f"RSS={mem_after/(1024*1024):.1f}MB "
        f"(+{(mem_after-mem_before)/(1024*1024):.1f}MB), "
        f"CPU={cpu_percent:.1f}%"
    )

    return result, metrics


def measure_inference_latency(model, X, score_fn, n_runs=5):
    """
    Measure per-sample inference latency averaged over multiple runs.

    Parameters
    ----------
    model : trained model
    X : array-like — input data
    score_fn : callable(model, X) -> scores
    n_runs : int — number of timing runs to average

    Returns
    -------
    dict with timing statistics
    """
    n_samples = len(X)
    times = []

    for i in range(n_runs):
        t0 = time.perf_counter()
        _ = score_fn(model, X)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times = np.array(times)

    stats = {
        "n_samples": n_samples,
        "n_runs": n_runs,
        "total_mean_s": float(times.mean()),
        "total_std_s": float(times.std()),
        "per_sample_mean_ms": float(times.mean() / n_samples * 1000),
        "per_sample_std_ms": float(times.std() / n_samples * 1000),
        "throughput_samples_per_sec": float(n_samples / times.mean()),
    }

    logger.info(
        f"Latency: {stats['per_sample_mean_ms']:.3f} ± "
        f"{stats['per_sample_std_ms']:.3f} ms/sample "
        f"({stats['throughput_samples_per_sec']:.0f} samples/s, "
        f"averaged over {n_runs} runs)"
    )

    return stats


def model_size(path):
    """Return the file size of a model in bytes."""
    size = os.path.getsize(path)
    logger.info(f"Model size: {path} = {size/1024:.1f} KB")
    return size


def profile_full_pipeline(model, X, score_fn, model_path, n_runs=5):
    """
    Full profiling: latency, memory, CPU, and model size.

    Parameters
    ----------
    model : trained model
    X : array-like
    score_fn : callable
    model_path : str — path to model file
    n_runs : int

    Returns
    -------
    dict with comprehensive profiling results
    """
    # Latency
    latency_stats = measure_inference_latency(model, X, score_fn, n_runs=n_runs)

    # Memory & CPU during single run
    _, mem_stats = measure_memory_cpu_during_function(score_fn, model, X)

    # Model size
    size_bytes = model_size(model_path)

    # Combine
    profile = {
        **latency_stats,
        "mem_rss_bytes": mem_stats["mem_rss_bytes"],
        "mem_rss_mb": mem_stats["mem_rss_bytes"] / (1024 * 1024),
        "mem_delta_bytes": mem_stats["mem_delta_bytes"],
        "cpu_percent": mem_stats["cpu_percent"],
        "model_size_bytes": size_bytes,
        "model_size_kb": size_bytes / 1024,
    }

    # Print summary
    print(f"\n{'-'*50}")
    print(f"  Resource Profile")
    print(f"{'-'*50}")
    print(f"  Per-sample latency : {profile['per_sample_mean_ms']:.3f} ms")
    print(f"  Throughput         : {profile['throughput_samples_per_sec']:.0f} samples/s")
    print(f"  Peak RSS           : {profile['mem_rss_mb']:.1f} MB")
    print(f"  CPU %              : {profile['cpu_percent']:.1f}%")
    print(f"  Model size         : {profile['model_size_kb']:.1f} KB")
    print(f"{'-'*50}")

    return profile


if __name__ == "__main__":
    import argparse
    import joblib

    ap = argparse.ArgumentParser(description="Profile model inference resources")
    ap.add_argument("--model", required=True, help="Path to model file")
    ap.add_argument("--data", required=True, help="Path to preprocessed CSV")
    ap.add_argument("--n-runs", type=int, default=5, help="Number of timing runs")
    args = ap.parse_args()

    import pandas as pd

    # Load model
    model = joblib.load(args.model)
    cls_name = type(model).__name__

    # Load data
    df = pd.read_csv(args.data)
    X = df.values.astype(np.float32)

    # Determine scoring function
    def default_scorer(model, X):
        return -model.decision_function(X)

    # Profile
    profile = profile_full_pipeline(model, X, default_scorer, args.model, n_runs=args.n_runs)

    print("\nFull profile results:")
    for k, v in profile.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
