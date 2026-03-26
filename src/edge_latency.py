"""
edge_latency.py — Edge Device Latency Measurement
==================================================

Dedicated latency profiling for the streaming anomaly detection
pipeline, designed to measure per-sample end-to-end latency on
resource-constrained edge gateways.

Tracks:
  - Per-sample latency (feature extraction → scoring → alert decision)
  - Rolling-window statistics (P50, P95, P99, max)
  - Throughput (samples / second)
  - Latency spike detection
  - Histogram data for visualization

Usage
-----
    from edge_latency import EdgeLatencyTracker

    tracker = EdgeLatencyTracker()
    for sample in stream:
        tracker.start()
        # ... process sample ...
        tracker.stop()

    tracker.print_report()
"""

import time
import numpy as np
from collections import deque


# ─── EdgeLatencyTracker ───────────────────────────────────────────────

class EdgeLatencyTracker:
    """
    Tracks per-sample latency for the streaming detection pipeline.

    Parameters
    ----------
    window_size : int
        Rolling window size for percentile calculations.
    spike_threshold_ms : float
        Latency above this is considered a spike.
    """

    def __init__(self, window_size=1000, spike_threshold_ms=50.0):
        self.window_size = window_size
        self.spike_threshold_ms = spike_threshold_ms

        # Storage
        self._all_latencies = []
        self._window = deque(maxlen=window_size)
        self._spikes = []
        self._start_time = None
        self._first_sample_time = None
        self._last_sample_time = None
        self._current_start = None

    def start(self):
        """Mark the start of processing for one sample."""
        self._current_start = time.perf_counter()
        if self._first_sample_time is None:
            self._first_sample_time = time.time()
            self._start_time = time.time()

    def stop(self, sample_index=None):
        """
        Mark the end of processing for one sample.

        Parameters
        ----------
        sample_index : int, optional — for spike tracking

        Returns
        -------
        float — latency in milliseconds
        """
        if self._current_start is None:
            return 0.0

        elapsed = time.perf_counter() - self._current_start
        latency_ms = elapsed * 1000.0
        self._current_start = None
        self._last_sample_time = time.time()

        # Record
        self._all_latencies.append(latency_ms)
        self._window.append(latency_ms)

        # Spike detection
        if latency_ms > self.spike_threshold_ms:
            self._spikes.append({
                "sample_index": sample_index,
                "latency_ms": latency_ms,
                "timestamp": time.time(),
            })

        return latency_ms

    def record(self, latency_ms, sample_index=None):
        """
        Directly record a latency value (alternative to start/stop).
        """
        self._all_latencies.append(latency_ms)
        self._window.append(latency_ms)
        self._last_sample_time = time.time()
        if self._first_sample_time is None:
            self._first_sample_time = time.time()
            self._start_time = time.time()

        if latency_ms > self.spike_threshold_ms:
            self._spikes.append({
                "sample_index": sample_index,
                "latency_ms": latency_ms,
                "timestamp": time.time(),
            })

    @property
    def count(self):
        return len(self._all_latencies)

    @property
    def total_time_s(self):
        if self._first_sample_time and self._last_sample_time:
            return self._last_sample_time - self._first_sample_time
        return 0.0

    @property
    def throughput(self):
        """Samples per second."""
        t = self.total_time_s
        return self.count / t if t > 0 else 0.0

    def percentile(self, p, use_window=False):
        """
        Compute the p-th percentile of latencies.

        Parameters
        ----------
        p : float — percentile (0–100)
        use_window : bool — use rolling window instead of all data
        """
        data = list(self._window) if use_window else self._all_latencies
        if not data:
            return 0.0
        return float(np.percentile(data, p))

    def get_stats(self, use_window=False):
        """
        Compute comprehensive latency statistics.

        Returns
        -------
        dict with latency percentiles, throughput, spike info
        """
        data = list(self._window) if use_window else self._all_latencies
        if not data:
            return {"n_samples": 0}

        arr = np.array(data)
        stats = {
            "n_samples":       self.count,
            "total_time_s":    round(self.total_time_s, 3),
            "throughput_sps":  round(self.throughput, 1),
            "mean_ms":         round(float(arr.mean()), 3),
            "std_ms":          round(float(arr.std()), 3),
            "min_ms":          round(float(arr.min()), 3),
            "p50_ms":          round(float(np.percentile(arr, 50)), 3),
            "p90_ms":          round(float(np.percentile(arr, 90)), 3),
            "p95_ms":          round(float(np.percentile(arr, 95)), 3),
            "p99_ms":          round(float(np.percentile(arr, 99)), 3),
            "max_ms":          round(float(arr.max()), 3),
            "n_spikes":        len(self._spikes),
            "spike_threshold": self.spike_threshold_ms,
        }
        return stats

    def get_histogram(self, bins=20):
        """
        Compute histogram data for latency distribution.

        Returns
        -------
        dict with 'bin_edges', 'counts', 'bin_centers'
        """
        if not self._all_latencies:
            return {"bin_edges": [], "counts": [], "bin_centers": []}

        arr = np.array(self._all_latencies)
        counts, bin_edges = np.histogram(arr, bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        return {
            "bin_edges":   bin_edges.tolist(),
            "counts":      counts.tolist(),
            "bin_centers":  bin_centers.tolist(),
        }

    def print_report(self):
        """Print a formatted latency report to console."""
        stats = self.get_stats()

        if stats["n_samples"] == 0:
            print("  No latency data recorded.")
            return

        print(f"\n{'-'*60}")
        print(f"  EDGE LATENCY REPORT")
        print(f"{'-'*60}")
        print(f"  Samples processed  : {stats['n_samples']}")
        print(f"  Total time         : {stats['total_time_s']:.1f}s")
        print(f"  Throughput         : {stats['throughput_sps']:.1f} samples/s")
        print(f"")
        print(f"  Latency Percentiles:")
        print(f"    Mean   : {stats['mean_ms']:>8.3f} ms")
        print(f"    P50    : {stats['p50_ms']:>8.3f} ms")
        print(f"    P90    : {stats['p90_ms']:>8.3f} ms")
        print(f"    P95    : {stats['p95_ms']:>8.3f} ms")
        print(f"    P99    : {stats['p99_ms']:>8.3f} ms")
        print(f"    Max    : {stats['max_ms']:>8.3f} ms")
        print(f"    Std    : {stats['std_ms']:>8.3f} ms")
        print(f"")
        print(f"  Spikes (>{stats['spike_threshold']:.0f}ms) : {stats['n_spikes']}")

        # Simple ASCII histogram
        hist = self.get_histogram(bins=12)
        if hist["counts"]:
            max_count = max(hist["counts"]) or 1
            print(f"\n  Latency Distribution:")
            for center, count in zip(hist["bin_centers"], hist["counts"]):
                bar_len = int(count / max_count * 30)
                bar = "#" * bar_len
                print(f"    {center:>7.2f}ms │{bar} ({count})")

        print(f"{'-'*60}")

    def export_stats(self):
        """Export stats dict suitable for JSON serialization."""
        stats = self.get_stats()
        stats["histogram"] = self.get_histogram()
        stats["spikes"] = self._spikes[:20]  # cap at 20
        return stats


# ─── Convenience: context manager ────────────────────────────────────

class LatencyTimer:
    """
    Context manager for measuring a single operation.

    Usage
    -----
        tracker = EdgeLatencyTracker()
        with LatencyTimer(tracker, sample_index=42) as lt:
            # ... do work ...
        print(f"Took {lt.latency_ms:.2f}ms")
    """

    def __init__(self, tracker, sample_index=None):
        self.tracker = tracker
        self.sample_index = sample_index
        self.latency_ms = 0.0

    def __enter__(self):
        self.tracker.start()
        return self

    def __exit__(self, *args):
        self.latency_ms = self.tracker.stop(sample_index=self.sample_index)


# ─── CLI for standalone testing ───────────────────────────────────────

if __name__ == "__main__":
    print("EdgeLatencyTracker — standalone test")
    print("-" * 40)

    tracker = EdgeLatencyTracker(spike_threshold_ms=5.0)

    # Simulate latencies
    rng = np.random.default_rng(42)
    for i in range(200):
        tracker.start()
        # Simulate work (0.1ms – 10ms)
        sleep_time = rng.exponential(0.001)  # ~1ms average
        time.sleep(sleep_time)
        tracker.stop(sample_index=i)

    tracker.print_report()
    print("\nExported stats (first few keys):")
    stats = tracker.export_stats()
    for k in list(stats.keys())[:8]:
        print(f"  {k}: {stats[k]}")
