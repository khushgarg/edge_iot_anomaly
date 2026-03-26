"""
alert_logger.py — Structured Alert Logging for Anomaly Events
=============================================================

Logs anomaly detections in JSON Lines format with console output.

Alert file: results/alerts/alerts_YYYYMMDD_HHMMSS.jsonl
Console:    Color-coded severity output (CRITICAL / WARNING / INFO)

Each alert record:
    {timestamp, device_id, anomaly_score, threshold,
     attack_type, features, latency_ms, severity}

Usage
-----
    from alert_logger import AlertLogger

    logger = AlertLogger(threshold=0.6)
    logger.log_alert(score=0.85, device_id="sensor_01",
                     features=[...], latency_ms=1.3,
                     attack_type="burst")
    logger.print_summary()
    logger.close()
"""

import os
import sys
import json
import time
import numpy as np
from datetime import datetime
from collections import defaultdict

# Optional: color support on Windows
try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init()
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False


# ─── Severity classification ─────────────────────────────────────────

def classify_severity(score, threshold):
    """
    Classify alert severity based on how far above threshold the score is.

    Returns
    -------
    str : "CRITICAL", "WARNING", or "INFO"
    """
    if score >= threshold * 2.5:
        return "CRITICAL"
    elif score >= threshold * 1.5:
        return "WARNING"
    else:
        return "INFO"


def _color_severity(severity):
    """Return color-coded severity string for console."""
    if not HAS_COLOR:
        return severity
    colors = {
        "CRITICAL": Fore.RED + Style.BRIGHT,
        "WARNING":  Fore.YELLOW,
        "INFO":     Fore.CYAN,
    }
    return colors.get(severity, "") + severity + Style.RESET_ALL


# ─── AlertLogger ──────────────────────────────────────────────────────

class AlertLogger:
    """
    Structured alert logging for the streaming anomaly detection pipeline.

    Parameters
    ----------
    threshold : float
        Static anomaly score threshold. Scores above this trigger an alert.
    auto_threshold_percentile : float or None
        If set, use a rolling percentile of recent scores to auto-adjust
        the threshold. Overrides static threshold when active.
    output_dir : str
        Directory for alert log files.
    console_output : bool
        Whether to print alerts to console.
    max_recent : int
        Maximum recent scores to keep for auto-threshold calculation.
    """

    def __init__(self, threshold=0.5, auto_threshold_percentile=None,
                 output_dir="results/alerts", console_output=True,
                 max_recent=500):
        self.static_threshold = threshold
        self.auto_percentile = auto_threshold_percentile
        self.output_dir = output_dir
        self.console_output = console_output
        self.max_recent = max_recent

        # State
        self.alerts = []
        self.recent_scores = []
        self.severity_counts = defaultdict(int)
        self.total_samples_seen = 0
        self.start_time = time.time()

        # Open log file
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(output_dir, f"alerts_{ts}.jsonl")
        self._file = open(self.log_path, "a", encoding="utf-8")

    @property
    def threshold(self):
        """Current effective threshold (auto or static)."""
        if self.auto_percentile and len(self.recent_scores) >= 20:
            return float(np.percentile(self.recent_scores,
                                       self.auto_percentile))
        return self.static_threshold

    def update_scores(self, score):
        """
        Track a new score for auto-threshold. Called for EVERY sample,
        whether or not it triggers an alert.
        """
        self.total_samples_seen += 1
        self.recent_scores.append(float(score))
        if len(self.recent_scores) > self.max_recent:
            self.recent_scores.pop(0)

    def log_alert(self, score, device_id="unknown", features=None,
                  latency_ms=None, attack_type=None):
        """
        Log a single anomaly alert.

        Parameters
        ----------
        score : float — anomaly score
        device_id : str — source device identifier
        features : list or np.ndarray — raw feature values (optional)
        latency_ms : float — detection latency in ms (optional)
        attack_type : str — injected attack type if known (optional)
        """
        severity = classify_severity(score, self.threshold)
        self.severity_counts[severity] += 1

        record = {
            "timestamp":     datetime.now().isoformat(),
            "device_id":     device_id,
            "anomaly_score": round(float(score), 6),
            "threshold":     round(self.threshold, 6),
            "severity":      severity,
            "attack_type":   attack_type,
            "latency_ms":    round(float(latency_ms), 3) if latency_ms else None,
            "features":      [round(float(f), 4) for f in features] if features is not None else None,
        }

        # Write to JSONL file
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

        # Track in memory
        self.alerts.append(record)

        # Console output
        if self.console_output:
            sev_str = _color_severity(severity)
            atk_str = f" [{attack_type}]" if attack_type else ""
            lat_str = f" | {latency_ms:.2f}ms" if latency_ms else ""
            print(f"  [{sev_str}] ALERT {device_id} | "
                  f"score={score:.4f} (thr={self.threshold:.4f})"
                  f"{atk_str}{lat_str}")

    def get_summary(self):
        """
        Return a summary dict of all logged alerts.

        Returns
        -------
        dict with alert counts, severity breakdown, top anomalies, etc.
        """
        elapsed = time.time() - self.start_time
        n_alerts = len(self.alerts)

        summary = {
            "total_samples":    self.total_samples_seen,
            "total_alerts":     n_alerts,
            "alert_rate":       n_alerts / max(self.total_samples_seen, 1),
            "elapsed_seconds":  round(elapsed, 2),
            "alerts_per_minute": n_alerts / max(elapsed / 60, 0.001),
            "severity_counts":  dict(self.severity_counts),
            "threshold_final":  round(self.threshold, 6),
            "log_file":         self.log_path,
        }

        # Top 5 highest scoring alerts
        if self.alerts:
            sorted_alerts = sorted(self.alerts,
                                   key=lambda a: a["anomaly_score"],
                                   reverse=True)
            summary["top_anomalies"] = sorted_alerts[:5]

        return summary

    def print_summary(self):
        """Print a formatted summary to console."""
        s = self.get_summary()

        print(f"\n{'='*60}")
        print(f"  ALERT SUMMARY")
        print(f"{'='*60}")
        print(f"  Total samples processed : {s['total_samples']}")
        print(f"  Total alerts raised     : {s['total_alerts']}")
        print(f"  Alert rate              : {s['alert_rate']*100:.1f}%")
        print(f"  Duration                : {s['elapsed_seconds']:.1f}s")
        print(f"  Alerts / minute         : {s['alerts_per_minute']:.1f}")
        print(f"  Final threshold         : {s['threshold_final']:.4f}")
        print(f"  Log file                : {s['log_file']}")

        if s["severity_counts"]:
            print(f"\n  Severity Breakdown:")
            for sev in ["CRITICAL", "WARNING", "INFO"]:
                count = s["severity_counts"].get(sev, 0)
                if count > 0:
                    bar = "#" * min(count, 40)
                    print(f"    {sev:>10} : {count:>4}  {bar}")

        if "top_anomalies" in s:
            print(f"\n  Top Anomalies:")
            for i, a in enumerate(s["top_anomalies"][:3], 1):
                atk = a.get("attack_type") or "—"
                print(f"    {i}. score={a['anomaly_score']:.4f}  "
                      f"device={a['device_id']}  type={atk}")

        print(f"{'='*60}")

    def close(self):
        """Flush and close the log file."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()

    def flush(self):
        """Flush the log file without closing."""
        if self._file and not self._file.closed:
            self._file.flush()

    def __del__(self):
        self.close()


# ─── CLI for standalone testing ───────────────────────────────────────

if __name__ == "__main__":
    print("AlertLogger — standalone test")
    print("-" * 40)

    logger = AlertLogger(threshold=0.5, console_output=True)

    # Simulate some alerts
    rng = np.random.default_rng(42)
    for i in range(20):
        score = rng.exponential(0.3)
        logger.update_scores(score)
        if score > logger.threshold:
            logger.log_alert(
                score=score,
                device_id=f"test_device_{i % 3}",
                features=rng.normal(0, 1, 12).tolist(),
                latency_ms=rng.uniform(0.5, 5.0),
                attack_type=rng.choice(["burst", "exfiltration", None]),
            )

    logger.print_summary()
    logger.close()
    print(f"\nLog written to: {logger.log_path}")
