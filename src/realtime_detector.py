"""
realtime_detector.py — Real-Time Streaming Anomaly Detection Engine
===================================================================

Core streaming engine that ties the IoT traffic simulator, alert
logger, and edge latency tracker together into a unified pipeline.

Pipeline:
    SimulatedDevice → feature vector → model.score() → AlertLogger
                                         ↕
                                  EdgeLatencyTracker

Usage
-----
    from realtime_detector import RealtimeDetector

    detector = RealtimeDetector(model_path="models/iforest.joblib",
                                threshold=0.5)
    detector.run(rate=10, duration=60, anomaly_ratio=0.05)
"""

import os
import sys
import time
import signal
import numpy as np
import joblib

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import get_logger, ensure_dirs, Timer
from iot_traffic_simulator import (
    generate_stream, SimulatedDevice, FEATURE_NAMES, NUM_FEATURES
)
from alert_logger import AlertLogger
from edge_latency import EdgeLatencyTracker, LatencyTimer


logger = get_logger(__name__)


# ─── Model loading (reuses logic from infer.py) ──────────────────────

def load_detection_model(path):
    """
    Load a trained anomaly detection model.

    Returns
    -------
    (model, model_type, score_fn) tuple
    """
    if path.endswith(".h5"):
        import tensorflow as tf
        model = tf.keras.models.load_model(path)
        model_type = "autoencoder"

        def score_fn(m, x):
            x_2d = x.reshape(1, -1)
            pred = m.predict(x_2d, verbose=0)
            return float(np.mean((x_2d - pred) ** 2))

    elif path.endswith(".tflite"):
        model = path
        model_type = "autoencoder_tflite"

        def score_fn(m, x):
            from autoencoder import infer_tflite
            x_2d = x.reshape(1, -1)
            pred = infer_tflite(m, x_2d)
            return float(np.mean((x_2d - pred) ** 2))

    else:
        model = joblib.load(path)
        cls_name = type(model).__name__
        if "IsolationForest" in cls_name:
            model_type = "iforest"
        elif "LocalOutlierFactor" in cls_name:
            model_type = "lof"
        elif "OneClassSVM" in cls_name:
            model_type = "ocsvm"
        else:
            model_type = "unknown"

        def score_fn(m, x):
            x_2d = x.reshape(1, -1)
            return float(-m.decision_function(x_2d)[0])

    logger.info(f"Loaded model: {path} (type: {model_type})")
    return model, model_type, score_fn


# ─── Quick auto-train if no model exists ──────────────────────────────

def auto_train_iforest(n_samples=500, seed=42):
    """
    Train a lightweight IsolationForest from simulator data.
    Used when no pre-trained model is available.
    """
    from sklearn.ensemble import IsolationForest

    logger.info(f"Auto-training IsolationForest from {n_samples} simulated samples...")

    # Generate normal-only training data
    samples = []
    for features, _ in generate_stream(
        rate=0, duration=None, anomaly_ratio=0.0,
        profile="default", seed=seed
    ):
        samples.append(features)
        if len(samples) >= n_samples:
            break

    X_train = np.array(samples, dtype=np.float32)
    clf = IsolationForest(
        n_estimators=50,
        contamination=0.05,
        random_state=seed,
        n_jobs=1,
    )

    with Timer("Auto-train IsolationForest") as t:
        clf.fit(X_train)

    # Save
    out_path = "models/iforest_autotrained.joblib"
    ensure_dirs("models")
    joblib.dump(clf, out_path, compress=3)
    logger.info(f"Auto-trained model saved to {out_path} "
                f"({os.path.getsize(out_path)/1024:.1f} KB) "
                f"in {t.elapsed:.2f}s")

    return out_path


# ─── RealtimeDetector ─────────────────────────────────────────────────

class RealtimeDetector:
    """
    Real-time streaming anomaly detection engine.

    Parameters
    ----------
    model_path : str
        Path to a pre-trained model file (.joblib, .h5, .tflite).
        If None, auto-trains a lightweight IsolationForest.
    threshold : float
        Anomaly score threshold for alerts.
    auto_threshold_percentile : float or None
        Auto-adjust threshold to this percentile of recent scores.
    """

    def __init__(self, model_path=None, threshold=0.5,
                 auto_threshold_percentile=None):
        # Auto-train if needed
        if model_path is None or not os.path.exists(model_path):
            logger.warning("No model found — auto-training IsolationForest...")
            model_path = auto_train_iforest()

        self.model_path = model_path
        self.model, self.model_type, self.score_fn = \
            load_detection_model(model_path)

        self.alert_logger = AlertLogger(
            threshold=threshold,
            auto_threshold_percentile=auto_threshold_percentile,
            console_output=True,
        )

        self.latency_tracker = EdgeLatencyTracker(
            spike_threshold_ms=50.0,
        )

        # Graceful shutdown flag
        self._running = False
        self._original_sigint = None

    def _handle_sigint(self, signum, frame):
        """Handle Ctrl+C for graceful shutdown."""
        print("\n\n  Shutting down gracefully...")
        self._running = False

    def process_sample(self, features, metadata):
        """
        Process a single streaming sample through the detection pipeline.

        Parameters
        ----------
        features : np.ndarray — shape (NUM_FEATURES,)
        metadata : dict — from the traffic simulator

        Returns
        -------
        dict — result with score, is_alert, latency_ms
        """
        # Start latency measurement
        self.latency_tracker.start()

        # Score the sample
        score = self.score_fn(self.model, features)

        # Stop latency measurement
        latency_ms = self.latency_tracker.stop(
            sample_index=metadata.get("sample_index")
        )

        # Update score tracker
        self.alert_logger.update_scores(score)

        # Check threshold and log alert
        is_alert = score > self.alert_logger.threshold
        if is_alert:
            self.alert_logger.log_alert(
                score=score,
                device_id=metadata.get("device_id", "unknown"),
                features=features.tolist(),
                latency_ms=latency_ms,
                attack_type=metadata.get("attack_type"),
            )

        return {
            "score": score,
            "is_alert": is_alert,
            "latency_ms": latency_ms,
            "is_anomaly_gt": metadata.get("is_anomaly", False),
        }

    def run(self, rate=10, duration=60, anomaly_ratio=0.05,
            profile="default", device_id="edge_device_01",
            seed=None, verbose=True):
        """
        Run the streaming detection pipeline.

        Parameters
        ----------
        rate : float — samples per second
        duration : float or None — seconds to run (None = infinite)
        anomaly_ratio : float — fraction of anomalous traffic
        profile : str — traffic profile
        device_id : str — simulated device name
        seed : int or None — random seed
        verbose : bool — print per-sample output
        """
        self._running = True
        self._original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle_sigint)

        # Print header
        print(f"\n{'='*65}")
        print(f"  EDGE REAL-TIME ANOMALY DETECTION")
        print(f"{'='*65}")
        print(f"  Model       : {self.model_type} ({self.model_path})")
        print(f"  Device      : {device_id}")
        print(f"  Rate        : {rate} samples/s")
        print(f"  Duration    : {duration}s" if duration else "  Duration    : infinite")
        print(f"  Anomaly %   : {anomaly_ratio*100:.1f}%")
        print(f"  Threshold   : {self.alert_logger.threshold:.4f}")
        print(f"  Features    : {NUM_FEATURES}")
        print(f"{'='*65}")
        print(f"  Streaming... (Ctrl+C to stop)\n")

        # Stats
        processed = 0
        alerts_raised = 0
        true_positives = 0
        false_negatives = 0

        try:
            for features, meta in generate_stream(
                rate=rate,
                duration=duration,
                anomaly_ratio=anomaly_ratio,
                profile=profile,
                device_id=device_id,
                seed=seed,
            ):
                if not self._running:
                    break

                result = self.process_sample(features, meta)
                processed += 1

                if result["is_alert"]:
                    alerts_raised += 1
                    if result["is_anomaly_gt"]:
                        true_positives += 1

                if result["is_anomaly_gt"] and not result["is_alert"]:
                    false_negatives += 1

                # Periodic status (non-alert)
                if verbose and not result["is_alert"] and processed % 50 == 0:
                    lat = self.latency_tracker.percentile(50)
                    thr = self.latency_tracker.throughput
                    print(f"  [{processed:>6}] OK processing... "
                          f"score={result['score']:.4f}  "
                          f"p50={lat:.2f}ms  "
                          f"throughput={thr:.0f} sps")

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            raise
        finally:
            # Restore signal handler
            signal.signal(signal.SIGINT, self._original_sigint)

        # ─── Final report ─────────────────────────────────────────
        self._print_final_report(processed, alerts_raised,
                                 true_positives, false_negatives,
                                 anomaly_ratio)

        return {
            "processed": processed,
            "alerts": alerts_raised,
            "true_positives": true_positives,
            "false_negatives": false_negatives,
            "latency_stats": self.latency_tracker.get_stats(),
            "alert_summary": self.alert_logger.get_summary(),
        }

    def _print_final_report(self, processed, alerts, tp, fn,
                            anomaly_ratio):
        """Print the final detection + latency summary."""
        expected_anomalies = int(processed * anomaly_ratio)

        print(f"\n{'='*65}")
        print(f"  DETECTION SUMMARY")
        print(f"{'='*65}")
        print(f"  Samples processed   : {processed}")
        print(f"  Alerts raised       : {alerts}")
        print(f"  Expected anomalies  : ~{expected_anomalies}")
        print(f"  True positives      : {tp}")
        print(f"  False negatives     : {fn}")

        if expected_anomalies > 0:
            recall = tp / max(expected_anomalies, 1)
            print(f"  Detection recall    : {recall*100:.1f}%")

        if alerts > 0:
            precision = tp / alerts
            print(f"  Precision           : {precision*100:.1f}%")

        # Alert summary
        self.alert_logger.print_summary()

        # Latency report
        self.latency_tracker.print_report()

        # Close logger
        self.alert_logger.close()

    def shutdown(self):
        """Manual shutdown."""
        self._running = False
        self.alert_logger.close()


# ─── CLI ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Real-time streaming anomaly detection"
    )
    ap.add_argument("--model", default=None,
                    help="Path to trained model (auto-trains if omitted)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Anomaly score threshold")
    ap.add_argument("--rate", type=float, default=10,
                    help="Samples per second")
    ap.add_argument("--duration", type=float, default=30,
                    help="Seconds to run")
    ap.add_argument("--anomaly-ratio", type=float, default=0.05,
                    help="Fraction of anomalous traffic")
    ap.add_argument("--profile", default="default",
                    help="Traffic profile")
    ap.add_argument("--device", default="edge_device_01",
                    help="Device identifier")
    args = ap.parse_args()

    detector = RealtimeDetector(
        model_path=args.model,
        threshold=args.threshold,
    )

    detector.run(
        rate=args.rate,
        duration=args.duration,
        anomaly_ratio=args.anomaly_ratio,
        profile=args.profile,
        device_id=args.device,
    )
