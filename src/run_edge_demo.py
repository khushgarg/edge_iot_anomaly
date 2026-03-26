"""
run_edge_demo.py — Full Streaming Pipeline Orchestrator
=======================================================

Single entry-point script that launches the complete edge anomaly
detection streaming pipeline:

    1. Loads (or auto-trains) a detection model
    2. Starts the IoT traffic simulator
    3. Runs real-time detection with alert logging
    4. Measures and reports edge latency
    5. Prints a comprehensive summary on exit

Usage
-----
    # With an existing model:
    python src/run_edge_demo.py --model models/iforest.joblib --duration 60

    # Auto-train and run:
    python src/run_edge_demo.py --duration 30 --rate 20 --anomaly-ratio 0.10

    # Multi-device simulation:
    python src/run_edge_demo.py --multi-device 3 --duration 45
"""

import os
import sys
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils import get_logger, ensure_dirs
from realtime_detector import RealtimeDetector
from iot_traffic_simulator import PROFILES

logger = get_logger(__name__)


def print_banner():
    """Print startup banner."""
    print("""
    +===========================================================+
    |                                                           |
    |     EDGE IoT ANOMALY DETECTION                            |
    |     Streaming Framework                                   |
    |                                                           |
    +===========================================================+
    """)


def run_single_device(args):
    """Run the pipeline with a single simulated device."""
    detector = RealtimeDetector(
        model_path=args.model,
        threshold=args.threshold,
        auto_threshold_percentile=args.auto_threshold,
    )

    results = detector.run(
        rate=args.rate,
        duration=args.duration,
        anomaly_ratio=args.anomaly_ratio,
        profile=args.profile,
        device_id=args.device,
        seed=args.seed,
        verbose=not args.quiet,
    )

    return results


def run_multi_device(args):
    """
    Run the pipeline sequentially for multiple simulated devices,
    each with a different profile.
    """
    profiles = list(PROFILES.keys())
    n_devices = args.multi_device
    all_results = []

    per_device_duration = (args.duration or 30) / n_devices

    for i in range(n_devices):
        profile = profiles[i % len(profiles)]
        device_id = f"device_{i+1:02d}_{profile}"

        print(f"\n{'-'*65}")
        print(f"  Device {i+1}/{n_devices}: {device_id}")
        print(f"  Profile: {profile} | Duration: {per_device_duration:.0f}s")
        print(f"{'-'*65}")

        detector = RealtimeDetector(
            model_path=args.model,
            threshold=args.threshold,
            auto_threshold_percentile=args.auto_threshold,
        )

        results = detector.run(
            rate=args.rate,
            duration=per_device_duration,
            anomaly_ratio=args.anomaly_ratio,
            profile=profile,
            device_id=device_id,
            seed=(args.seed + i) if args.seed else None,
            verbose=not args.quiet,
        )

        results["device_id"] = device_id
        results["profile"] = profile
        all_results.append(results)

    # ─── Multi-device summary ─────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  MULTI-DEVICE SUMMARY ({n_devices} devices)")
    print(f"{'='*65}")

    total_processed = sum(r["processed"] for r in all_results)
    total_alerts = sum(r["alerts"] for r in all_results)
    total_tp = sum(r["true_positives"] for r in all_results)

    print(f"  Total samples    : {total_processed}")
    print(f"  Total alerts     : {total_alerts}")
    print(f"  Total TP         : {total_tp}")
    print(f"  Overall alert %  : {total_alerts/max(total_processed,1)*100:.1f}%")

    for r in all_results:
        lat = r["latency_stats"]
        print(f"\n  {r['device_id']}:")
        print(f"    Samples: {r['processed']}  "
              f"Alerts: {r['alerts']}  "
              f"P50: {lat.get('p50_ms', 0):.2f}ms  "
              f"P99: {lat.get('p99_ms', 0):.2f}ms")

    print(f"{'='*65}")

    return all_results


def save_run_report(results, output_dir="results"):
    """Save the run results to a JSON report file."""
    ensure_dirs(output_dir)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"edge_demo_report_{ts}.json")

    # Make serializable
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    report = make_serializable(results)

    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\n  Report saved to: {path}")
    return path


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Edge IoT Anomaly Detection — Streaming Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test (auto-trains model, 15s stream):
  python src/run_edge_demo.py --duration 15

  # With pre-trained model:
  python src/run_edge_demo.py --model models/iforest.joblib --duration 60

  # High anomaly rate for testing:
  python src/run_edge_demo.py --anomaly-ratio 0.20 --rate 20 --duration 30

  # Multi-device simulation:
  python src/run_edge_demo.py --multi-device 3 --duration 60

  # Auto-threshold mode:
  python src/run_edge_demo.py --auto-threshold 95 --duration 45
        """
    )

    ap.add_argument("--model", default=None,
                    help="Path to trained model. Auto-trains IsolationForest "
                         "if omitted or file not found.")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Anomaly score threshold (default: 0.5)")
    ap.add_argument("--auto-threshold", type=float, default=None,
                    help="Auto-adjust threshold to this percentile "
                         "(e.g. 95 for P95)")
    ap.add_argument("--rate", type=float, default=10,
                    help="Samples per second (default: 10)")
    ap.add_argument("--duration", type=float, default=30,
                    help="Total seconds to run (default: 30)")
    ap.add_argument("--anomaly-ratio", type=float, default=0.05,
                    help="Fraction of anomalous traffic (default: 0.05)")
    ap.add_argument("--profile", default="default",
                    choices=list(PROFILES.keys()),
                    help="Traffic profile (default: default)")
    ap.add_argument("--device", default="edge_device_01",
                    help="Device identifier")
    ap.add_argument("--multi-device", type=int, default=None,
                    help="Run N devices sequentially with varied profiles")
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed for reproducibility")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress per-sample output")
    ap.add_argument("--no-report", action="store_true",
                    help="Don't save JSON report")

    args = ap.parse_args()

    print_banner()

    # Run
    if args.multi_device and args.multi_device > 1:
        results = run_multi_device(args)
    else:
        results = run_single_device(args)

    # Save report
    if not args.no_report:
        save_run_report(results)


if __name__ == "__main__":
    main()
