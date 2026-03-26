"""
iot_traffic_simulator.py — Streaming IoT Traffic Generator
==========================================================

Generates synthetic IoT network traffic as a Python generator,
simulating real sensor/device streams for development and testing.

Normal traffic: sampled from configurable Gaussian distributions
                matching typical IoT flow feature ranges.

Anomaly injection: periodically injects attack patterns at a
                   configurable ratio (burst, exfiltration,
                   port_scan, slowloris).

Usage
-----
    from iot_traffic_simulator import generate_stream, SimulatedDevice

    # Simple generator
    for features, meta in generate_stream(rate=10, duration=30):
        print(meta["device_id"], features[:3])

    # Named device
    dev = SimulatedDevice("temp_sensor_01", profile="low_bandwidth")
    for features, meta in dev.stream(rate=5, duration=10):
        ...
"""

import time
import numpy as np

# ─── Feature schema ──────────────────────────────────────────────────
# These mirror the derived features produced by features.py after
# preprocessing: the model expects this exact ordering.

FEATURE_NAMES = [
    "tot_bytes",
    "tot_pkts",
    "duration",
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts",
    "bytes_per_pkt",
    "pkts_per_sec",
    "bytes_per_sec",
    "src_byte_ratio",
    "src_pkt_ratio",
]

NUM_FEATURES = len(FEATURE_NAMES)

# ─── Traffic profiles ────────────────────────────────────────────────
# Each profile defines (mean, std) for every feature.

PROFILES = {
    "default": {
        "tot_bytes":      (500,   200),
        "tot_pkts":       (5,     2),
        "duration":       (0.5,   0.3),
        "src_bytes":      (250,   100),
        "dst_bytes":      (250,   100),
        "src_pkts":       (3,     1),
        "dst_pkts":       (2,     1),
        "bytes_per_pkt":  (100,   40),
        "pkts_per_sec":   (10,    5),
        "bytes_per_sec":  (1000,  400),
        "src_byte_ratio": (0.5,   0.15),
        "src_pkt_ratio":  (0.5,   0.15),
    },
    "low_bandwidth": {
        "tot_bytes":      (120,   50),
        "tot_pkts":       (2,     1),
        "duration":       (1.0,   0.5),
        "src_bytes":      (60,    25),
        "dst_bytes":      (60,    25),
        "src_pkts":       (1,     0.5),
        "dst_pkts":       (1,     0.5),
        "bytes_per_pkt":  (60,    20),
        "pkts_per_sec":   (2,     1),
        "bytes_per_sec":  (120,   50),
        "src_byte_ratio": (0.5,   0.1),
        "src_pkt_ratio":  (0.5,   0.1),
    },
    "high_throughput": {
        "tot_bytes":      (5000,  2000),
        "tot_pkts":       (50,    20),
        "duration":       (0.2,   0.1),
        "src_bytes":      (2500,  1000),
        "dst_bytes":      (2500,  1000),
        "src_pkts":       (25,    10),
        "dst_pkts":       (25,    10),
        "bytes_per_pkt":  (100,   30),
        "pkts_per_sec":   (250,   100),
        "bytes_per_sec":  (25000, 10000),
        "src_byte_ratio": (0.5,   0.1),
        "src_pkt_ratio":  (0.5,   0.1),
    },
}


# ─── Attack patterns ─────────────────────────────────────────────────

ATTACK_TYPES = ["burst", "exfiltration", "port_scan", "slowloris"]


def _inject_anomaly(rng, base_sample, attack_type):
    """
    Modify a normal sample to simulate an attack pattern.

    Parameters
    ----------
    rng : np.random.Generator
    base_sample : np.ndarray — shape (NUM_FEATURES,)
    attack_type : str

    Returns
    -------
    np.ndarray — modified feature vector
    """
    sample = base_sample.copy()

    if attack_type == "burst":
        # Sudden spike in packet count and bytes
        sample[1] *= rng.uniform(15, 40)       # tot_pkts
        sample[0] *= rng.uniform(10, 30)       # tot_bytes
        sample[8] *= rng.uniform(20, 50)       # pkts_per_sec
        sample[9] *= rng.uniform(15, 40)       # bytes_per_sec

    elif attack_type == "exfiltration":
        # Heavy outbound traffic, high src_byte_ratio
        sample[3] *= rng.uniform(10, 25)       # src_bytes
        sample[0] = sample[3] + sample[4]      # tot_bytes = src + dst
        sample[10] = rng.uniform(0.90, 0.99)   # src_byte_ratio
        sample[9] *= rng.uniform(8, 20)        # bytes_per_sec

    elif attack_type == "port_scan":
        # Many tiny packets, very short duration
        sample[1] *= rng.uniform(20, 60)       # tot_pkts
        sample[0] = sample[1] * rng.uniform(40, 64)  # small pkts
        sample[2] = rng.uniform(0.001, 0.05)   # duration (very fast)
        sample[7] = rng.uniform(40, 64)        # bytes_per_pkt (small)
        sample[8] *= rng.uniform(50, 200)      # pkts_per_sec (very high)

    elif attack_type == "slowloris":
        # Very long duration, very few bytes
        sample[2] = rng.uniform(30, 120)       # duration (very long)
        sample[0] = rng.uniform(10, 50)        # tot_bytes (tiny)
        sample[1] = rng.uniform(1, 3)          # tot_pkts (minimal)
        sample[9] = sample[0] / (sample[2] + 1e-6)   # bytes_per_sec
        sample[8] = sample[1] / (sample[2] + 1e-6)   # pkts_per_sec

    return np.abs(sample)  # ensure non-negative


# ─── Core generator ──────────────────────────────────────────────────

def generate_stream(rate=10, duration=None, anomaly_ratio=0.05,
                    profile="default", device_id="sim_device_01",
                    seed=None):
    """
    Generate a stream of synthetic IoT network traffic samples.

    Parameters
    ----------
    rate : float
        Samples per second.
    duration : float or None
        Total seconds to stream. None = infinite (until KeyboardInterrupt).
    anomaly_ratio : float
        Fraction of samples that are anomalous (0.0 – 1.0).
    profile : str
        Traffic profile name (key in PROFILES dict).
    device_id : str
        Identifier for the simulated device.
    seed : int or None
        Random seed for reproducibility.

    Yields
    ------
    (features, metadata) : tuple
        features  — np.ndarray of shape (NUM_FEATURES,), dtype float32
        metadata  — dict with keys:
            device_id, timestamp, is_anomaly, attack_type, sample_index
    """
    rng = np.random.default_rng(seed)
    prof = PROFILES.get(profile, PROFILES["default"])

    means = np.array([prof[f][0] for f in FEATURE_NAMES], dtype=np.float32)
    stds  = np.array([prof[f][1] for f in FEATURE_NAMES], dtype=np.float32)

    interval = 1.0 / rate if rate > 0 else 0
    start_time = time.time()
    sample_idx = 0

    while True:
        # Check duration limit
        elapsed = time.time() - start_time
        if duration is not None and elapsed >= duration:
            break

        # Generate normal sample
        sample = rng.normal(means, stds).astype(np.float32)
        sample = np.abs(sample)  # clamp to non-negative

        # Decide if anomaly
        is_anomaly = rng.random() < anomaly_ratio
        attack_type = None

        if is_anomaly:
            attack_type = rng.choice(ATTACK_TYPES)
            sample = _inject_anomaly(rng, sample, attack_type)

        metadata = {
            "device_id":    device_id,
            "timestamp":    time.time(),
            "is_anomaly":   is_anomaly,
            "attack_type":  attack_type,
            "sample_index": sample_idx,
        }

        yield sample, metadata
        sample_idx += 1

        # Rate-limit
        if interval > 0:
            next_time = start_time + (sample_idx * interval)
            sleep_for = next_time - time.time()
            if sleep_for > 0:
                time.sleep(sleep_for)


# ─── SimulatedDevice class ────────────────────────────────────────────

class SimulatedDevice:
    """
    Wraps a named IoT device with its own traffic profile and jitter.

    Parameters
    ----------
    device_id : str — unique device name
    profile : str — traffic profile (default, low_bandwidth, high_throughput)
    jitter_ms : float — random delay jitter in milliseconds
    """

    def __init__(self, device_id, profile="default", jitter_ms=10.0):
        self.device_id = device_id
        self.profile = profile
        self.jitter_ms = jitter_ms

    def stream(self, rate=10, duration=None, anomaly_ratio=0.05, seed=None):
        """
        Generate traffic for this device with optional jitter.
        Same interface as generate_stream().
        """
        rng_jitter = np.random.default_rng(seed)

        for features, meta in generate_stream(
            rate=rate,
            duration=duration,
            anomaly_ratio=anomaly_ratio,
            profile=self.profile,
            device_id=self.device_id,
            seed=seed,
        ):
            # Add device-specific jitter
            if self.jitter_ms > 0:
                jitter_sec = rng_jitter.exponential(self.jitter_ms / 1000)
                time.sleep(jitter_sec)

            yield features, meta

    def __repr__(self):
        return (f"SimulatedDevice(id={self.device_id!r}, "
                f"profile={self.profile!r}, jitter={self.jitter_ms}ms)")


# ─── CLI for standalone testing ───────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Stream synthetic IoT traffic")
    ap.add_argument("--rate", type=float, default=10,
                    help="Samples per second")
    ap.add_argument("--duration", type=float, default=10,
                    help="Seconds to stream")
    ap.add_argument("--anomaly-ratio", type=float, default=0.05,
                    help="Fraction of anomalous samples")
    ap.add_argument("--profile", default="default",
                    choices=list(PROFILES.keys()),
                    help="Traffic profile")
    ap.add_argument("--device", default="cli_device_01",
                    help="Device identifier")
    args = ap.parse_args()

    print(f"Streaming IoT traffic: rate={args.rate}/s, "
          f"duration={args.duration}s, anomaly_ratio={args.anomaly_ratio}")
    print(f"Profile: {args.profile}, Device: {args.device}")
    print(f"Features: {FEATURE_NAMES}")
    print("-" * 70)

    count = 0
    anomaly_count = 0

    try:
        for features, meta in generate_stream(
            rate=args.rate,
            duration=args.duration,
            anomaly_ratio=args.anomaly_ratio,
            profile=args.profile,
            device_id=args.device,
        ):
            tag = ""
            if meta["is_anomaly"]:
                anomaly_count += 1
                tag = f"  ** ANOMALY [{meta['attack_type']}] **"
            count += 1

            if count <= 5 or meta["is_anomaly"] or count % 20 == 0:
                print(f"[{count:>5}] {meta['device_id']} | "
                      f"bytes={features[0]:.0f} pkts={features[1]:.0f} "
                      f"dur={features[2]:.3f}s{tag}")
    except KeyboardInterrupt:
        print("\n--- Interrupted ---")

    print(f"\nDone: {count} samples, {anomaly_count} anomalies "
          f"({anomaly_count/max(count,1)*100:.1f}%)")
