# IoT Edge Anomaly Detection

Lightweight anomaly detection framework for IoT network traffic, designed to run on resource-constrained edge gateways.

## Overview

This project implements and benchmarks multiple unsupervised anomaly detection models on IoT network flow data, with a focus on **edge-deployable** inference: small model footprint, low memory, and fast per-sample latency.

### Models Implemented
| Model | Type | Edge Suitability |
|-------|------|-------------------|
| **Isolation Forest** | Tree ensemble | ⭐ Best — fast, low memory |
| **Local Outlier Factor** | Distance-based | Good — detection-only |
| **One-Class SVM** | Kernel-based | Fair — heavier |
| **Shallow Autoencoder** | Neural (Keras/TFLite) | Good — quantizable |

## Dataset

This project is designed for the **UNSW Bot-IoT 2018** dataset (or compatible datasets like TON_IoT, IoT-23, UNSW-NB15).

### Download Instructions
1. Visit the [UNSW Bot-IoT Dataset Page](https://research.unsw.edu.au/projects/bot-iot-dataset)
2. Download the flow CSV files
3. Place them into `data/UNSW_botiot/` directory
4. A small sample is provided at `data/sample_small.csv` for fast iteration

> **Note:** These datasets are large (several GB). For development, use the included `sample_small.csv` or limit rows with `--nrows`.

## Quick Start

### 1. Setup Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Unix:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Preprocess Data
```bash
python src/preprocess.py --in data/sample_small.csv --out data/preprocessed/sample_proc.csv --nrows 2000
```

### 3. Train Model
```bash
python src/train.py --in data/preprocessed/sample_proc.csv --model iforest
```

### 4. Run Inference
```bash
python src/infer.py --model models/iforest.joblib --data data/preprocessed/sample_proc.csv
```

### 5. Evaluate
```bash
python src/evaluate.py --scores results/scores.npy --labels data/sample_small.csv
```

### 6. Resource Profiling (Docker Gateway Simulation)
```bash
docker build -t iot-edge -f docker/Dockerfile .
docker run --rm -it --memory=512m --cpus=0.5 -v $(pwd):/work -w /work iot-edge bash
# Inside container:
python src/infer.py --model models/iforest.joblib --data data/preprocessed/sample_proc.csv
```

## Streaming / Real-Time Framework

The streaming framework layers a **real-time detection pipeline** on top of the batch training system. It adds four modules that work together:

```
┌─────────────────────┐      ┌──────────────────────┐
│  IoT Traffic        │─────▶│  Real-Time Detector   │
│  Simulator          │      │  (per-sample scoring) │
│  (synthetic stream) │      └──────┬───────┬────────┘
└─────────────────────┘             │       │
                              ┌─────▼──┐ ┌──▼────────────┐
                              │ Alert  │ │ Edge Latency   │
                              │ Logger │ │ Tracker        │
                              │(.jsonl)│ │(P50/P95/P99)   │
                              └────────┘ └────────────────┘
```

### Quick Start — Streaming Mode

```bash
# Auto-trains a model and streams for 30 seconds:
python src/run_edge_demo.py --duration 30

# With a pre-trained model:
python src/run_edge_demo.py --model models/iforest.joblib --duration 60 --rate 20

# High anomaly rate for testing:
python src/run_edge_demo.py --anomaly-ratio 0.20 --rate 20 --duration 30

# Multi-device simulation (3 devices with different profiles):
python src/run_edge_demo.py --multi-device 3 --duration 60

# Auto-threshold mode (uses P95 of recent scores):
python src/run_edge_demo.py --auto-threshold 95 --duration 45
```

### Streaming Modules

| Module | Description |
|--------|-------------|
| `iot_traffic_simulator.py` | Generates synthetic IoT flows with configurable profiles and attack injection |
| `alert_logger.py` | Logs anomaly alerts in JSON Lines format with severity classification |
| `edge_latency.py` | Tracks per-sample latency with percentile stats and spike detection |
| `realtime_detector.py` | Core streaming engine tying simulator, model, logger, and latency tracker |
| `run_edge_demo.py` | CLI orchestrator for the full pipeline |

### Attack Types Simulated

- **burst** — sudden spike in packet count and bytes
- **exfiltration** — heavy outbound traffic, high source byte ratio
- **port_scan** — many tiny packets, very short duration
- **slowloris** — very long duration, minimal bytes

### Alert Output

Alerts are saved as JSON Lines in `results/alerts/alerts_*.jsonl`. Each record:
```json
{
  "timestamp": "2026-03-12T15:30:00.123456",
  "device_id": "edge_device_01",
  "anomaly_score": 0.8521,
  "threshold": 0.5000,
  "severity": "WARNING",
  "attack_type": "burst",
  "latency_ms": 1.234,
  "features": [...]
}
```

## Project Structure

```
iot-edge-ad/
├─ data/                        # raw/subset CSVs
├─ notebooks/                   # EDA / visualizations
├─ models/                      # saved models (.joblib / .h5 / .onnx)
├─ results/                     # CSV/plots from experiments
│  └─ alerts/                   # streaming alert logs (.jsonl)
├─ src/
│  ├─ __init__.py
│  ├─ download_dataset.py       # dataset download instructions
│  ├─ preprocess.py             # cleaning, filtering, scaling
│  ├─ features.py               # lightweight feature extraction
│  ├─ train.py                  # train models & save
│  ├─ autoencoder.py            # shallow autoencoder (optional)
│  ├─ infer.py                  # batch inference, anomaly scoring
│  ├─ evaluate.py               # compute metrics (ROC, PR, confusion)
│  ├─ resource_profiler.py      # measure latency, RAM, CPU
│  ├─ utils.py                  # helpers (save/load, logging)
│  ├─ iot_traffic_simulator.py  # streaming IoT traffic generator
│  ├─ alert_logger.py           # structured anomaly alert logging
│  ├─ edge_latency.py           # per-sample latency measurement
│  ├─ realtime_detector.py      # real-time detection engine
│  └─ run_edge_demo.py          # streaming pipeline orchestrator
├─ docker/
│  └─ Dockerfile                # emulate constrained gateway
├─ requirements.txt
├─ README.md
└─ experiments.md               # protocol & results table
```

## Reproducibility

For dissertation appendix, ensure you record:
- Dataset subset used (exact filenames)
- Package versions: `pip freeze > requirements.lock`
- Preprocessing choices and feature list
- Hyperparameters for each model
- `results/experiments.csv` with all runs
- Docker commands used for resource-constrained simulation

## License

Academic use — part of MSc dissertation project.
