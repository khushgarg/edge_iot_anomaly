"""
download_dataset.py — Dataset Download Helper
=============================================

This module provides download instructions and links for IoT network
traffic datasets used in this project.

Supported datasets:
  - UNSW Bot-IoT 2018 (recommended)
  - TON_IoT
  - IoT-23
  - UNSW-NB15

Due to their large size (several GB), datasets must be downloaded
manually and placed into the data/ directory.
"""

import os
import sys

DATASETS = {
    "botiot": {
        "name": "UNSW Bot-IoT 2018",
        "url": "https://research.unsw.edu.au/projects/bot-iot-dataset",
        "description": (
            "The Bot-IoT dataset was created by designing a realistic "
            "network environment in the Cyber Range Lab of UNSW Canberra. "
            "It includes legitimate and simulated IoT network traffic along "
            "with various types of botnet attacks."
        ),
        "files": [
            "UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv",
            "UNSW_2018_IoT_Botnet_Full5pc_1.csv",
            "UNSW_2018_IoT_Botnet_Full5pc_2.csv",
            "UNSW_2018_IoT_Botnet_Full5pc_3.csv",
            "UNSW_2018_IoT_Botnet_Full5pc_4.csv",
        ],
        "target_dir": "data/UNSW_botiot",
    },
    "toniot": {
        "name": "TON_IoT",
        "url": "https://research.unsw.edu.au/projects/toniot-datasets",
        "description": (
            "The TON_IoT dataset is a new generation IoT/IIoT dataset "
            "with network and operating system telemetry data."
        ),
        "files": [],
        "target_dir": "data/TON_IoT",
    },
    "iot23": {
        "name": "IoT-23",
        "url": "https://www.stratosphereips.org/datasets-iot23",
        "description": (
            "IoT-23 is a labeled dataset with malicious and benign IoT "
            "network traffic from Stratosphere Laboratory."
        ),
        "files": [],
        "target_dir": "data/IoT-23",
    },
    "unswnb15": {
        "name": "UNSW-NB15",
        "url": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
        "description": (
            "The raw network packets of the UNSW-NB15 dataset were created "
            "by the IXIA PerfectStorm tool to generate realistic modern "
            "normal and attack behaviours."
        ),
        "files": [],
        "target_dir": "data/UNSW_NB15",
    },
}


def print_instructions(dataset_key=None):
    """Print download instructions for one or all datasets."""
    datasets = (
        {dataset_key: DATASETS[dataset_key]}
        if dataset_key and dataset_key in DATASETS
        else DATASETS
    )

    print("=" * 70)
    print("  IoT Edge Anomaly Detection — Dataset Download Instructions")
    print("=" * 70)

    for key, ds in datasets.items():
        print(f"\n{'─' * 60}")
        print(f"  {ds['name']} ({key})")
        print(f"{'─' * 60}")
        print(f"  URL : {ds['url']}")
        print(f"  Info: {ds['description']}")
        print(f"  Target directory: {ds['target_dir']}/")
        if ds["files"]:
            print("  Expected files:")
            for f in ds["files"]:
                print(f"    • {f}")
        print()

    print("Instructions:")
    print("  1. Visit the URL above and download the CSV/flow files.")
    print("  2. Place the downloaded files into the target directory.")
    print("  3. Optionally, create a small sample for fast iteration:")
    print("       python -c \"import pandas as pd; "
          "df=pd.read_csv('data/UNSW_botiot/file.csv', nrows=5000); "
          "df.to_csv('data/sample_small.csv', index=False)\"")
    print()


def check_data_dir(target_dir):
    """Check if the target data directory exists and has files."""
    if not os.path.isdir(target_dir):
        print(f"[WARNING] Directory not found: {target_dir}")
        print(f"          Create it and place dataset files there.")
        return False
    files = os.listdir(target_dir)
    csv_files = [f for f in files if f.endswith(".csv")]
    if not csv_files:
        print(f"[WARNING] No CSV files found in {target_dir}")
        return False
    print(f"[OK] Found {len(csv_files)} CSV file(s) in {target_dir}:")
    for f in csv_files:
        size_mb = os.path.getsize(os.path.join(target_dir, f)) / (1024 * 1024)
        print(f"     • {f} ({size_mb:.1f} MB)")
    return True


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Print dataset download instructions and check data availability."
    )
    ap.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()),
        default=None,
        help="Show instructions for a specific dataset (default: all)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Check if dataset files exist locally",
    )
    args = ap.parse_args()

    print_instructions(args.dataset)

    if args.check:
        print("\n--- Data Availability Check ---")
        for key, ds in DATASETS.items():
            check_data_dir(ds["target_dir"])
