"""
sample_data.py — Balanced Dataset Generation
=============================================

Creates balanced training and test sets from UNSW Bot-IoT dataset.

Key insight: UNSW Bot-IoT has only 477 normal samples total (370 train + 107 test).
This script maximizes usable data within those constraints.

Output:
  - normal_train.csv: 370 normal samples (all available for training)
  - test_balanced.csv: 80% attack / 20% normal (using all 107 normal + ~428 attack)
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import get_logger, ensure_dirs

logger = get_logger(__name__)


def load_raw_data(train_path, test_path, nrows_train=None, nrows_test=None):
    """Load raw UNSW Bot-IoT datasets."""
    logger.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path, nrows=nrows_train)
    logger.info(f"  Loaded {len(train_df)} training rows")

    logger.info(f"Loading test data from {test_path}")
    test_df = pd.read_csv(test_path, nrows=nrows_test)
    logger.info(f"  Loaded {len(test_df)} test rows")

    return train_df, test_df


def extract_normal_samples(df, label_col='attack', normal_value=0):
    """Extract normal (label=0) samples from dataframe."""
    normal_mask = df[label_col] == normal_value
    normal_df = df[normal_mask].copy()
    logger.info(f"  Extracted {len(normal_df)} normal samples")
    return normal_df


def extract_attack_samples(df, label_col='attack', attack_value=1):
    """Extract attack (label=1) samples from dataframe."""
    attack_mask = df[label_col] == attack_value
    attack_df = df[attack_mask].copy()
    logger.info(f"  Extracted {len(attack_df)} attack samples")
    return attack_df


def create_balanced_test_set(normal_df, attack_df, normal_ratio=0.2, random_state=42):
    """
    Create balanced test set with specified normal/attack ratio.
    
    Uses ALL available normal samples, then subsamples attacks to achieve ratio.
    """
    n_normal = len(normal_df)
    # Calculate required attacks for desired ratio
    # normal_ratio = n_normal / (n_normal + n_attack)
    # n_attack = n_normal * (1 - normal_ratio) / normal_ratio
    n_attack = int(n_normal * (1 - normal_ratio) / normal_ratio)
    
    logger.info(f"Creating balanced test set: {n_normal} normal + {n_attack} attack")
    
    if len(attack_df) <= n_attack:
        logger.warning(f"  Using all {len(attack_df)} attacks (less than target)")
        test_attacks = attack_df
    else:
        np.random.seed(random_state)
        idx = np.random.choice(len(attack_df), n_attack, replace=False)
        test_attacks = attack_df.iloc[idx].copy()
    
    test_df = pd.concat([normal_df, test_attacks], ignore_index=True)
    test_df = test_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    logger.info(f"  Final test set: {len(test_df)} samples ({len(normal_df)/len(test_df)*100:.1f}% normal)")
    return test_df


def save_dataset(df, path, description):
    """Save dataframe to CSV."""
    ensure_dirs(os.path.dirname(path) or ".")
    df.to_csv(path, index=False)
    logger.info(f"Saved {description}: {path} ({len(df)} rows)")


def main():
    parser = argparse.ArgumentParser(description="Generate balanced datasets from UNSW Bot-IoT")
    parser.add_argument("--train", default="data/UNSW_2018_IoT_Botnet_Final_10_best_Training.csv",
                       help="Path to training CSV")
    parser.add_argument("--test", default="data/UNSW_2018_IoT_Botnet_Final_10_best_Testing.csv",
                       help="Path to test CSV")
    parser.add_argument("--normal-train-out", default="data/normal_train.csv",
                       help="Output path for normal training samples")
    parser.add_argument("--test-balanced-out", default="data/test_balanced.csv",
                       help="Output path for balanced test set")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                       help="Normal sample ratio in test set (default: 0.2 = 20%% normal)")
    args = parser.parse_args()

    print("="*60)
    print("  Balanced Dataset Generator for UNSW Bot-IoT")
    print("="*60)

    # Load data
    train_df, test_df = load_raw_data(args.train, args.test)

    # Analyze class distribution
    print("\n[Original Dataset Distribution]")
    print(f"  Training: {len(train_df)} total ({train_df['attack'].value_counts().to_dict()})")
    print(f"  Test:     {len(test_df)} total ({test_df['attack'].value_counts().to_dict()})")

    # Extract normal from training (for training)
    train_normal = extract_normal_samples(train_df, label_col='attack')
    
    # Extract normal + attacks from test (for balanced test set)
    test_normal = extract_normal_samples(test_df, label_col='attack')
    test_attacks = extract_attack_samples(test_df, label_col='attack')

    # Combine all normal for potential use
    all_normal = pd.concat([train_normal, test_normal], ignore_index=True)
    print(f"\n[Normal Samples Available]")
    print(f"  Training normal: {len(train_normal)}")
    print(f"  Test normal:     {len(test_normal)}")
    print(f"  Total normal:    {len(all_normal)}")

    # Save normal training data (use all 370 for training)
    save_dataset(train_normal, args.normal_train_out, "normal training samples")
    
    # Create and save balanced test set
    test_balanced = create_balanced_test_set(
        test_normal, test_attacks, 
        normal_ratio=args.test_ratio
    )
    save_dataset(test_balanced, args.test_balanced_out, "balanced test set")

    # Summary
    print("\n" + "="*60)
    print("  Output Summary")
    print("="*60)
    print(f"  {args.normal_train_out}:     {len(train_normal)} normal samples (for training)")
    print(f"  {args.test_balanced_out}: {len(test_balanced)} samples")
    print(f"    - Normal: {len(test_normal)} ({len(test_normal)/len(test_balanced)*100:.1f}%)")
    print(f"    - Attack: {len(test_balanced) - len(test_normal)} ({(len(test_balanced) - len(test_normal))/len(test_balanced)*100:.1f}%)")
    print("="*60)

    # Save label files alongside for evaluation
    normal_label_path = args.normal_train_out.replace(".csv", "_labels.csv")
    pd.DataFrame({'label': [0]*len(train_normal)}).to_csv(normal_label_path, index=False)
    logger.info(f"Saved labels to {normal_label_path}")
    
    test_label_path = args.test_balanced_out.replace(".csv", "_labels.csv")
    test_labels = test_balanced[['attack']].copy()
    test_labels.columns = ['label']
    test_labels.to_csv(test_label_path, index=False)
    logger.info(f"Saved labels to {test_label_path}")

    print("\nNote: UNSW Bot-IoT has limited normal traffic (477 total).")
    print("For research papers, document this dataset limitation.")


if __name__ == "__main__":
    main()
