# Experiment Protocol & Results

## Experiment Protocol

### Objective
Evaluate unsupervised anomaly detection models on IoT network flow data, comparing **detection accuracy** vs. **resource consumption** to identify the best model for edge gateway deployment.

### Variables
- **Independent:** Model type, feature set size, resource constraints (memory/CPU)
- **Dependent:** ROC AUC, Avg Precision, F1, FPR, model size, inference latency, peak RAM, CPU%

### Procedure
1. Preprocess dataset with `src/preprocess.py`
2. Extract features with `src/features.py`
3. Train each model with `src/train.py`
4. Run inference with `src/infer.py` and collect scores
5. Evaluate with `src/evaluate.py`
6. Profile resources with `src/resource_profiler.py`
7. Repeat under Docker resource constraints

---

## Results Table

| Model | Feature Count | ROC AUC | Avg Precision | F1 (Optimal) | Recall (Optimal) | Precision (Optimal) | Model Size (KB) | Per-Sample Inf (ms) | Peak RAM (MB) | Notes |
|-------|---------------|---------|---------------|--------------|------------------|---------------------|-----------------|---------------------|---------------|-------|
| IsolationForest | 19 | 0.766 | 0.881 | **0.90** | **0.90** | **0.90** | 147.2 | 0.031 | 142.0 | **Best for edge** |
| LOF | 19 | 0.036 | 0.604 | 0.89 | 1.00 | 0.80 | 71.8 | 0.062 | 138.8 | Baseline only |
| OneClassSVM | — | — | — | — | — | — | — | — | — | comparison (not run) |
| Autoencoder (Keras) | — | — | — | — | — | — | — | — | — | optional |
| Autoencoder (TFLite int8) | — | — | — | — | — | — | — | — | — | quantized |

---

## Experiment Log

### Exp 1: Baseline Isolation Forest (Fixed)
- **Date:** 2026-03-14
- **Dataset:** UNSW Bot-IoT (370 normal train, 535 balanced test at 80% attack)
- **Features:** 19 numeric features (full set after preprocessing)
- **Hyperparams:** `n_estimators=50, max_samples=auto, contamination='auto'`
- **Results:** 
  - ROC AUC: 0.766
  - Avg Precision: 0.881
  - **Optimal F1: 0.90** (threshold=-0.023)
  - Recall: 0.90, Precision: 0.90
  - Latency: 0.031 ms/sample
  - Peak RAM: 142.0 MB
  - Model Size: 147.2 KB

### Exp 2: LOF Baseline
- **Date:** 2026-03-14
- **Dataset:** Same as Exp 1
- **Features:** 19 numeric features
- **Hyperparams:** `n_neighbors=20, contamination='auto'`
- **Results:** 
  - ROC AUC: 0.036 (poor - worse than random)
  - Avg Precision: 0.604
  - Optimal F1: 0.89 (but predicts all as attack)
  - Latency: 0.062 ms/sample
  - Model Size: 71.8 KB

### Exp 3: One-Class SVM
- **Date:** (not run)
- **Dataset:** 
- **Features:** 
- **Hyperparams:** `kernel=rbf, nu=0.01`
- **Results:** 

### Exp 4: Shallow Autoencoder
- **Date:** (not run)
- **Dataset:** 
- **Features:** 
- **Hyperparams:** `latent_dim=8, epochs=50`
- **Results:** 

### Exp 5: Feature Selection Ablation
- **Date:** (not run)
- **Variants:** Full features vs SelectKBest(k=8) vs PCA(n=0.95)
- **Results:** 

### Exp 6: Gateway Simulation (Docker)
- **Date:** (not run)
- **Constraints:** `--memory=512m --cpus=0.5`
- **Results:** 

---

## Results CSV
All detailed results are stored in `results/experiments.csv` with columns:
```
model,featureset,train_time,roc_auc,avg_precision,f1,fpr,model_size_bytes,mem_rss_bytes,elapsed_seconds_per_batch,notes
```
