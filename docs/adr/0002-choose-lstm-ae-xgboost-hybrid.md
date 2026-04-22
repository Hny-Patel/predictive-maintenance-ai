# ADR 0002: Use an LSTM autoencoder + XGBoost hybrid as the production model

- **Status**: Accepted
- **Date**: 2025-01-12

## Context
We evaluated four candidates on NASA IMS Test 2 (held-out): rule-based threshold, Random Forest, XGBoost, and an LSTM Autoencoder. The unsupervised AE generalizes well to unseen failure modes but has a higher false-positive rate. The supervised XGBoost has tighter precision but cannot flag novel anomalies.

## Decision
Productionize a **hybrid**: the LSTM-AE produces a per-window reconstruction error that is concatenated with hand-crafted spectral / rolling features and fed into an XGBoost classifier. Training is two-stage: AE on healthy windows only, then XGBoost on the full labeled set.

## Consequences
- Best on every held-out metric (ROC-AUC 0.91, PR-AUC 0.80, recall@FPR=0.05 0.87).
- Two artifacts to ship and version (TF SavedModel + XGBoost JSON). Mitigated by registering both under a single MLflow `pdm-hybrid-prod` model with custom `pyfunc`.
- Inference latency increased from ~12 ms (XGBoost only) to ~38 ms (hybrid); within SLA (<100 ms p95).
