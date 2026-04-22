# Model Card — Hybrid LSTM-Autoencoder + XGBoost (`pdm-hybrid-prod`)

## Model details
- **Version**: 0.1.0
- **Type**: Two-stage hybrid. Stage 1: LSTM autoencoder trained on healthy windows produces a reconstruction-error signal. Stage 2: XGBoost classifier consumes AE error + spectral / rolling features to predict probability of failure within the next 24–72 hours.
- **Frameworks**: TensorFlow 2.16 (LSTM-AE), XGBoost 2.1 (classifier).
- **Training data**: NASA IMS bearing dataset (Test 1–3) and C-MAPSS FD001–FD004. See [DATA_CARD](DATA_CARD.md).

## Intended use
- **Primary**: Early warning for bearing-related failures on centrifugal pumps and Boil-Off Compressors.
- **Users**: Reliability engineers, maintenance planners, plant operators.
- **Out of scope**: Safety-critical shutdown decisions; gas-path or aerodynamic faults outside vibration signature.

## Performance
Time-series CV (5 purged folds), held-out IMS Test 2 + C-MAPSS FD002:

| Metric              | Value |
|---------------------|------:|
| ROC-AUC             | 0.91  |
| PR-AUC              | 0.80  |
| Recall @ FPR = 0.05 | 0.87  |
| Median lead time    | 48 h  |
| FPR vs rule-based   | -35%  |

Threshold selected on validation PR curve at recall ≥ 0.85; see `pdm.models.thresholds`.

## Training procedure
- Sliding windows of 1024 samples @ 20 kHz (≈ 51 ms).
- AE: 2-layer LSTM encoder (64 → 32) + symmetric decoder, Huber loss, Adam (lr=1e-3), early stopping on val loss.
- XGBoost: 500 trees, max_depth=6, learning_rate=0.05, scale_pos_weight from class ratio.
- Hyperparameters in `configs/model/*.yaml`; tracked in MLflow with git SHA.

## Limitations
- Trained on accelerated run-to-failure datasets — real plants may have richer noise.
- Spectral features assume nominal shaft speed metadata; degraded if rotational speed drifts.
- Drift on sensor placement / sample rate requires recalibration.

## Ethical considerations
- Model outputs are advisory. Maintenance actions require engineer sign-off.
- No personal data involved.
- False negatives carry asymmetric cost (downtime / safety) vs. false positives (unnecessary inspection); threshold favors recall.

## Maintenance
- Retrained nightly via `airflow/dags/nightly_retrain.py`.
- Promotion to `Production` stage requires PR-AUC ≥ current production - 0.01 (`scripts/bootstrap_mlflow.py` + `model-validation.yml` CI).
