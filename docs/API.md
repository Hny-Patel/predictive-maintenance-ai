# API Reference

Base URL: `http://localhost:8000` (compose) or behind nginx at `http://localhost/`.

OpenAPI 3.0 spec: [`openapi.yaml`](openapi.yaml). Swagger UI auto-served at `/docs`.

## Endpoints

### `GET /health`
Liveness probe. Always 200 if the process is alive.

### `GET /ready`
Readiness probe. Returns 503 until the model is loaded from MLflow registry.

### `POST /v1/predict`
Single-window failure probability.

Request:
```json
{
  "asset_id": "IMS_T2_B1",
  "timestamp": "2024-01-15T12:00:00Z",
  "window": {
    "vib_rms": [0.123, 0.131, ...],
    "vib_kurtosis": [3.1, 3.2, ...],
    "bearing_temp": [62.1, 62.3, ...],
    "shaft_speed_rpm": [2000, 2000, ...]
  }
}
```

Response (200):
```json
{
  "asset_id": "IMS_T2_B1",
  "model_version": "pdm-hybrid-prod:7",
  "failure_probability_24h": 0.18,
  "failure_probability_72h": 0.41,
  "anomaly_score": 0.87,
  "alert_level": "warning",
  "explanation": {
    "top_features": [
      {"name": "spectral_bpfo_band", "contribution": 0.31},
      {"name": "vib_kurtosis_rolling_60s", "contribution": 0.22}
    ]
  },
  "request_id": "ab12cd34"
}
```

### `POST /v1/predict/batch`
Score many windows in one call. Same payload nested under `windows: []`. Cap: 1000 windows per request.

### `GET /metrics`
Prometheus exposition format. Scraped by `deployment/prometheus/prometheus.yml`.

## Error format (RFC 7807)

```json
{
  "type": "https://pdm/errors/validation",
  "title": "Invalid request payload",
  "status": 400,
  "detail": "window.vib_rms must contain at least 1024 samples",
  "request_id": "ab12cd34"
}
```

## Headers
- `X-Request-ID` — echoed if provided, otherwise generated. Used for log correlation.
- `Content-Type: application/json` required on all POSTs.
