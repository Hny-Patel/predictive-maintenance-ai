# On-Call Runbook

Audience: engineer paged for the Predictive Maintenance service.

## Health checklist (first 5 minutes)

```bash
curl -fsS http://api/health      # process alive?
curl -fsS http://api/ready       # model loaded?
curl -fsS http://api/metrics | head
```

Grafana → **API Health** dashboard. Look at:
- Request rate, p50/p95/p99 latency
- 5xx ratio (alert at > 1% over 5 min)
- Model load timestamp vs. now

## Common alerts

### `PDMHighLatencyP95`
- Symptom: p95 > 500 ms for 10 min.
- Likely causes: cold model, GC pressure, MLflow timeout.
- Action: `docker compose restart api` if cold; check `/metrics` for `pdm_model_load_seconds`.

### `PDMModelStale`
- Symptom: production model > 7 days old.
- Action: trigger `nightly_retrain` DAG manually in Airflow UI; investigate why scheduled run failed (Airflow → DAG → last run → logs).

### `PDMDriftDetected`
- Symptom: `pdm_feature_psi` > 0.2 for any feature for 1 h.
- Action: open the **Data Drift** Grafana dashboard, identify drifting tag, contact reliability engineer to confirm sensor health, then trigger retrain.

### `PDMHigh5xxRate`
- Symptom: > 1% 5xx for 5 min.
- Action: tail API logs (`docker compose logs -f api`); look for stack traces. If MLflow/registry errors, check `mlflow` container.

## Model rollback

```bash
docker compose exec api python -m pdm.storage.model_registry rollback \
    --name pdm-hybrid-prod --to-version <N>
docker compose restart api
```

## Escalation

L1 (you) → 30 min → L2 (ML platform) → 1 h → L3 (model owner).

Contacts in `deployment/grafana/dashboards/api_health.json` annotation block.
