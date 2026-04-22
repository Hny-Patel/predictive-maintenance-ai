# ADR 0005: PI Historian abstraction with replay implementation

- **Status**: Accepted
- **Date**: 2025-01-14

## Context
The target deployment reads from AVEVA PI via PI Web API. Public NASA datasets are the only realistic data we can ship in the repo.

## Decision
Define an abstract `PIHistorianClient` (`pdm.data.ingestion.pi_historian_client`) with `get_recorded(tag, start, end) -> DataFrame`. Provide:
- `ReplayPIClient` — reads from local Parquet exports of NASA IMS / C-MAPSS (default).
- `PIWebAPIClient` — stub hitting `/piwebapi/streams/{webId}/recorded` with bearer auth (production swap).

Selection via `PI_HISTORIAN_BACKEND` env var.

## Consequences
- Codebase is honest about its data while remaining production-shaped.
- Swapping backends in real deployments requires only env + credentials.
- Ingestion tests can run on tiny replay slices without network.
