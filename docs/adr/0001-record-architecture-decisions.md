# ADR 0001: Record architecture decisions

- **Status**: Accepted
- **Date**: 2025-01-10

## Context
Significant architectural choices need a durable, reviewable trail so future contributors understand *why* the system looks the way it does, not just *what* it does.

## Decision
We use lightweight Architecture Decision Records following Michael Nygard's template, stored in `docs/adr/NNNN-title.md`. Each PR that changes architecture must add or update an ADR.

## Consequences
- Decisions are discoverable and auditable.
- ADRs are immutable once Accepted; supersession is via a new ADR that references the old one.
