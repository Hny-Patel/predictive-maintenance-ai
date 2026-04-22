# Contributing

Thanks for considering a contribution.

## Development setup

```bash
make setup          # installs Poetry env + pre-commit hooks
poetry shell
```

## Workflow

1. Open an issue describing the change.
2. Branch from `main`: `feat/<scope>-<short-desc>` or `fix/<scope>-<short-desc>`.
3. Keep commits atomic; use [Conventional Commits](https://www.conventionalcommits.org/).
4. Run locally before pushing:
   ```bash
   make lint        # ruff + black --check + mypy
   make test        # pytest with coverage gate (>=80%)
   ```
5. Open a PR using the template. CI must be green.

## Code style

- Python 3.11, type-hinted (mypy strict).
- Google-style docstrings on public functions.
- No `print` — use the project logger (`pdm.config.logging_config.get_logger`).
- No magic numbers — put them in `configs/*.yaml` or `pdm.config.constants`.

## Testing

- Unit tests in `tests/unit/` mirror the `src/pdm/` tree.
- Integration tests in `tests/integration/` may rely on docker services.
- Add a fixture for any new public function.

## Model changes

If you alter a production model, update [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and ensure `model-validation.yml` CI passes (no metric regressions).
