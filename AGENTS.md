# Repository Guidelines

## Project Structure & Module Organization
- Source: place Python modules under `src/hebbie/` (package root `hebbie`).
- Tests: keep unit tests in `tests/` mirroring the `src/` layout.
- Experiments & notebooks: use `experiments/` and `notebooks/` for exploratory work.
- Data & artifacts: store small sample data in `data/` and generated outputs in `outputs/` (git-ignore large files).
- Docs & assets: add longer docs to `docs/` and images to `assets/`.

Example:
```
src/hebbie/
  __init__.py
  learning/
    hebbian.py
tests/learning/
  test_hebbian.py
```

## Build, Test, and Development Commands
- Setup env: `python -m venv .venv && source .venv/bin/activate`.
- Install dev deps (if `pyproject.toml` present): `pip install -e .[dev]`.
- Run tests: `pytest -q` (from repo root).
- Lint & format: `ruff format . && ruff check .`.
- Optional Make targets: if a `Makefile` exists, prefer `make install`, `make test`, `make lint` wrappers.

## Coding Style & Naming Conventions
- Python, PEP 8, 4-space indentation; prefer type hints and docstrings.
- Names: modules `snake_case.py`, classes `PascalCase`, functions/vars `snake_case`, constants `UPPER_SNAKE`.
- Imports: absolute within `hebbie`; avoid wildcard imports.
- Public API: define in `src/hebbie/__init__.py` and keep stable names.

## Testing Guidelines
- Framework: `pytest` with `pytest-cov` if available.
- Structure: mirror `src/` in `tests/`; name files `test_*.py`.
- Coverage: target ≥80% for touched code; add edge-case tests.
- Run locally: `pytest -q`; with coverage: `pytest --cov=hebbie --cov-report=term-missing`.

## Commit & Pull Request Guidelines
- Commits: concise, imperative subject line; include rationale in body.
- Convention: prefer Conventional Commits (e.g., `feat:`, `fix:`, `docs:`) for clarity and changelogs.
- PRs: include purpose, summary of changes, how to test, and any screenshots/plots; link issues.
- Keep PRs focused; add/update tests and docs with the change.

## Security & Configuration Tips
- Never commit secrets or large datasets; use `.env` and provide `.env.example`.
- Respect `.gitignore`; store heavyweight artifacts externally.
- Pin dependencies in `pyproject.toml`/`requirements.txt` and review updates.
