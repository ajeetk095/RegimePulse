# Contributing

## Set up

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pre-commit install                   # optional: lint on every commit
```

## Workflow

1. Create a branch from `main`.
2. Make the change and add a test for it.
3. Run `make lint test` (or `ruff check .` and `python -m pytest -q`).
4. Open a pull request and wait for CI to pass.

## Rules

- Secrets live in `.streamlit/secrets.toml` or environment variables, never in the code.
- Data and provider functions report failures in their return value; they do not raise into a page.
- State the data source wherever a number is shown.
- Any feature used for prediction must use only information available before the day it predicts.
- If a change moves the fitted parameters, explain why and update `docs/MODEL.md`.
- Dependencies stay pinned in `requirements.txt`. Test an upgrade before merging it.
