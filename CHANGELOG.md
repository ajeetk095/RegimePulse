# Changelog

## 3.1.0

### Added
- Model lab: integration order, Engle-Granger cointegration, error-correction model, VAR
  diagnostics, PCA and multicollinearity remedies, and the four extracted features with CSV download.
- `core/research.py`, with tests that reproduce the submitted notebook's printed results.
- Rate limits for hosted AI replies and contact messages; input length limits.
- Caching of provider test calls (one hour) and headlines (ten minutes); server-side log lines
  for fallbacks and failures.
- GitHub files: Dependabot, issue and pull-request templates, code owners, contributing and
  security guides, pre-commit, editorconfig, dev container.
- CI: lint, coverage, a boot test from runtime requirements, dependency audit, container start test.
- The submitted coursework notebook, in `notebooks/`.

### Changed
- Visitors no longer see exception messages or tracebacks (`showErrorDetails = "none"`).
- Deployment guide rewritten.
- The sidebar starts collapsed on phones so it no longer covers the page.

### Fixed
- A provider reply that quoted the API key (Alpha Vantage rate-limit notice) could be shown on screen.

## 3.0.0

### Structure
- Reorganised into `core/`, `pages/`, `scripts/`, `tests/` and `docs/`.

### Fixed
- Contact page did not compile.
- Model lab called a function that did not exist.
- Regime re-estimation always failed with `KeyError: 'p[0->1]'`.
- Offline assistant answered "n/a" on real pages.
- Short quote downloads overwrote the longer price cache; one-month requests for equities were
  rejected as too short.
- Simulated returns could fall below -100%; horizon VaR summed returns instead of compounding them.
- "normal" innovations in the Simulator were simulated as Student-t.
- Term structure ignored the instant shock.
- OilPriceAPI was first called without authentication; the EIA "Brent" request asked for the WTI series.
- Provider error messages could display API keys.
- Contact page showed stored visitor messages to everyone.
- Newlines in the contact subject could raise an unhandled error.
- Synthetic fallback data changed between restarts.
- Collapsed sidebar could not be reopened; primary buttons and the posture banner lost their colours.
- Smoke tests did not detect compile errors.
- `requires-python` raised to 3.12, which the pinned packages need.

## 2.1.0

Previous release (earlier repository layout): corrected the Student-t VaR scaling, volume outlier
handling and regime-model wording.
