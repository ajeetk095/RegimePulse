# BTC Risk Lab

[![CI](https://github.com/ajeetk095/BTC-Risk-Lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ajeetk095/BTC-Risk-Lab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A Streamlit dashboard that applies a fitted **GARCH(1,1)-t** volatility model and a **two-state
Markov-switching** regime model to daily market data, and reports a risk posture.

MScFE 610 Financial Econometrics · Group Work Project 2 · Group 8665.

> Educational project. It measures **risk**, not price direction, and is not financial advice.

## Quick start

Python **3.12** or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                 # http://localhost:8501
```

No API key is needed. If Yahoo Finance is unreachable the app falls back to its local cache, then
to the committed CSVs, then to a synthetic demo path, and says which one it is showing.

## Pages

| Page | What it does |
|---|---|
| Dashboard (`app.py`) | Latest price, forecast volatility, regime score, VaR, risk posture |
| Simulator | Re-estimate on a recent window, apply a shock, Monte-Carlo the horizon |
| Market data | Source status, optional providers, headlines, raw bars |
| Model lab | Unit roots, cointegration/ECM/VAR, regimes, VIF/PCA/ridge, feature extraction |
| About the Developer | Quant-finance profile, availability, direct contact and hiring links |
| About | Equations, parameters, limitations |
| Research & Methodology | Project goal and brief, modelling choices, report and submitted notebook downloads |

Each page has an assistant. With an OpenRouter or NVIDIA NIM key it calls that model; otherwise a
built-in rule-based explainer answers from the numbers on the page.

## Configuration (optional)

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Fill in only what you have. See [docs/CONFIGURATION.md](docs/CONFIGURATION.md).

## Deploy

Push to GitHub, then create a Streamlit Community Cloud app with main file `app.py` and Python 3.12.
Step-by-step: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## The model

Estimated on 1,884 daily BTC-USD percent returns, 2020-01-02 to 2025-02-27.

| Parameter | Value |
|---|---|
| mu | 0.0962 |
| omega | 0.1507 |
| alpha | 0.0658 |
| beta | 0.9342 |
| nu | 3.10 |
| Calm / turbulent sigma (%/day) | 1.65 / 5.09 |

Persistence alpha + beta is 1.000, on the optimiser bound: treat long-horizon forecasts as indicative.
Details: [docs/MODEL.md](docs/MODEL.md), [docs/VALIDATION.md](docs/VALIDATION.md) and
[docs/RESEARCH.md](docs/RESEARCH.md) (coursework analyses and how they reproduce).

## Development

```bash
pip install -r requirements-dev.txt
make lint test     # or: ruff check . && python -m pytest -q
make coverage      # tests with a coverage report
make audit         # known vulnerabilities in the pinned packages
make doctor        # environment, data, model and secrets check
make all           # metrics, figures, PDF report and infographic
make train         # re-estimate and compare with the shipped parameters
make refresh       # re-download the data CSVs
```

## Layout

```
app.py       dashboard            core/       config, theme, model, research, data, signals,
pages/       six app pages                   chat, mail, limits, ui
assets/      submitted report, brief, notebook, profile image
report/      generated outputs    docs/      model, research, validation, configuration, deployment
notebooks/   submitted coursework .github/   CI, Dependabot, templates
tests/       pytest suite         scripts/   doctor, refresh, train, validate, figures, report, poster
model/       model.pkl             data/      price CSVs and cache
```

## Author

**Ajeet Kumar**: [Email](mailto:ajeetk095@gmail.com) · [LinkedIn](https://www.linkedin.com/in/ajeetk095) · [GitHub](https://github.com/ajeetk095)
Coursework team: Kow Kai Sheng, Ajeet Kumar, Faith Nyaboe Momanyi.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Data

Prices come from Yahoo Finance through `yfinance`. The committed CSV files are snapshots for
reproducibility and offline use; the data remains subject to the provider's terms, and the MIT
licence covers the code, not that data.

## Licence

MIT, see [LICENSE](LICENSE).
