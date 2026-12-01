# RegimePulse

[![CI](https://github.com/ajeetk095/RegimePulse/actions/workflows/ci.yml/badge.svg)](https://github.com/ajeetk095/RegimePulse/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](LICENSE)](LICENSE)

**Read the regime. Measure the risk.** RegimePulse is a Streamlit dashboard applying a fitted **GARCH(1,1)-t** volatility model and a **two-state Markov-switching** regime model to daily market data, with VaR and Monte Carlo stress testing.

MScFE 610 Financial Econometrics · Group Work Project 2 · Group 8665.

> Educational project. It measures **risk**, not price direction, and is not financial advice.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Sidebar pages

1. app
2. Simulator
3. Market data
4. Model lab
5. Learn
6. Research and Methodology
7. About Developer

The app preserves its historical model while adding explicit live/cache/bundled/synthetic data labels.

## Author

**Ajeet Kumar**: [Email](mailto:ajeetk095@gmail.com) · [LinkedIn](https://www.linkedin.com/in/ajeetk095) · [GitHub](https://github.com/ajeetk095)

## Licence

MIT, see [LICENSE](LICENSE).
