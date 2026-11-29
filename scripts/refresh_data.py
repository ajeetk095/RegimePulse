"""Refresh the committed data CSVs from Yahoo Finance.

Run:  python scripts/refresh_data.py                  # the window in data/metadata.csv
      python scripts/refresh_data.py --end 2026-01-01 # extend the window (end is exclusive)
A ticker that fails keeps its old CSV; the script then exits with status 1.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TICKERS = ["BTC-USD", "ETH-USD", "GOOGL", "GOOG"]
DEFAULTS = {"start": "2020-01-01", "end": "2025-02-28"}


def window() -> dict:
    try:
        meta = pd.read_csv(DATA / "metadata.csv").set_index("key")["value"]
        return {k: str(meta.get(k, v)) for k, v in DEFAULTS.items()}
    except (OSError, KeyError, ValueError):
        return dict(DEFAULTS)


def download(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError("no data returned")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()][["Open", "High", "Low", "Close", "Volume"]]
    df = df.astype(float).dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df.sort_index()


def main(argv=None) -> int:
    saved = window()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default=saved["start"])
    ap.add_argument("--end", default=saved["end"])
    args = ap.parse_args(argv)
    DATA.mkdir(exist_ok=True)
    failed = []
    for ticker in TICKERS:
        try:
            df = download(ticker, args.start, args.end)
            path = DATA / f"{ticker.replace('-', '_')}.csv"
            df.to_csv(path)
            print(f"OK   {ticker:8s} {len(df):5d} rows -> {path.name}")
        except Exception as exc:
            failed.append(ticker)
            print(f"FAIL {ticker}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if failed:
        return 1
    pd.DataFrame({"key": ["start", "end", "source", "auto_adjust"],
                  "value": [args.start, args.end, "Yahoo Finance via yfinance", "False"]}
                 ).to_csv(DATA / "metadata.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
