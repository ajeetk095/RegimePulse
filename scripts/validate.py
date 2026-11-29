"""Recompute every validation metric from the committed data -> report/assets/metrics.json.

Run:  python scripts/validate.py [--data data/BTC_USD.csv] [--out report/assets/metrics.json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import model  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "BTC_USD.csv"
DEFAULT_OUT = ROOT / "report" / "assets" / "metrics.json"
TRAIN_FRACTION = 0.70


def load_prices(path: pathlib.Path = DEFAULT_DATA) -> pd.Series:
    if not pathlib.Path(path).exists():
        raise SystemExit(f"{path} not found - run: python scripts/refresh_data.py")
    return pd.read_csv(path, index_col=0, parse_dates=True)["Close"].dropna().astype(float)


def var_series(returns: pd.Series, g: dict, conf: float, v0: float, normal: bool = False):
    """One-step-ahead VaR (positive loss, %) for every day, plus the conditional volatility."""
    var, _ = model.garch_filter(returns.values, g["mu"], g["omega"], g["alpha"], g["beta"], v0)
    sigma = np.sqrt(var)
    z = model.quantile_z(1 - conf, None if normal else g.get("nu"), "normal" if normal else "t")
    return (pd.Series(-(g["mu"] + z * sigma), index=returns.index),
            pd.Series(sigma, index=returns.index))


def _loglik(zeros: int, ones: int, p: float) -> float:
    out = 0.0
    if zeros:
        out += zeros * np.log(max(1 - p, 1e-12))
    if ones:
        out += ones * np.log(max(p, 1e-12))
    return out


def kupiec(hits, p: float) -> float:
    """p-value of the unconditional coverage likelihood-ratio test."""
    hits = np.asarray(hits, int)
    n, x = len(hits), int(hits.sum())
    lr = -2 * (_loglik(n - x, x, p) - _loglik(n - x, x, x / n))
    return float(chi2.sf(max(lr, 0.0), 1))


def christoffersen(hits) -> float:
    """p-value of the independence test (do violations cluster?)."""
    h = np.asarray(hits, int)
    n = np.zeros((2, 2), int)
    for a, b in zip(h[:-1], h[1:], strict=True):
        n[a, b] += 1
    pi = n[:, 1].sum() / max(n.sum(), 1)
    p01 = n[0, 1] / max(n[0].sum(), 1)
    p11 = n[1, 1] / max(n[1].sum(), 1)
    null = _loglik(n[:, 0].sum(), n[:, 1].sum(), pi)
    alt = _loglik(n[0, 0], n[0, 1], p01) + _loglik(n[1, 0], n[1, 1], p11)
    return float(chi2.sf(max(-2 * (null - alt), 0.0), 1))


def backtest(returns: pd.Series, g: dict, v0: float, start: int = 1) -> list[dict]:
    rows = []
    for dist, normal in (("Student-t", False), ("normal", True)):
        for conf in (0.95, 0.99):
            var, _ = var_series(returns, g, conf, v0, normal)
            hits = (returns.iloc[start:] < -var.iloc[start:]).astype(int)
            rows.append({"distribution": dist, "confidence": conf, "n": int(len(hits)),
                         "violations": int(hits.sum()), "expected": round(len(hits) * (1 - conf), 1),
                         "rate_pct": float(100 * hits.mean()),
                         "kupiec_p": kupiec(hits, 1 - conf), "christoffersen_p": christoffersen(hits)})
    return rows


def unit_roots(series: dict) -> list[dict]:
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = []
    for name, s in series.items():
        s = s.dropna()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf, kp = adfuller(s, autolag="AIC"), kpss(s, regression="c", nlags="auto")
        rows.append({"series": name, "adf_stat": float(adf[0]), "adf_p": float(adf[1]),
                     "kpss_stat": float(kp[0]), "kpss_p": float(kp[1])})
    return rows


def compute(prices: pd.Series) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = model.to_percent_returns(prices)
    if len(r) < 500:
        raise SystemExit("Need at least 500 returns for the validation run.")
    v0 = float(r.var())

    g_t, g_n = model.refit_garch(r, "t"), model.refit_garch(r, "normal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mk = model.refit_markov(r)

    var, nxt = model.garch_filter(r.values, g_t["mu"], g_t["omega"], g_t["alpha"], g_t["beta"], v0)
    z = pd.Series((r.values - g_t["mu"]) / np.sqrt(var), index=r.index)
    lb = {name: float(acorr_ljungbox(s, lags=[10])["lb_pvalue"].iloc[0])
          for name, s in (("residuals", z), ("squared_residuals", z ** 2))}

    probs = model.markov_filter(r.values, mk["mu"], mk["sigma2"], mk["P"])[:, mk["turbulent"]]
    state = (probs >= 0.5).astype(int)

    # out of sample: estimate on the first 70%, keep parameters fixed on the rest
    cut = int(len(r) * TRAIN_FRACTION)
    train = r.iloc[:cut]
    g_oos = model.refit_garch(train, "t")
    v0_oos = float(train.var())
    var_oos, _ = model.garch_filter(r.values, g_oos["mu"], g_oos["omega"], g_oos["alpha"],
                                    g_oos["beta"], v0_oos)
    realised = (r - g_oos["mu"]) ** 2
    forecasts = {"GARCH(1,1)-t": pd.Series(var_oos, index=r.index),
                 "30-day rolling variance": r.rolling(30).var().shift(1),
                 "constant training variance": pd.Series(v0_oos, index=r.index)}
    losses = []
    for name, f in forecasts.items():
        f, y = f.iloc[cut:], realised.iloc[cut:]
        losses.append({"forecast": name, "qlike": float(np.mean(np.log(f) + y / f)),
                       "mse": float(np.mean((y - f) ** 2))})

    base = model.BASELINE["garch"]
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data": {"n_obs": int(len(r)), "window": [str(r.index[0].date()), str(r.index[-1].date())],
                 "mean_pct": float(r.mean()), "std_pct": float(r.std()),
                 "skew": float(r.skew()), "excess_kurtosis": float(r.kurt())},
        "unit_roots": unit_roots({"price": prices, "log price": np.log(prices), "return %": r}),
        "garch_t": g_t, "garch_normal": g_n, "markov": mk, "sample_var": v0,
        "next_day": {"sigma_pct": float(np.sqrt(nxt)),
                     "var95_pct": model.var_pct(np.sqrt(nxt), g_t["mu"], g_t["nu"], 0.95),
                     "var99_pct": model.var_pct(np.sqrt(nxt), g_t["mu"], g_t["nu"], 0.99)},
        "parameter_gap_vs_baseline": {k: float(abs(g_t[k] - base[k]))
                                      for k in ("mu", "omega", "alpha", "beta", "nu")},
        "ljung_box_p_lag10": lb,
        "regime": {"turbulent_share_pct": float(100 * state.mean()),
                   "switches": int(np.abs(np.diff(state)).sum())},
        "backtest_in_sample": backtest(r, g_t, v0),
        "out_of_sample": {"train_n": cut, "test_n": int(len(r) - cut),
                          "test_window": [str(r.index[cut].date()), str(r.index[-1].date())],
                          "params": g_oos, "train_var": v0_oos, "losses": losses,
                          "backtest": backtest(r, g_oos, v0_oos, start=cut)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    m = compute(load_prices(args.data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({m['data']['n_obs']} returns)")
    for row in m["out_of_sample"]["backtest"]:
        print(f"  OOS {row['distribution']:9s} {row['confidence']:.0%}: {row['violations']} violations "
              f"vs {row['expected']} expected, Kupiec p={row['kupiec_p']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
