"""Rebuild the five report figures from metrics.json and the price data.

Run:  python scripts/make_figures.py   (after scripts/validate.py)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm, probplot  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import model  # noqa: E402
from scripts.validate import DEFAULT_DATA, DEFAULT_OUT, load_prices, var_series  # noqa: E402

INDIGO, CYAN, RED, GREY = "#4f46e5", "#0891b2", "#dc2626", "#94a3b8"


def _save(fig, out: pathlib.Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)
    print("wrote", out / name)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA)
    ap.add_argument("--metrics", type=pathlib.Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if not args.metrics.exists():
        raise SystemExit("metrics.json not found - run: python scripts/validate.py")
    m = json.loads(args.metrics.read_text(encoding="utf-8"))
    out = args.metrics.parent
    prices = load_prices(args.data)
    r = model.to_percent_returns(prices)
    g, mk, v0 = m["garch_t"], m["markov"], m["sample_var"]
    var99, sigma = var_series(r, g, 0.99, v0)
    var95, _ = var_series(r, g, 0.95, v0)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .25, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax[0].plot(prices, color=INDIGO, lw=1)
    ax[0].set(title="Close price", ylabel="USD")
    ax[1].plot(sigma, color=CYAN, lw=1)
    ax[1].set(title="GARCH(1,1)-t conditional volatility", ylabel="% per day")
    _save(fig, out, "fig1_price_vol.png")

    z = (r - g["mu"]) / sigma
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    grid = np.linspace(-6, 6, 400)
    scale = np.sqrt((g["nu"] - 2) / g["nu"])
    ax[0].hist(z, bins=80, range=(-6, 6), density=True, color=GREY)
    ax[0].plot(grid, norm.pdf(grid), color=RED, label="normal")
    ax[0].plot(grid, student_t.pdf(grid / scale, g["nu"]) / scale, color=INDIGO, label="unit-variance t")
    ax[0].set_title("Standardised residuals")
    ax[0].legend()
    probplot(z / scale, dist=student_t(g["nu"]), plot=ax[1])
    ax[1].set_title("Q-Q against Student-t")
    _save(fig, out, "fig2_residuals.png")

    hits = r < -var99
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(r, color=GREY, lw=.6, label="return")
    ax.plot(-var95, color=CYAN, lw=.9, label="95% VaR")
    ax.plot(-var99, color=INDIGO, lw=.9, label="99% VaR")
    ax.scatter(r.index[hits], r[hits], color=RED, s=14, zorder=3, label="99% violation")
    ax.set(title="In-sample one-day Value-at-Risk", ylabel="%")
    ax.legend(ncol=4, fontsize=8)
    _save(fig, out, "fig3_var.png")

    oos = m["out_of_sample"]
    p, cut = oos["params"], oos["train_n"]
    v_oos, s_oos = var_series(r, p, 0.99, oos["train_var"])
    fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax[0].plot(r.iloc[cut:].abs(), color=GREY, lw=.7, label="absolute return")
    ax[0].plot(s_oos.iloc[cut:], color=CYAN, lw=1.1, label="forecast volatility")
    ax[0].set(title="Out of sample: parameters frozen at the training cut", ylabel="%")
    ax[0].legend()
    test, bound = r.iloc[cut:], -v_oos.iloc[cut:]
    ax[1].plot(test, color=GREY, lw=.7)
    ax[1].plot(bound, color=INDIGO, lw=1)
    ax[1].scatter(test.index[test < bound], test[test < bound], color=RED, s=16, zorder=3)
    ax[1].set(title="Out-of-sample 99% VaR and violations", ylabel="%")
    _save(fig, out, "fig4_oos.png")

    probs = model.markov_filter(r.values, mk["mu"], mk["sigma2"], mk["P"])[:, mk["turbulent"]]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(r, color=GREY, lw=.6)
    ax[0].set(title="Daily returns", ylabel="%")
    ax[1].fill_between(r.index, probs, color=RED, alpha=.35, lw=0)
    ax[1].axhline(.5, color="black", lw=.7, ls="--")
    ax[1].set(title="Filtered probability of the turbulent state", ylim=(0, 1))
    _save(fig, out, "fig5_regime.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
