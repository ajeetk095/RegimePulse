"""The project's own econometric model — mathematics preserved exactly.

Two components, estimated offline on daily BTC-USD percent returns
(2020-01-02 → 2025-02-27, n = 1884) and then *filtered* on live data:

  1. GARCH(1,1) with Student-t innovations
        sigma^2_t = omega + alpha * (r_{t-1} - mu)^2 + beta * sigma^2_{t-1}
        -> conditional volatility, one-step forecast, fat-tail VaR

  2. Two-state Hamilton Markov switching (switching variance)
        P(S_t = k | r_1..r_t) via the Hamilton filter
        -> probability that today sits in the high-variance ("turbulent") state

Inference with fixed parameters is deterministic and fast; refitting is opt-in
(see `refit_garch` / `refit_markov`) so a page can never block on an optimiser.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

# --------------------------------------------------------------------------- #
# fitted parameters (identical numbers to the original model/model.pkl)
# --------------------------------------------------------------------------- #
BASELINE: dict = {
    "name": "GARCH(1,1)-t + 2-state Markov switching",
    "version": "3.0.0",
    "trained_on": "daily BTC-USD percent returns",
    "window": ["2020-01-02", "2025-02-27"],
    "n_obs": 1884,
    "garch": {
        "spec": "GARCH(1,1)-t",
        "mu": 0.0962149034810921,
        "omega": 0.15072186757157274,
        "alpha": 0.06578905441320147,
        "beta": 0.9342109455867985,
        "nu": 3.1015789426459217,
        "persistence": 1.0,
        "at_boundary": True,
    },
    "markov": {
        "mu": [0.07959514644517537, 0.37979883178193047],
        "sigma2": [2.7143893723488337, 25.898706752218136],
        "P": [[0.755057050584244, 0.244942949415756],
              [0.4376492036043062, 0.5623507963956937]],
        "turbulent": 1,
        "quality": "mixture-like (short-lived states)",
        "expected_duration": [4.082583321484553, 2.2849350387579697],
    },
    "sample_var": 11.059434727698138,
    # 21-point summary of the training-sample conditional-volatility curve (%/day)
    "train_cond_vol": [1.862, 2.27, 2.428, 2.548, 2.66, 2.775, 2.87, 2.945, 3.032,
                       3.105, 3.274, 3.391, 3.493, 3.618, 3.782, 3.914, 4.114,
                       4.398, 4.812, 5.506, 9.634],
}


# --------------------------------------------------------------------------- #
# pre-processing
# --------------------------------------------------------------------------- #
def to_percent_returns(prices) -> pd.Series:
    """Prices -> PERCENT returns.

    Percent (not decimal) returns are required: GARCH on decimal returns
    triggers arch's DataScaleWarning and converges to the wrong parameters.
    """
    s = pd.Series(prices).astype(float)
    r = 100.0 * s.pct_change()
    return r.replace([np.inf, -np.inf], np.nan).dropna().rename("ret_pct")


def load_bundle(path: str | pathlib.Path | None = None) -> tuple[dict, str]:
    """Load the fitted parameter bundle, falling back to a built-in copy."""
    if path is None:
        path = pathlib.Path(__file__).resolve().parents[1] / "model" / "model.pkl"
    try:
        import joblib

        bundle = joblib.load(path)
        if {"garch", "markov", "sample_var"} <= set(bundle):
            merged = {**BASELINE, **bundle}          # fill any key an older pickle lacks
            return merged, f"model/model.pkl (trained {bundle.get('trained_at', 'n/a')})"
    except Exception:
        pass
    return dict(BASELINE), "built-in parameter set (model.pkl unavailable)"


# --------------------------------------------------------------------------- #
# filters (exact recursion from the original engine)
# --------------------------------------------------------------------------- #
def garch_filter(ret, mu: float, omega: float, alpha: float, beta: float, v0: float):
    """Conditional variance path and the one-step-ahead variance."""
    ret = np.asarray(ret, dtype=float)
    var = np.empty(len(ret))
    var[0] = v0
    for i in range(1, len(ret)):
        var[i] = omega + alpha * (ret[i - 1] - mu) ** 2 + beta * var[i - 1]
    nxt = omega + alpha * (ret[-1] - mu) ** 2 + beta * var[-1]
    return var, float(nxt)


def markov_filter(ret, mu, s2, P) -> np.ndarray:
    """Hamilton filter: P(S_t = k | data up to t) for a Gaussian MS model."""
    ret = np.asarray(ret, dtype=float)
    mu, s2, P = np.asarray(mu, float), np.asarray(s2, float), np.asarray(P, float)
    k = len(mu)
    # stationary distribution of the chain as the initial prior
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    pi = np.abs(pi) / np.abs(pi).sum()
    out = np.empty((len(ret), k))
    prior = pi
    for i, y in enumerate(ret):
        dens = norm.pdf(y, loc=mu, scale=np.sqrt(s2))
        post = prior * dens
        tot = post.sum()
        post = post / tot if tot > 0 else prior
        out[i] = post
        prior = P.T @ post
    return out


def forecast_variance(next_var: float, omega: float, alpha: float, beta: float, horizon: int) -> np.ndarray:
    """Variance path for days t+1 ... t+h given the one-step variance."""
    v = np.empty(int(horizon))
    v[0] = next_var
    for k in range(1, int(horizon)):
        v[k] = omega + (alpha + beta) * v[k - 1]
    return v


def quantile_z(level: float, nu: float | None, dist: str = "t") -> float:
    """Lower-tail quantile of a UNIT-VARIANCE innovation (level e.g. 0.05)."""
    if dist == "t" and nu and np.isfinite(nu) and nu > 2:
        return float(student_t.ppf(level, nu) * np.sqrt((nu - 2) / nu))
    return float(norm.ppf(level))


def var_pct(sigma: float, mu: float, nu: float | None, conf: float = 0.95, dist: str = "t") -> float:
    """One-day Value-at-Risk expressed as a POSITIVE loss in percent."""
    return float(-(mu + quantile_z(1 - conf, nu, dist) * sigma))


# --------------------------------------------------------------------------- #
# the live analysis used by every page
# --------------------------------------------------------------------------- #
def analyse(returns_pct: pd.Series, bundle: dict, v0: float | None = None) -> dict:
    """Apply the fitted model to a window of daily percent returns."""
    g, m = bundle["garch"], bundle["markov"]
    r = pd.Series(returns_pct).dropna().astype(float)
    if len(r) < 5:
        raise ValueError("Need at least 5 return observations to filter the model.")

    v0 = bundle.get("sample_var", 11.06) if v0 is None else v0
    var, nxt = garch_filter(r.values, g["mu"], g["omega"], g["alpha"], g["beta"], v0)
    probs = markov_filter(r.values, m["mu"], m["sigma2"], m["P"])
    hi = int(m.get("turbulent", 1))
    p_turb = pd.Series(probs[:, hi], index=r.index, name="p_turbulent")
    sigma_next = float(np.sqrt(nxt))
    p_now = float(p_turb.iloc[-1])

    ref = np.asarray(bundle.get("train_cond_vol", BASELINE["train_cond_vol"]), float)
    hist_vol = np.sqrt(var)
    return {
        "returns": r,
        "cond_vol": pd.Series(hist_vol, index=r.index, name="cond_vol"),
        "p_turb": p_turb,
        "score": 100.0 * p_now,
        "confidence": 100.0 * max(p_now, 1.0 - p_now),
        "state": "turbulent" if p_now >= 0.5 else "calm",
        "sigma_next": sigma_next,
        "vol_pctile": float((ref < sigma_next).mean() * 100.0),
        "vol_pctile_window": float((hist_vol < sigma_next).mean() * 100.0),
        "realised_30d": float(r.tail(30).std()),
        "var95": var_pct(sigma_next, g["mu"], g.get("nu"), 0.95),
        "var99": var_pct(sigma_next, g["mu"], g.get("nu"), 0.99),
        "var95_normal": var_pct(sigma_next, g["mu"], None, 0.95, "normal"),
        "var99_normal": var_pct(sigma_next, g["mu"], None, 0.99, "normal"),
        "n_obs": int(len(r)),
        "window": [str(r.index[0].date()), str(r.index[-1].date())],
    }


def describe(bundle: dict) -> str:
    g, m = bundle["garch"], bundle["markov"]
    hi = int(m.get("turbulent", 1))
    nu = g.get("nu")
    tail = f"nu={nu:.2f}, " if nu is not None and np.isfinite(nu) else ""
    return (f"{g['spec']} with {tail}"
            f"alpha={g['alpha']:.4f}, beta={g['beta']:.4f} (persistence {g['alpha'] + g['beta']:.3f}); "
            f"2-state Markov switching, turbulent state sigma={np.sqrt(m['sigma2'][hi]):.2f}%/day, "
            f"calm state sigma={np.sqrt(m['sigma2'][1 - hi]):.2f}%/day")


# --------------------------------------------------------------------------- #
# opt-in refitting (used by the simulation and the model lab)
# --------------------------------------------------------------------------- #
def refit_garch(returns_pct: pd.Series, dist: str = "t", p: int = 1, q: int = 1) -> dict:
    """Re-estimate GARCH on a user-selected window. Returns a params dict."""
    from arch import arch_model

    r = pd.Series(returns_pct).dropna().astype(float)
    if len(r) < 100:
        raise ValueError("Need at least 100 observations to refit GARCH.")
    if float(r.std()) < 0.05:
        raise ValueError("Returns look unscaled — pass PERCENT returns.")
    am = arch_model(r, mean="Constant", vol="GARCH", p=p, q=q, dist=dist, rescale=False)
    res = am.fit(disp="off", show_warning=False)
    prm = res.params
    alpha = float(prm.get("alpha[1]", np.nan))
    beta = float(prm.get("beta[1]", np.nan))
    return {
        "spec": f"GARCH({p},{q})-{dist}",
        "mu": float(prm["mu"]),
        "omega": float(prm["omega"]),
        "alpha": alpha,
        "beta": beta,
        "nu": float(prm.get("nu", np.nan)) if dist == "t" else None,
        "persistence": float(alpha + beta),
        "at_boundary": bool(alpha + beta >= 0.999),
        "n_obs": int(len(r)),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "loglik": float(res.loglikelihood),
        "window": [str(r.index[0].date()), str(r.index[-1].date())],
    }


def refit_markov(returns_pct: pd.Series, k_regimes: int = 2) -> dict:
    """Re-estimate the two-state Markov switching model on a user window."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    r = pd.Series(returns_pct).dropna().astype(float)
    if len(r) < 150:
        raise ValueError("Need at least 150 observations to refit the regime model.")
    mod = MarkovRegression(r, k_regimes=k_regimes, trend="c", switching_variance=True)
    res = mod.fit(disp=False, maxiter=500)
    mu = [float(res.params[f"const[{i}]"]) for i in range(k_regimes)]
    s2 = [float(res.params[f"sigma2[{i}]"]) for i in range(k_regimes)]
    # statsmodels only reports k-1 transition probabilities as parameters, so read the
    # full matrix instead. It is column-stochastic ([to, from]); we store [from, to].
    P = np.asarray(res.regime_transition)[:, :, 0].T
    P = P / P.sum(axis=1, keepdims=True)
    turb = int(np.argmax(s2))
    return {
        "mu": mu,
        "sigma2": s2,
        "P": P.tolist(),
        "turbulent": turb,
        "quality": "re-estimated on the selected window",
        "expected_duration": [float(1.0 / max(1e-9, 1.0 - P[i][i])) for i in range(k_regimes)],
        "n_obs": int(len(r)),
        "loglik": float(res.llf),
        "window": [str(r.index[0].date()), str(r.index[-1].date())],
    }


def bundle_from(garch: dict, markov: dict, sample_var: float, train_cond_vol=None) -> dict:
    b = dict(BASELINE)
    b.update({k: garch[k] for k in ("n_obs", "window") if k in garch})
    b.update({
        "name": "re-estimated on selected window",
        "garch": garch,
        "markov": markov,
        "sample_var": float(sample_var),
        "train_cond_vol": list(train_cond_vol) if train_cond_vol is not None else BASELINE["train_cond_vol"],
    })
    return b


# --------------------------------------------------------------------------- #
# Monte-Carlo simulation on the live window
# --------------------------------------------------------------------------- #
def simulate_paths(ret_pct, garch: dict, horizon: int = 30, n_paths: int = 2000,
                   shock_pct: float = 0.0, seed: int = 42) -> np.ndarray:
    """Simulate `horizon` days of percent returns from the GARCH-t recursion.

    A one-off `shock_pct` (e.g. -8) is applied to the last observed return before
    forecasting, i.e. an instantaneous stress test of the variance equation.
    """
    r = np.asarray(pd.Series(ret_pct).dropna().astype(float))
    mu, omega, alpha, beta = (float(garch[k]) for k in ("mu", "omega", "alpha", "beta"))
    nu = garch.get("nu")
    use_t = nu is not None and np.isfinite(nu)

    hist_var = np.asarray(garch.get("hist_var", []), float)
    v_last = float(hist_var[-1]) if hist_var.size else float(np.var(r))
    rng = np.random.default_rng(seed)
    size = (int(n_paths), int(horizon))

    if use_t:
        nu = max(float(nu), 2.05)                        # variance exists only for nu > 2
        z = rng.standard_t(nu, size=size) * np.sqrt((nu - 2.0) / nu)   # unit variance
    else:
        z = rng.standard_normal(size)
    out = np.empty(size)
    var = np.full(size[0], v_last)
    prev = np.full(size[0], r[-1] + float(shock_pct))
    for t in range(size[1]):
        var = omega + alpha * (prev - mu) ** 2 + beta * var
        # a simple return cannot lose more than 100% - without this prices turn negative
        prev = np.maximum(mu + np.sqrt(var) * z[:, t], -99.0)
        out[:, t] = prev
    return out


def path_summary(paths: np.ndarray, start_price: float, conf: float = 0.95) -> dict:
    """Turn simulated return paths into price bands and risk numbers."""
    paths = np.asarray(paths, float)
    cum = np.cumprod(1.0 + paths / 100.0, axis=1)
    price_paths = start_price * cum
    terminal = price_paths[:, -1]
    horizon_ret = 100.0 * (cum[:, -1] - 1.0)             # compounded, matches the price paths
    loss = np.percentile(horizon_ret, (1 - conf) * 100.0)
    return {
        "price_paths": price_paths,
        "median_path": np.median(price_paths, axis=0),
        "q05": np.percentile(price_paths, 5, axis=0),
        "q25": np.percentile(price_paths, 25, axis=0),
        "q75": np.percentile(price_paths, 75, axis=0),
        "q95": np.percentile(price_paths, 95, axis=0),
        "terminal_median": float(np.median(terminal)),
        "terminal_p05": float(np.percentile(terminal, 5)),
        "terminal_p95": float(np.percentile(terminal, 95)),
        "prob_loss": float((terminal < start_price).mean() * 100.0),
        "cumvar": float(-loss),
        "expected_return": float(np.mean(horizon_ret)),
        "n_paths": int(paths.shape[0]),
        "horizon": int(paths.shape[1]),
    }
