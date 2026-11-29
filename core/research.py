"""The coursework analyses behind the Model lab page.

* Challenge 1: integration order, Engle-Granger cointegration, error correction, VAR
* Challenge 3: variance inflation factors, PCA and remedies for multicollinearity
* Challenge 4: ARMA conditional mean, GARCH variance, squared returns, Kalman level

(Challenge 2, regime switching, lives in `core.model`.) Pure functions: no Streamlit,
no network, nothing mutated in place.
"""
from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.stattools import adfuller, coint

CRYPTO = ("BTC-USD", "ETH-USD", "SOL-USD")
SPIKE_MULTIPLE = 5.0
RIDGE_GRID = np.logspace(-2, 6, 50)
GARCH_SPECS = {
    "GARCH(1,1)-t": dict(vol="GARCH", p=1, q=1, dist="t"),
    "GARCH(1,1)-normal": dict(vol="GARCH", p=1, q=1, dist="normal"),
    "GJR-GARCH(1,1)-t": dict(vol="GARCH", p=1, o=1, q=1, dist="t"),
    "EGARCH(1,1)-t": dict(vol="EGARCH", p=1, o=1, q=1, dist="t"),
}


class InsufficientData(ValueError):
    """The sample is too small for the analysis. The message is safe to show to visitors."""


@contextlib.contextmanager
def _quiet():
    """Hide the expected statsmodels / arch warnings for one estimation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


# --------------------------------------------------------------------------- #
# data preparation
# --------------------------------------------------------------------------- #
def clean_volume(volume: pd.Series, multiple: float = SPIKE_MULTIPLE) -> tuple[pd.Series, pd.Series]:
    """Interpolate isolated volume prints far above the local median.

    The committed BTC data has one such print (2021-02-26, 5.8x its 61-day median)
    that returns to normal the next day. Returns (cleaned series, boolean flags).

    The median is centred and the interpolation uses the following day, so this is for
    describing a historical sample only, never for building predictors.
    """
    median = volume.rolling(61, center=True, min_periods=15).median()
    spikes = volume > multiple * median
    return volume.mask(spikes).interpolate(limit_direction="both"), spikes


def prepare(frame: pd.DataFrame, symbol: str = "BTC-USD", clean: bool = True) -> pd.DataFrame:
    """Modelling frame with price, volume, logs and daily changes.

    With `clean=False` the raw volume is used, which reproduces the submitted notebook.
    Changes are computed first; days without a positive volume (some indices and futures
    report zero) are then left out, so a price change never silently spans two days.
    """
    out = frame[["Close", "Volume"]].astype(float)
    if symbol in CRYPTO:                       # trades every day: make the calendar explicit
        out = out.asfreq("D")
    out = out[out["Close"] > 0].copy()
    traded = out["Volume"] > 0
    out["Volume"] = out["Volume"].where(traded)
    if traded.sum() < 120:
        raise InsufficientData("At least 120 days with price and volume are needed.")
    out["volume_spike"] = False
    if clean:
        cleaned, out["volume_spike"] = clean_volume(out["Volume"])
        out["Volume"] = cleaned.where(traded)
    out["lnClose"] = np.log(out["Close"])
    out["lnVolume"] = np.log(out["Volume"])
    out["ret_pct"] = 100.0 * out["Close"].pct_change()
    out["dClose"] = out["Close"].diff()
    out["dVolume"] = out["Volume"].diff()
    out["dlnClose"] = out["lnClose"].diff()
    out["dlnVolume"] = out["lnVolume"].diff()
    return out.dropna()


# --------------------------------------------------------------------------- #
# challenge 1: non-stationarity and equilibrium
# --------------------------------------------------------------------------- #
def integration_order(series: pd.Series, name: str) -> dict:
    """ADF on the level and on the first difference (5% level)."""
    s = series.dropna()
    with _quiet():
        level_p = float(adfuller(s, autolag="AIC")[1])
        diff_p = float(adfuller(s.diff().dropna(), autolag="AIC")[1])
    if level_p < 0.05:
        order = "I(0)"
    elif diff_p < 0.05:
        order = "I(1)"
    else:
        order = "higher / unclear"
    return {"series": name, "level_p": level_p, "difference_p": diff_p, "order": order}


def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Two-step Engle-Granger test with MacKinnon cointegration p-values.

    A plain ADF p-value on regression residuals uses the wrong critical values; it is
    returned as `naive_adf_p` only so the difference can be shown. Cointegration is
    claimed only when both series are I(1) *and* the MacKinnon p-value is below 5%.
    """
    pair = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    orders = [integration_order(pair["y"], str(y.name)), integration_order(pair["x"], str(x.name))]
    ols = sm.OLS(pair["y"], sm.add_constant(pair[["x"]])).fit()
    with _quiet():
        stat, p_value, _ = coint(pair["y"], pair["x"], trend="c", autolag="AIC")
        naive_p = adfuller(ols.resid, autolag="AIC")[1]
    both_i1 = all(o["order"] == "I(1)" for o in orders)
    return {"n": len(pair), "alpha": float(ols.params["const"]), "beta": float(ols.params["x"]),
            "r2": float(ols.rsquared), "durbin_watson": float(sm.stats.durbin_watson(ols.resid)),
            "statistic": float(stat), "p_value": float(p_value), "naive_adf_p": float(naive_p),
            "orders": orders, "both_i1": both_i1, "cointegrated": bool(both_i1 and p_value < 0.05),
            "residuals": ols.resid.rename("equilibrium_gap")}


def error_correction(y: pd.Series, x: pd.Series, residuals: pd.Series) -> dict:
    """dY_t = c + phi * gap_(t-1) + gamma * dX_t. Interpret only for a cointegrated pair."""
    d = pd.DataFrame({"dy": y.diff(), "gap_lag": residuals.shift(1), "dx": x.diff()}).dropna()
    res = sm.OLS(d["dy"], sm.add_constant(d[["gap_lag", "dx"]])).fit()
    phi, phi_p = float(res.params["gap_lag"]), float(res.pvalues["gap_lag"])
    corrects = -2 < phi < 0 and phi_p < 0.05
    half_life = float(np.log(0.5) / np.log(abs(1 + phi))) if corrects and phi != -1 else float("nan")
    return {"n": len(d), "phi": phi, "phi_p": phi_p, "gamma": float(res.params["dx"]),
            "gamma_p": float(res.pvalues["dx"]), "r2": float(res.rsquared),
            "corrects": bool(corrects), "half_life_days": half_life}


def var_model(data: pd.DataFrame, max_lags: int = 15) -> dict:
    """VAR on stationary series, lag order by BIC, with stability and residual checks.

    The first column is the variable of interest for the Granger-causality test.
    """
    d = data.dropna().reset_index(drop=True)
    if d.shape[1] < 2:
        raise ValueError("a VAR needs at least two series")
    first, second = d.columns[:2]
    with _quiet():
        model = VAR(d)
        orders = {k: int(v) for k, v in model.select_order(max_lags).selected_orders.items()}
        lags = max(1, orders["bic"])
        res = model.fit(lags)
        whiteness = res.test_whiteness(nlags=max(20, lags + 5), adjusted=True)
        causality = res.test_causality(caused=first, causing=[second], kind="f")
    return {"n": int(res.nobs), "orders": orders, "lags": lags, "stable": bool(res.is_stable()),
            "whiteness_p": float(whiteness.pvalue), "granger_p": float(causality.pvalue),
            "granger": f"{second} → {first}", "max_lags": max_lags}


# --------------------------------------------------------------------------- #
# challenge 3: multicollinearity
# --------------------------------------------------------------------------- #
def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Predictors known at t-1 and the return on day t. Every predictor is lagged.

    Pass the raw daily frame. Price features and the target use every trading day; only
    rows whose previous day has no usable volume are left out.
    """
    frame = frame[frame["Close"] > 0]
    close = frame["Close"]
    ret = 100.0 * close.pct_change()
    features = pd.DataFrame(index=frame.index)
    for w in (5, 10, 20, 50, 100):
        features[f"ma{w}_gap"] = close.rolling(w).mean() / close - 1.0
    for w in (5, 10, 20):
        features[f"vol{w}"] = ret.rolling(w).std()
    features["log_volume"] = np.log(frame["Volume"].where(frame["Volume"] > 0))
    features["mom5"] = close.pct_change(5)
    features["mom10"] = close.pct_change(10)
    joined = pd.concat([ret.rename("target"), features.shift(1)], axis=1).dropna()
    return joined.drop(columns="target"), joined["target"]


def vif_table(features: pd.DataFrame) -> pd.DataFrame:
    """VIF of each predictor (the constant is included in the design but not reported)."""
    design = sm.add_constant(features, has_constant="add").values
    values = [variance_inflation_factor(design, i) for i in range(1, design.shape[1])]
    table = pd.DataFrame({"feature": features.columns, "VIF": values})
    return table.sort_values("VIF", ascending=False).reset_index(drop=True)


def low_vif_subset(features: pd.DataFrame, limit: float = 10.0) -> list[str]:
    """Drop the worst predictor repeatedly until every VIF is at most `limit`."""
    keep = list(features.columns)
    while len(keep) > 2:
        table = vif_table(features[keep])
        if table["VIF"].iloc[0] <= limit:
            break
        keep.remove(table["feature"].iloc[0])
    return keep


def pca_summary(features: pd.DataFrame, n_components: int = 3) -> dict:
    """PCA on standardised predictors, so that units cannot dominate the components."""
    z = StandardScaler().fit_transform(features)
    pca = PCA().fit(z)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    names = [f"PC{i + 1}" for i in range(n_components)]
    return {"explained": pca.explained_variance_ratio_, "cumulative": cumulative,
            "components_for_90": int(np.searchsorted(cumulative, 0.90) + 1),
            "loadings": pd.DataFrame(pca.components_[:n_components].T, index=features.columns, columns=names),
            "condition_raw": float(np.linalg.cond(features.values)),
            "condition_standardised": float(np.linalg.cond(z))}


def remedy_comparison(features: pd.DataFrame, target: pd.Series, n_splits: int = 5,
                      n_components: int = 3) -> pd.DataFrame:
    """Out-of-sample error of each remedy over expanding time-series folds.

    Scaling, PCA and the VIF filter are all fitted on the training part of each fold
    only, so nothing from the test period leaks into the model.
    """
    errors: dict[str, list[float]] = {name: [] for name in (
        "Training mean (benchmark)", "OLS, all predictors", "OLS, low-VIF subset",
        "Ridge", f"PCA regression ({n_components} components)")}
    for train, test in TimeSeriesSplit(n_splits=n_splits).split(features):
        x_tr, x_te = features.iloc[train], features.iloc[test]
        y_tr, y_te = target.iloc[train].to_numpy(), target.iloc[test].to_numpy()
        subset = low_vif_subset(x_tr)
        predictions = [
            np.full(len(y_te), y_tr.mean()),
            make_pipeline(StandardScaler(), LinearRegression()).fit(x_tr, y_tr).predict(x_te),
            make_pipeline(StandardScaler(), LinearRegression()).fit(x_tr[subset], y_tr).predict(x_te[subset]),
            make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_GRID)).fit(x_tr, y_tr).predict(x_te),
            make_pipeline(StandardScaler(), PCA(n_components), LinearRegression()).fit(x_tr, y_tr).predict(x_te),
        ]
        for name, predicted in zip(errors, predictions, strict=True):
            errors[name].append(float(np.mean((y_te - predicted) ** 2)))
    base = np.mean(errors["OLS, all predictors"])
    return pd.DataFrame({
        "model": list(errors),
        "out_of_sample_mse": [float(np.mean(v)) for v in errors.values()],
        "better_than_full_ols_pct": [float(100.0 * (base - np.mean(v)) / base) for v in errors.values()],
    })


# --------------------------------------------------------------------------- #
# challenge 4: feature extraction
# --------------------------------------------------------------------------- #
def _percent(returns_pct: pd.Series) -> pd.Series:
    s = returns_pct.dropna().astype(float)
    if len(s) < 100:
        raise InsufficientData("At least 100 returns are needed.")
    if float(s.std()) < 0.05:
        raise ValueError("returns look like decimals; pass percent returns (100 × pct_change)")
    return s


def extract_features(returns_pct: pd.Series, arma_order: tuple[int, int, int] = (1, 0, 1)) -> dict:
    """The four features on one index: ARMA mean, GARCH-t variance, squared return, Kalman level.

    All are in-sample: parameters are estimated on the whole window, and the Kalman level is
    *smoothed* (it uses later observations). Do not use this table as predictors as it stands.
    """
    s = _percent(returns_pct)
    values = s.to_numpy()                      # arrays avoid frequency warnings on gappy calendars
    with _quiet():
        arma = ARIMA(values, order=arma_order).fit()
        garch = arch_model(values - arma.fittedvalues, mean="Zero", rescale=False,
                           **GARCH_SPECS["GARCH(1,1)-t"]).fit(disp="off", show_warning=False)
        kalman = UnobservedComponents(values, level="local level").fit(disp=False)
    panel = pd.DataFrame({
        "return_pct": values,
        "conditional_mean": np.asarray(arma.fittedvalues),
        "conditional_variance": np.asarray(garch.conditional_volatility) ** 2,
        "squared_return": values ** 2,
        "kalman_level_smoothed": np.asarray(kalman.smoothed_state[0]),
    }, index=s.index)
    params = dict(zip(kalman.model.param_names, np.asarray(kalman.params), strict=True))
    arma_params = dict(zip(arma.model.param_names, np.asarray(arma.params), strict=True))
    garch_params = {k: float(v) for k, v in garch.params.items()}
    return {"panel": panel,
            "arma": {k: float(v) for k, v in arma_params.items()},
            "garch": garch_params,
            "persistence": garch_params["alpha[1]"] + garch_params["beta[1]"],
            "signal_to_noise": float(params["sigma2.level"] / params["sigma2.irregular"])}


def compare_garch(returns_pct: pd.Series) -> pd.DataFrame:
    """Fit of the volatility specifications on the same sample, best AIC first.

    Persistence is alpha+beta (GARCH), alpha+gamma/2+beta (GJR) or beta (EGARCH).
    `arch` caps each of these at 1, so a value of 1 means the cap was reached.
    """
    s = _percent(returns_pct).to_numpy()
    rows = []
    for name, spec in GARCH_SPECS.items():
        with _quiet():
            res = arch_model(s, mean="Constant", rescale=False, **spec).fit(disp="off", show_warning=False)
        p = res.params
        persistence = p["beta[1]"] + (0.0 if spec["vol"] == "EGARCH"
                                      else p["alpha[1]"] + p.get("gamma[1]", 0.0) / 2)
        rows.append({"specification": name, "persistence": float(persistence),
                     "log_likelihood": float(res.loglikelihood),
                     "AIC": float(res.aic), "BIC": float(res.bic),
                     "converged": res.convergence_flag == 0})
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)
