# Model

All returns are **percent** simple returns: `r_t = 100 * (P_t / P_{t-1} - 1)`.

## 1. GARCH(1,1) with Student-t innovations

    r_t       = mu + sigma_t * z_t,   z_t ~ t(nu) scaled to unit variance
    sigma^2_t = omega + alpha * (r_{t-1} - mu)^2 + beta * sigma^2_{t-1}

The filter starts at the sample variance. The h-step forecast is
`v_k = omega + (alpha + beta) * v_{k-1}`.

## 2. Two-state Markov switching

Each state `k` has its own mean and variance with Gaussian errors. The Hamilton filter gives
`P(S_t = k | r_1..r_t)`, starting from the stationary distribution. The transition matrix is stored
as `P[from][to]`. The state with the larger variance is "turbulent".

## 3. Value-at-Risk

    VaR_c = -(mu + q(1-c) * sigma_next)
    q     = t_nu quantile * sqrt((nu - 2) / nu)

It is reported as a positive loss in percent. It is a threshold exceeded with probability `1 - c`,
not a maximum loss.

## 4. Risk posture

    composite  = 0.45 * regime + 0.35 * volatility percentile + 0.20 * trend risk
    trend risk = 50 - 2.5 * momentum20 - 1.5 * drawdown60       (clipped to 0..100)

| Composite | Stance | Risk budget |
|---|---|---|
| 72 and above | Defensive | 25% |
| 58 to 72 | Cautious | 45% |
| 42 to 58 | Balanced | 65% |
| below 42 | Constructive | 85% |

The weights and thresholds are design choices, not estimated or backtested quantities.

## 5. Simulation

Paths follow the GARCH recursion with unit-variance t (or normal) draws. The shock is added to the
last observed return. Each daily return is floored at -99%. Horizon returns are compounded.

## Limitations

- Persistence is 1.000, on the boundary of the stationary region.
- Expected regime durations are about 4 and 2 days: closer to a fat-tail mixture than to regimes.
- Parameters come from one asset and one sample. Use on other markets is untested.
- `expected_shortfall` in `core/signals.py` is a rough multiple of VaR99 and is not shown in the UI.
