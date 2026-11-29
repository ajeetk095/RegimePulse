# Validation

`python scripts/validate.py` writes `report/assets/metrics.json`; `make report` turns it into a PDF.
The numbers below come from the committed `data/BTC_USD.csv` (1,884 returns).

## Reproduction

Re-estimating GARCH-t and the regime model reproduces the stored parameters
(`python scripts/train_model.py --check`).

## Stationarity

| Series | ADF p | KPSS p | Reading |
|---|---|---|---|
| price | 0.72 | <= 0.01 | unit root |
| log price | 0.55 | <= 0.01 | unit root |
| return % | < 0.001 | >= 0.10 | stationary |

## Residuals (Ljung-Box, 10 lags)

Standardised residuals p = 0.047 (marginal autocorrelation); squared residuals p = 0.61
(no detected remaining ARCH effect).

## Out-of-sample VaR

Estimated on the first 70%, frozen for 566 days (2023-08-12 to 2025-02-27).

| Distribution | Level | Violations | Expected | Kupiec p |
|---|---|---|---|---|
| Student-t | 95% | 28 | 28.3 | 0.954 |
| Student-t | 99% | 1 | 5.7 | 0.015 |
| normal | 95% | 19 | 28.3 | 0.057 |
| normal | 99% | 4 | 5.7 | 0.459 |

**Student-t 99% VaR is rejected out of sample because it is too conservative** (1 violation against
5.7 expected). The 95% level is close to nominal.

## Variance forecasts (out of sample)

| Forecast | QLIKE (lower is better) | MSE |
|---|---|---|
| GARCH(1,1)-t | 2.93 | 210.2 |
| 30-day rolling variance | 3.08 | 207.7 |
| constant training variance | 3.08 | 240.3 |

GARCH leads on QLIKE; the rolling window is slightly ahead on MSE. No significance test is run on
the difference.

## Not covered

Expected-shortfall backtests, the posture rule, and assets other than BTC-USD.
