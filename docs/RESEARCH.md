# Coursework analyses

The project brief covers four challenges. Each one runs on the **Model lab** page.

| Challenge | In the app | Code |
|---|---|---|
| Non-stationarity and equilibrium | ADF/KPSS, integration order, Engle-Granger, ECM, VAR | `core/research.py` |
| Regime change | Two-state Markov switching on percent returns | `core/model.py` |
| Multicollinearity | VIF, PCA, ridge and PCA regression | `core/research.py` |
| Feature extraction | ARMA mean, GARCH variance, squared returns, Kalman-smoothed level | `core/research.py` |

## Reproducing the submitted notebook

On the committed BTC data (1,884 daily changes), with the volume-spike option **off**, these match
the printed outputs of `notebooks/GWP2_submission_8665.ipynb`. `tests/test_research.py` checks them.

| Quantity | Value |
|---|---|
| ADF statistic, differenced close | -7.645 |
| Close on Volume: R² / slope / Durbin-Watson | 0.101 / 3.736e-07 / 0.074 |
| Plain ADF p-value on its residuals | 0.922 |
| ECM adjustment coefficient / p-value | -0.0013 / 0.347 |
| VAR lag order, AIC / BIC | 15 / 6 |
| Markov switching log-likelihood, differenced close | -15623.41 |

The notebook's ARMA, GARCH and Kalman section used data to April 2025, which is beyond the
committed file, so those printed values are not reproduced.

## Where the app differs from the notebook

| Notebook | App | Reason |
|---|---|---|
| Plain ADF p-value on regression residuals | MacKinnon cointegration p-value (`coint`) | Residual tests need different critical values |
| Cointegration tested without checking integration order | Both series must be I(1) | Volume tests as I(0) while price is I(1) |
| ECM fitted although there was no cointegration | ECM only for a cointegrated pair | Otherwise there is no equilibrium to return to |
| VAR lag order by AIC, which hit the cap of 15 | BIC, plus stability and residual checks | A more parsimonious order |
| Raw volume with the 2021-02-26 spike | Spike interpolated by default in the cointegration analysis | One isolated value, 5.8 times its local median. Predictors keep raw data, because the correction looks one day ahead |
| VIF on the two differenced variables | VIF on a set of lagged predictors | Two weakly correlated variables cannot show multicollinearity |
| PCA on unstandardised data | PCA on standardised data | Otherwise the largest unit dominates |
| Regime model on dollar differences | Percent returns | Dollar variance grows with the price level |
| GARCH on decimal returns (scaling warning) | Percent returns | Decimal scaling led the optimiser to a poor fit |

## Reading the results honestly

- The Close/Volume pair fails the cointegration precondition. GOOGL/GOOG is included as a pair
  that passes it. Its VAR residuals are still autocorrelated.
- On the committed data, no multicollinearity remedy beats the training-mean forecast by 1% or
  more out of sample.
- GARCH-t and GJR-t persistence sit on the cap of 1. EGARCH-t, also capped at 1, estimates 0.99,
  below the cap, and has the lowest AIC of the four specifications on this sample.
- The extracted features are in-sample estimates, and the Kalman level is smoothed (it uses later
  observations). Re-estimate them on past data only before using them to predict.

## References

- Engle, Robert F., and Clive W. J. Granger. "Co-integration and Error Correction: Representation,
  Estimation, and Testing." *Econometrica*, vol. 55, no. 2, 1987, pp. 251-276.
- Hamilton, James D. *Time Series Analysis*. Princeton University Press, 1994.
- Kwiatkowski, Denis, et al. "Testing the Null Hypothesis of Stationarity against the Alternative
  of a Unit Root." *Journal of Econometrics*, vol. 54, 1992, pp. 159-178.
