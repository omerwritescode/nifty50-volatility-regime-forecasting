# Nifty 50 — Equity Volatility Regime Detection & Forecasting

A volatility-forecasting pipeline for the Nifty 50 index that models the asymmetric, clustering nature of equity risk — and translates it into regulatory-style risk metrics (VaR, Expected Shortfall) that adapt to the current market regime.

---

## Research Question

> Do asymmetric GARCH models outperform standard GARCH in forecasting Nifty 50 volatility across different market regimes, and how does this affect Value-at-Risk estimation?

---

## Key Results

| Metric | Result |
|---|---|
| Data | Nifty 50 daily closes, 2010–2024 (~3,678 trading days) |
| Best volatility model | GJR-GARCH(1,1,1), Student-t errors |
| Improvement over GARCH(1,1) | 88.7 AIC points lower (9093.17 vs 9181.85) |
| Leverage effect | Confirmed via GJR asymmetry term, γ = 0.147 (p < 0.001) |
| Volatility persistence (α+β) | 0.983 — shocks decay very slowly |
| Regimes identified | 3-state HMM (low / medium / high-volatility) |
| Risk metrics | Rolling 1-day 99%/95% VaR and Expected Shortfall, both backtested |
| VaR backtests | Pass Kupiec POF and Christoffersen independence tests |

**Headline finding:** Nifty 50 volatility is neither constant (it clusters — hence GARCH) nor symmetric (negative shocks raise future volatility more than positive shocks of the same size — hence GJR's leverage term). A GJR-GARCH-based risk pipeline captures both effects and produces regime-aware VaR/ES estimates that a standard constant-volatility approach would miss.

---

## Methodology

1. **Data & stationarity** (`01`) — Log-returns are computed and confirmed stationary via ADF and KPSS tests; raw returns are confirmed strongly non-normal (fat-tailed, negatively skewed) via Jarque-Bera.
2. **Conditional mean** (`02`) — ARIMA(3,0,4) is selected by AIC grid search over the log-return series. Its residuals pass the Ljung-Box test but fail the ARCH-LM test, showing the mean is well captured while variance is not — the motivation for the next stage. STL decomposition and exponential smoothing (SES/Holt/Holt-Winters) are included as descriptive/baseline comparisons.
3. **Conditional variance** (`03`) — ARCH(10), GARCH(1,1), EGARCH(1,1), and GJR-GARCH(1,1,1) are fit with Student-t innovations. GJR-GARCH(1,1,1) is selected as the best model by AIC/BIC and provides the statistically significant leverage estimate reported above. A 3-state Gaussian HMM is fit on conditional volatility and squared returns to label market regimes.
4. **Risk estimation & backtesting** (`04`) — Rolling 1-day-ahead 99%/95% VaR and Expected Shortfall are computed from the fitted volatility model and backtested with the Kupiec POF test (violation frequency) and the Christoffersen test (violation independence).
5. **Hybrid pipeline** (`05`) — Combines the AR(3) mean specification with GJR-GARCH(1,1,1) variance into a single fitted model, layers the HMM regime labels on top, and produces current risk metrics plus a forward volatility forecast.

---

## Project Structure

```
nifty50-volatility-regime-forecasting/
│
├── 01_data_collection_eda.ipynb          # Data download, cleaning, EDA, stationarity tests
├── 02_classical_models.ipynb             # ARIMA, STL decomposition, exponential smoothing
├── 03_garch_volatility_models.ipynb      # ARCH, GARCH, EGARCH, GJR-GARCH, HMM regimes
├── 04_var_backtesting.ipynb              # VaR, Expected Shortfall, Kupiec, Christoffersen, Diebold-Mariano
├── 05_hybrid_pipeline_final.ipynb        # AR-GJR-GARCH hybrid, regime-conditional risk, dashboard
│
├── data/                                 # Generated data files (created at runtime)
│   ├── nifty50_master.csv
│   ├── arima_residuals.csv
│   ├── arima_best_order.csv
│   ├── hmm_regimes.csv
│   └── ...
│
├── plots/                                # All generated figures
│
├── requirements.txt
└── README.md
```

---

## Techniques Covered

| Technique | Notebook | Purpose |
|---|---|---|
| Log-return computation | 01 | Stationarity, scale-free returns |
| ADF & KPSS tests | 01 | Unit root / stationarity confirmation |
| Jarque-Bera test | 01 | Non-normality (fat tails, skew) of returns |
| ACF / PACF analysis | 01, 02 | AR/MA order identification |
| ARIMA(p,0,q) | 02 | Conditional mean forecast |
| STL decomposition | 02 | Trend + seasonality extraction (log-price) |
| Exponential smoothing (SES/Holt/Holt-Winters) | 02 | Naive forecasting baselines |
| Engle ARCH-LM test | 01, 02, 03 | Confirm conditional heteroscedasticity |
| ARCH(q) | 03 | Baseline conditional variance model |
| GARCH(1,1) | 03 | Standard symmetric volatility model |
| EGARCH(1,1) | 03 | Log-variance asymmetric model |
| GJR-GARCH(1,1,1) | 03 | Threshold-asymmetric model; best fit, confirms leverage effect |
| News Impact Curve | 03 | Visualizes asymmetric variance response to shocks |
| HMM (3-state, Gaussian) | 03 | Regime detection on conditional volatility |
| Value at Risk (VaR) | 04 | Rolling 99%/95% downside risk |
| Expected Shortfall (ES) | 04 | Average loss beyond VaR (tail severity) |
| Kupiec POF test | 04 | VaR backtest — violation frequency |
| Christoffersen test | 04 | VaR backtest — violation independence |
| Diebold-Mariano test | 04 | Forecast accuracy comparison framework |
| AR(3) + GJR-GARCH(1,1,1) hybrid | 05 | Joint mean + variance model |
| Regime-conditional VaR | 05 | Risk metrics split by HMM-identified market state |

---

## Known Limitations

- The EGARCH(1,1) fit in notebook `03` was specified without an explicit asymmetric order term, so it does not produce an independent leverage estimate — the leverage effect finding relies on the GJR-GARCH asymmetry term only.
- The HMM's third (highest-volatility) regime is sparsely populated in the fitted sample; regime-conditional statistics for that state should be read as indicative rather than robust.
- The Diebold-Mariano section in notebook `04` demonstrates the test's mechanics on illustrative data rather than on the project's own model forecasts.
- Per-model rolling forecast RMSE/MAE was evaluated for GARCH(1,1) only; other volatility models are compared primarily via AIC/BIC and the downstream VaR backtests rather than individual forecast-error metrics.

---

## Setup

```bash
pip install -r requirements.txt
```

Run notebooks in order: `01` → `02` → `03` → `04` → `05`. Each notebook reads inputs from and writes outputs to `data/`, so earlier notebooks must be run first.

---

## Requirements

See `requirements.txt`.
