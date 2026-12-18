# Nifty 50 Volatility Regimes: Detection, Forecasting and Risk

AFTS project, NMIMS (M.Sc. Data Science). **Team:** Omer Raza, Arfeen Khan.
The December 2026 rebuild (look-ahead-free regimes, corrected VaR, 2018–2024 backtest; Notebook 06 and `src/`) is Omer Raza's work.

Daily Nifty 50 (`^NSEI`) and India VIX (`^INDIAVIX`) from Yahoo Finance, 2010-01-05 → 2024-12-30 (3,678 trading days).

## Repository

| Notebook | Content |
|---|---|
| `01_data_collection_eda.ipynb` | Download/cache, returns, distribution, stationarity, ARCH effects |
| `02_classical_models.ipynb` | ARIMA grid search, STL, exponential smoothing (baselines) |
| `03_garch_volatility_models.ipynb` | ARCH, GARCH, EGARCH(1,1,1), GJR-GARCH; leverage test; rolling 1-step variance forecasts for all models (2024 test year) |
| `04_var_backtesting.ipynb` | VaR/ES (standardised t), Kupiec, Christoffersen, conditional coverage, Diebold–Mariano (2024 test year) |
| `06_regime_rebuild.ipynb` | Walk-forward HMM regimes (K = 2/3/4), validation, 2018–2024 VaR backtest and forecast comparison by regime |
| `05_hybrid_pipeline_final.ipynb` | AR(3)–GJR-GARCH pipeline as of the last data day; dashboard; results summary loaded from saved outputs |

`src/risk.py` (VaR/ES, backtests, losses, DM), `src/forecasting.py` (rolling forecasts without look-ahead), `src/regimes.py` (walk-forward HMM, filtered probabilities).

**Run order:** 01 → 02 → 03 → 04 → 06 → 05 (05 uses the K chosen in 06 via `src/regimes.SELECTED_K` and, if present, the 06 summary files). Run from the repository root. 06 takes about 12 minutes.

## Key results

Every number below is printed by the notebook named in the "Source" column and saved in `data/`.

### Return series (01)
| Statistic | Value |
|---|---|
| Annualised mean / volatility | 10.33% / 16.85% |
| Skewness / excess kurtosis | −0.93 / 13.58 |
| Jarque–Bera | rejects normality (p ≈ 0) |
| ADF / KPSS on log-returns | stationary |
| Ljung–Box on squared returns | strong ARCH effects |

### In-sample volatility models, training sample 2010–2023 (03, `data/garch_model_comparison.csv`)
All models: AR(3) mean, standardised Student-t errors.

| Model | AIC | BIC | ν | Persistence |
|---|---|---|---|---|
| EGARCH(1,1,1) | **9080.55** | **9135.79** | 8.84 | 0.9733 (β) |
| GJR-GARCH(1,1,1) | 9093.17 | 9148.41 | 8.85 | 0.9713 (α+γ/2+β) |
| GARCH(1,1) | 9181.85 | 9230.96 | 7.74 | 0.9836 (α+β) |
| ARCH(10) | 9223.16 | 9321.37 | 7.37 | 0.7195 (Σα) |

**Leverage effect:** EGARCH γ = −0.114 (p = 4.5e−15); GJR γ = 0.147 (p = 7.2e−10). In the GJR fit α = 0 (at its bound), so positive shocks add essentially no variance.

### Out-of-sample, 2024 test year (252 days; 03, 04)
| Model | QLIKE | MSE (var vs r²) | 99% VaR viol. (exp. 2.5) | 95% VaR viol. (exp. 12.6) |
|---|---|---|---|---|
| GARCH(1,1) | **0.7400** | 7.10 | 4 | 18 |
| EGARCH(1,1,1) | 0.8383 | **7.00** | 6 | 15 |
| GJR-GARCH(1,1,1) | 0.8770 | 7.30 | 5 | 17 |

No pairwise DM difference is significant (all p > 0.16, QLIKE and MSE). No VaR series is rejected by Kupiec, independence or conditional coverage at 5% (EGARCH 99% Kupiec p = 0.061). One calm year gives these tests little power.

### Walk-forward regimes, 2013–2024 (06)
| K | OOS predictive log-lik | Returns-only OOS log-lik | Min state share | Switches/yr |
|---|---|---|---|---|
| 2 | −3348.8 | −4020.0 | 26.1% | 3.4 |
| 3 | −2504.3 | −3990.0 | 19.3% | 8.8 |
| **4** | **−1784.8** | **−3916.4** | 9.7% | 12.7 |

K = 4 is selected by a rule fixed in advance (best out-of-sample predictive likelihood among K with every state ≥ 5% of days and median expected duration ≥ 5 days); BIC also prefers K = 4 at every refit.

| Regime | Days | Median VIX | Median **next-21-day** realised vol |
|---|---|---|---|
| Calm | 1,349 | 13.5 | 10.9% |
| Normal | 811 | 16.7 | 12.8% |
| Elevated | 499 | 20.3 | 15.8% |
| Stressed | 286 | 26.65 | 18.3% |

* Stressed state active on/before: China Black Monday (24 Aug 2015), COVID (6 days before the WHO declaration), Russia–Ukraine (24 Feb 2022), 2024 election result. **Not** flagged: Taper Tantrum anchor (22 May 2013) and IL&FS/DHFL sell-off (21 Sep 2018) within 30 trading days.
* Against a "VIX ≥ 20" rule: similar separation of future volatility (forward-RV ratio 1.47 vs 1.48), but the HMM flags half as many days (9.7% vs 19.6%) and switches far less (2.4 vs 9.4 per year). Agreement 89.9%, Cohen κ = 0.60.

### VaR backtest and forecast comparison, 2018–2024 (1,722 days incl. COVID; 06)
| Model | 99% viol. (exp. 17.2) | Kupiec p | CC p | 95% viol. (exp. 86.1) | Kupiec p | QLIKE |
|---|---|---|---|---|---|---|
| GARCH(1,1) | 27 | 0.029 | 0.068 | 104 | 0.055 | 0.8313 |
| EGARCH(1,1,1) | 26 | 0.048 | 0.095 | 99 | 0.163 | 0.8146 |
| GJR-GARCH(1,1,1) | 26 | 0.048 | 0.095 | 95 | 0.333 | **0.8083** |

* **99% VaR is too low for all three models.** The excess is concentrated in the Stressed regime (7, 8 and 7 violations vs 2.0 expected over 195 days); in the Calm regime the 99% VaR is on target (5–7 vs 6.8).
* **Forecast accuracy:** no significant overall difference (DM, QLIKE and MSE). In the Normal regime EGARCH and GJR beat GARCH(1,1) on QLIKE (p = 0.006, 0.001); after a Bonferroni correction for the 12 QLIKE tests only GJR vs GARCH remains significant.

### Current risk, as of 2024-12-30 (05)
AR(3)–GJR-GARCH, ν = 7.62: 1-day 99% VaR **2.37%**, 95% VaR 1.51%, 99% ES 2.95%; 22-day-ahead volatility forecast 15.07% (annualised); regime **Calm** (filtered probability 99.8%).

### Baselines (02, `data/classical_metrics.csv`)
ARIMA(3,0,4) 1-step return forecasts in 2024: RMSE 0.8965, MAE 0.6115 (% units), slightly *worse* than a zero forecast (0.8870 / 0.6051); directional accuracy 48.4% vs 55.6% up-days. Daily returns are essentially unpredictable in the mean, which is why the project focuses on volatility.

## Known limitations
* **Pilot scale.** One index, one data source, daily data. Squared returns are a noisy variance proxy (QLIKE/MSE rankings are still consistent, Patton 2011), and there is no intraday realised volatility.
* **Few tail events.** 99% VaR tests by regime rely on ≈2 expected violations per regime; per-regime p-values indicate direction only. 2018–2024 includes one major crash (COVID), which drives much of the evidence.
* **Multiple testing.** Many DM comparisons (overall and by regime); only the GJR-vs-GARCH result in the Normal regime survives Bonferroni.
* **Regime model.** VIX is an input feature, so "VIX by regime" is partly circular (forward realised volatility is the non-circular check). The HMM is no more informative than a VIX ≥ 20 rule on forward volatility; its advantage is stability. Regime switching between neighbouring states is frequent (12.7/yr at K = 4).
* **Model choice in 05.** GJR is used for the pipeline because it is in a statistical tie for best out-of-sample QLIKE and has analytic multi-step forecasts; EGARCH has the better in-sample AIC.
* **Price band in 05** is approximate (sum of variance forecasts; ignores AR autocorrelation, t tails and parameter uncertainty).
* **Holt–Winters** (02) reports optimiser non-convergence; its RMSE differs between environments (1618.33 in the original run, 1457.96 here), so treat it as unstable.
* **Version note.** The original notebook 02 was executed in a different conda environment (`CWH`) from 03–05 (`timeseries`).

## Changelog (Dec 2026 repairs)
1. **VaR/ES quantile bug:** `arch`'s Student-t is standardised; the code used raw-t quantiles, making VaR/ES ≈ 12–16% too wide (e.g. 2024 GJR 99% violations 3 → 5; 95% 9 → 17; current 99% VaR 2.750% → 2.367%).
2. **Regimes rebuilt** (06): no full-sample GARCH features, no smoothed labels, K chosen out of sample. The old "3-state" HMM had one state with a single day (23 Mar 2020).
3. **Christoffersen** no longer returns N/A without consecutive violations (xlogy); joint conditional-coverage test added.
4. **2018–2024 backtest** with a regime split (06) replaces the regime analysis on the 2024 test year that used look-ahead labels.
5. **EGARCH** now includes the asymmetric term (`o=1`); it becomes the best model by AIC. ARCH(q) now uses Student-t errors like the other models.
6. **Forecasts stored for all models**; QLIKE/MSE; **DM on real forecast errors** (previously placeholder errors), Newey–West + HLN.
7. **Notebook 05:** removed the hard-coded placeholder "Test RMSE" panel; fixed the price confidence band; fixed the GARCH(1,1) AIC in the summary table (it showed the GJR value); all table values now loaded from files; retitled AR(3)–GJR-GARCH.
8. **Notebook 02:** STL trend/seasonal strength labels were swapped (now F_T = 0.975, F_S = 0.008); directional accuracy was off by one day; zero-forecast benchmark added.
9. **Notebook 01:** duplicate `savefig`, empty-download check, synthetic-data warning (not re-executed; outputs unchanged).

## Environment
Original runs: Windows 11, Python 3.12, see `requirements.txt`. The rebuild was executed with numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2 (other packages identical). HMM fits use `random_state` 0–4 and keep the best likelihood; `arch` fits are deterministic.
