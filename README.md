# Nifty 50 Volatility Regimes: Detection, Forecasting and Risk

AFTS project, NMIMS (M.Sc. Data Science). **Team:** Omer Raza, Arfeen Khan.
The December 2026 rebuild (look-ahead-free regimes, corrected VaR, 2018–2024 backtest; Notebook 06 and `src/`) and the explainable anomaly-detection extension (Notebooks 07–09) are Omer Raza's work.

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
| `07_anomaly_features.ipynb` | Past-only anomaly features (with leakage check); rolling-origin Isolation Forest (5 seeds) and GARCH standardised-residual detectors; alerts by regime and around events |
| `08_explanations_faithfulness.ipynb` | TreeSHAP explanations of IF alerts; deletion test vs random features; cross-seed and day-to-day stability; shift vs stable periods with block-bootstrap CIs |
| `09_detector_comparison.ipynb` | Autoencoder, kNN and robust-Mahalanobis detectors; exact interventional Shapley for all detectors; TreeSHAP vs exact Shapley on IF; faithfulness, stability and drift effects by detector |

`src/risk.py` (VaR/ES, backtests, losses, DM), `src/forecasting.py` (rolling forecasts without look-ahead), `src/regimes.py` (walk-forward HMM, filtered probabilities), `src/anomaly.py` (features, IF detector, TreeSHAP, deletion test, stability, block bootstrap), `src/detectors.py` (autoencoder, kNN, MCD, exact interventional Shapley, cached rolling runs).

**Run order:** 01 → 02 → 03 → 04 → 06 → 05 → 07 → 08 → 09 (05 uses the K chosen in 06 via `src/regimes.SELECTED_K`; 07–09 use the walk-forward regimes from 06; 09 also uses 08's TreeSHAP cache). Run from the repository root. 06 takes about 12 minutes, 07 about 2–3 minutes, 08 about 10 minutes and 09 about 25 minutes on first run (results cached in `data/phase2_cache/` and `data/phase2b_cache/`, which are not version-controlled).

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

### Phase 2 pilot: explainable anomaly detection under regime shifts (07, 08)
**Question:** do post-hoc explanations of an unsupervised anomaly detector stay faithful and stable around volatility-regime shifts (concept drift)? Hypotheses, metrics and conditions were written down in Notebook 08 before any results were computed.

*Setup.* 9 past-only daily features (leakage check passed); detectors refit on rolling 756-day windows, scoring 2,418 days (2015-03 → 2024-12). IF alert rate 5.8% (majority of 5 seeds; mean seed Jaccard 0.94); GARCH |z| 5.1%.

| Detector | Alert rate: Calm | Normal | Elevated | Stressed |
|---|---|---|---|---|
| Isolation Forest | 0.9% | 2.4% | 5.5% | 41.7% |
| GARCH \|z\| | 3.3% | 6.1% | 6.2% | 9.2% |

IF flags unusual *market states*; the GARCH residual detector flags returns that are unusual *given the forecast volatility*. They rarely agree (Jaccard 0.13).

*Faithfulness and stability of TreeSHAP on IF alerts (699 seed × day cases).*
* Removing the top-ranked features lowers the anomaly score more than removing random ones in **100%** of cases (mean deletion gain 0.241); the single top feature accounts for 13.3% of the total fall vs 4.8% for a random feature.
* **H1 not supported:** deletion gain, shift vs stable +0.010 [−0.053, +0.053]; event vs stable −0.028 [−0.097, +0.033] (95% block-bootstrap CIs).
* **H2 contradicted:** cross-seed attribution agreement is *higher* in shift windows (+0.045 [+0.028, +0.060], all days); on alert days only +0.035 [−0.000, +0.058]. Likely reason: calm days have small, noisily ranked attributions.
* **Exploratory:** faithfulness is lower when ≥3 features are outside the training range (−0.091 [−0.129, −0.008]), but this vanishes after controlling for anomaly score (coef −0.010, SE 0.020). The most extreme anomalies (mostly Mar–Apr 2020) are explained less faithfully; this fits the redundancy among correlated volatility features.
* Around shifts, the explanations move from the VIX *level* (mean attribution 0.890 → 0.494) to its 5-day *change* (0.175 → 0.460).

### Phase 2b: does it hold across detectors and explainers? (09)
Three more detectors on the same features and windows: an autoencoder (5 seeds; threshold from a held-out 20% of each window), kNN distance and robust Mahalanobis (MCD). All are explained with **exact interventional Shapley values** (all 512 coalitions, 50 training rows as background). The analysis plan was written before any explanation result was computed.

| Detector | Alert rate | Calm / Stressed | Deletion gain | > 0 | Top-1 vs random-1 share | Shift − stable (95% CI) |
|---|---|---|---|---|---|---|
| Isolation Forest | 5.8% | 0.9% / 41.7% | 0.240 | 100% | 0.133 vs 0.048 | +0.010 [−0.051, +0.053] |
| Autoencoder | 11.1% | 4.0% / 45.0% | 0.460 | 99.8% | 0.370 vs −0.085 | +0.044 [−0.049, +0.137] |
| kNN | 8.6% | 2.0% / 49.1% | 0.413 | 100% | 0.255 vs −0.001 | −0.024 [−0.088, +0.020] |
| Robust Mahalanobis | 5.5% | 2.3% / 33.5% | 0.185 | 76.7% | 0.058 vs −0.071 | −0.014 [−0.214, +0.151] |

* **The null for H1 holds for all four detectors** (all eight shift/event intervals include zero).
* **The explainer did not matter for IF:** TreeSHAP and exact Shapley agree (mean Spearman 0.99; same top feature 96%; deletion gain 0.241 vs 0.240).
* **The deletion test is not neutral across detectors:** for the autoencoder and MCD, replacing a random feature with its median *raises* the score on average (off-manifold inputs), so cross-detector faithfulness gaps reflect the test as well as the explanations.
* **Drift-specific effect for the autoencoder only:** with ≥3 features outside the training range, AE faithfulness falls even after controlling for anomaly extremeness (−0.083, s.e. 0.028; log-score version −0.150, s.e. 0.052). For IF and kNN the gap disappears once extremeness is controlled for; for MCD it is imprecise. Based mainly on March–April 2020.
* **The 08 stability result was IF-specific:** AE cross-seed agreement shows no shift effect (−0.021 [−0.092, +0.046]); 1 of 12 stability comparisons excludes zero, about what chance would give.
* **Detectors explain the same day differently:** attribution agreement on shared alerts is 0.88 for IF–kNN but 0.61–0.71 for other pairs; the most-blamed feature ranges from GJR conditional vol (MCD, 46% of alerts) to drawdown and VIX level (AE, 23% and 22%).

## Known limitations
* **Pilot scale.** One index, one data source, daily data. Squared returns are a noisy variance proxy (QLIKE/MSE rankings are still consistent, Patton 2011), and there is no intraday realised volatility.
* **Few tail events.** 99% VaR tests by regime rely on ≈2 expected violations per regime; per-regime p-values indicate direction only. 2018–2024 includes one major crash (COVID), which drives much of the evidence.
* **Multiple testing.** Many DM comparisons (overall and by regime); only the GJR-vs-GARCH result in the Normal regime survives Bonferroni.
* **Regime model.** VIX is an input feature, so "VIX by regime" is partly circular (forward realised volatility is the non-circular check). The HMM is no more informative than a VIX ≥ 20 rule on forward volatility; its advantage is stability. Regime switching between neighbouring states is frequent (12.7/yr at K = 4).
* **Model choice in 05.** GJR is used for the pipeline because it is in a statistical tie for best out-of-sample QLIKE and has analytic multi-step forecasts; EGARCH has the better in-sample AIC.
* **Price band in 05** is approximate (sum of variance forecasts; ignores AR autocorrelation, t tails and parameter uncertainty).
* **Holt–Winters** (02) reports optimiser non-convergence; its RMSE differs between environments (1618.33 in the original run, 1457.96 here), so treat it as unstable.
* **Phase 2 pilot scope.** One detector family (IF), one explainer (TreeSHAP), one deletion baseline (training median, which creates out-of-distribution feature combinations), correlated features, 66–72 alert days in stable periods, and shift windows defined by this project's own regime model. Results are descriptive evidence for a research question, not a general claim about explanation methods.
* **Phase 2b.** Median-replacement deletion favours detectors whose score is roughly monotone per feature; small, untuned autoencoder; one background sample per window; kNN and MCD are deterministic (day-to-day stability only); many comparisons.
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
9. **Phase 2 (new):** Notebooks 07–09, `src/anomaly.py`, `src/detectors.py`.
10. **Notebook 01:** duplicate `savefig`, empty-download check, synthetic-data warning (not re-executed; outputs unchanged).

## Environment
Original runs: Windows 11, Python 3.12, see `requirements.txt`. The rebuild was executed with numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2 (other packages identical). HMM fits use `random_state` 0–4 and keep the best likelihood; `arch` fits are deterministic.
