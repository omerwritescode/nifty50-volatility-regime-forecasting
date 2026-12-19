"""Risk metrics and forecast-evaluation tests used across notebooks 03-06.

Conventions
-----------
* Returns are in percent (log-return x 100), as in the notebooks.
* VaR and ES are reported as positive losses (in %).
* `arch` models fitted with dist='t' use the *standardised* Student-t
  (unit variance). Its quantiles are the raw-t quantiles scaled by
  sqrt((nu-2)/nu). Using scipy's raw t quantile with arch's sigma makes
  VaR/ES too wide by sqrt(nu/(nu-2)) (about 13.7% at nu = 8.85).
"""
import numpy as np
from scipy import stats
from scipy.special import xlogy


# ----------------------------------------------------------------------------
# VaR / ES under a standardised Student-t
# ----------------------------------------------------------------------------
def std_t_ppf(alpha, nu):
    """Quantile of the unit-variance Student-t with nu degrees of freedom."""
    nu = np.asarray(nu, dtype=float)
    return stats.t.ppf(alpha, nu) * np.sqrt((nu - 2.0) / nu)


def var_es_std_t(mu, sigma, nu, alpha):
    """One-step VaR and ES (positive losses) for r = mu + sigma * z,
    z ~ standardised Student-t(nu). alpha is the tail probability (0.01 for 99% VaR)."""
    mu, sigma, nu = (np.asarray(x, dtype=float) for x in (mu, sigma, nu))
    tq = stats.t.ppf(alpha, nu)
    scale = np.sqrt((nu - 2.0) / nu)
    var = -(mu + sigma * scale * tq)
    # ES of the raw t lower tail: -E[T | T < tq] = pdf(tq)/alpha * (nu + tq^2)/(nu - 1)
    es_raw = stats.t.pdf(tq, nu) / alpha * (nu + tq ** 2) / (nu - 1.0)
    es = -mu + sigma * scale * es_raw
    return var, es


def var_es_raw_t_legacy(mu, sigma, nu, alpha):
    """The ORIGINAL (incorrect) formula from notebooks 04/05: raw-t quantile with
    arch's sigma. Kept only to show the size of the bug."""
    mu, sigma, nu = (np.asarray(x, dtype=float) for x in (mu, sigma, nu))
    tq = stats.t.ppf(alpha, nu)
    var = -(mu + tq * sigma)
    es = -(mu - sigma * stats.t.pdf(tq, nu) / alpha * (nu + tq ** 2) / (nu - 1.0))
    return var, es


# ----------------------------------------------------------------------------
# VaR backtests
# ----------------------------------------------------------------------------
def kupiec_pof(violations, alpha):
    """Kupiec (1995) proportion-of-failures LR test. Works for N = 0 via xlogy."""
    v = np.asarray(violations, dtype=bool)
    T, N = v.size, int(v.sum())
    p_hat = N / T
    ll0 = xlogy(T - N, 1 - alpha) + xlogy(N, alpha)
    ll1 = xlogy(T - N, 1 - p_hat) + xlogy(N, p_hat)
    LR = max(-2.0 * (ll0 - ll1), 0.0)
    return {'T': T, 'N': N, 'expected': alpha * T, 'rate_%': 100 * p_hat,
            'LR_pof': LR, 'p_pof': 1 - stats.chi2.cdf(LR, 1)}


def christoffersen_ind(violations):
    """Christoffersen (1998) independence LR test (first-order Markov).
    0*log(0) is treated as 0 (xlogy), so the test is defined when there are no
    back-to-back violations. With zero violations it is untestable (returns NaN)."""
    v = np.asarray(violations, dtype=int)
    prev, curr = v[:-1], v[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum()); n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum()); n11 = int(((prev == 1) & (curr == 1)).sum())
    if n01 + n11 == 0:
        return {'n00': n00, 'n01': n01, 'n10': n10, 'n11': n11, 'LR_ind': np.nan, 'p_ind': np.nan}
    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll1 = xlogy(n00, 1 - pi01) + xlogy(n01, pi01) + xlogy(n10, 1 - pi11) + xlogy(n11, pi11)
    LR = max(-2.0 * (ll0 - ll1), 0.0)
    return {'n00': n00, 'n01': n01, 'n10': n10, 'n11': n11,
            'LR_ind': LR, 'p_ind': 1 - stats.chi2.cdf(LR, 1)}


def var_backtest(losses, var, alpha):
    """Kupiec + Christoffersen independence + joint conditional coverage (chi2, 2 df).
    losses and var are positive-loss series of equal length."""
    viol = np.asarray(losses) > np.asarray(var)
    k = kupiec_pof(viol, alpha)
    c = christoffersen_ind(viol)
    LR_cc = k['LR_pof'] + c['LR_ind'] if np.isfinite(c['LR_ind']) else np.nan
    p_cc = 1 - stats.chi2.cdf(LR_cc, 2) if np.isfinite(LR_cc) else np.nan
    out = {**k, 'LR_ind': c['LR_ind'], 'p_ind': c['p_ind'], 'n11': c['n11'],
           'LR_cc': LR_cc, 'p_cc': p_cc}
    return out


# ----------------------------------------------------------------------------
# Volatility-forecast losses and Diebold-Mariano
# ----------------------------------------------------------------------------
def qlike(r2, h):
    """QLIKE loss in the form log(h) + r^2/h (Patton 2011; robust to the noisy
    squared-return proxy and defined when r^2 = 0)."""
    h = np.asarray(h, dtype=float)
    return np.log(h) + np.asarray(r2, dtype=float) / h


def mse_var(r2, h):
    """Squared error of a variance forecast against the squared-return proxy."""
    return (np.asarray(r2, dtype=float) - np.asarray(h, dtype=float)) ** 2


def newey_west_lrv(d, lags=None):
    """Bartlett-kernel long-run variance of d. Default bandwidth floor(4(n/100)^(2/9))."""
    d = np.asarray(d, dtype=float)
    n = d.size
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    u = d - d.mean()
    lrv = u @ u / n
    for j in range(1, lags + 1):
        w = 1 - j / (lags + 1)
        lrv += 2 * w * (u[j:] @ u[:-j]) / n
    return lrv, lags


def diebold_mariano(loss1, loss2, h=1, lags=None):
    """DM test of equal predictive accuracy with Newey-West variance and the
    Harvey-Leybourne-Newbold small-sample correction (t_{n-1} reference).
    Negative statistic -> model 1 has LOWER average loss. Two-sided p-value."""
    d = np.asarray(loss1, dtype=float) - np.asarray(loss2, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    lrv, used = newey_west_lrv(d, lags if lags is not None else None)
    if lrv <= 0:
        return {'mean_diff': d.mean(), 'DM': np.nan, 'p': np.nan, 'n': n, 'nw_lags': used}
    dm = d.mean() / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return {'mean_diff': d.mean(), 'DM': stat, 'p': p, 'n': n, 'nw_lags': used}
