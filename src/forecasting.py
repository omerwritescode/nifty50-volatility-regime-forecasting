"""Rolling (expanding-window) one-step forecasts from arch models, with no look-ahead.

At each refit date i the model is estimated on observations [0, i) only
(`fit(last_obs=i)`). One-step forecasts for the next `refit_every` days are then
produced with those fixed parameters, each using data up to its own origin only.
"""
import numpy as np
import pandas as pd
from arch import arch_model

# The three volatility specifications compared throughout (AR(3) mean, standardised t).
SPECS = {
    'GARCH(1,1)':       dict(vol='GARCH', p=1, q=1),
    'EGARCH(1,1,1)':    dict(vol='EGARCH', p=1, o=1, q=1),   # o=1: asymmetric term included
    'GJR-GARCH(1,1,1)': dict(vol='GARCH', p=1, o=1, q=1),
}


def make_model(r, spec, ar_lags=3):
    return arch_model(r, mean='AR', lags=ar_lags, dist='t', **spec)


def rolling_one_step(r, spec, start_idx, end_idx=None, refit_every=1, ar_lags=3):
    """Return a DataFrame indexed by TARGET date with columns
    mu, sigma2, nu, refit_date (the last observation used in estimation).

    r          : pd.Series of returns in % (full sample)
    start_idx  : integer position of the first target day
    end_idx    : integer position one past the last target day (default: len(r))
    """
    end_idx = len(r) if end_idx is None else end_idx
    am = make_model(r, spec, ar_lags)
    rows = []
    for i in range(start_idx, end_idx, refit_every):
        res = am.fit(last_obs=i, disp='off', show_warning=False)
        stop = min(i + refit_every, end_idx)
        # origins i-1 ... stop-2 forecast targets i ... stop-1
        fc = res.forecast(horizon=1, start=i - 1, reindex=False)
        mu = fc.mean.iloc[: stop - i, 0].values
        s2 = fc.variance.iloc[: stop - i, 0].values
        nu = res.params.get('nu', np.nan)
        for k in range(stop - i):
            rows.append((r.index[i + k], mu[k], s2[k], nu, r.index[i - 1]))
    out = pd.DataFrame(rows, columns=['date', 'mu', 'sigma2', 'nu', 'refit_date']).set_index('date')
    return out
