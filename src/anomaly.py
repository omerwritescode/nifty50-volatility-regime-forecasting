"""Phase 2: unsupervised anomaly detection on Nifty 50 daily features, post-hoc explanations
and their faithfulness/stability around volatility-regime shifts.

Everything here is past-only: features at day t use data up to the close of day t, detectors
are fitted on a trailing window that ends before the days they score.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest

from src.forecasting import SPECS, rolling_one_step

FEATURES = ['abs_ret', 'rv5', 'rv21', 'down_semivol21', 'drawdown252',
            'garch_z', 'garch_sigma', 'vix', 'dvix5']

FEATURE_LABELS = {
    'abs_ret': '|return| (%)', 'rv5': '5-day realised vol', 'rv21': '21-day realised vol',
    'down_semivol21': '21-day downside semivol', 'drawdown252': 'drawdown from 252-day high',
    'garch_z': 'GJR standardised residual', 'garch_sigma': 'GJR conditional vol',
    'vix': 'India VIX', 'dvix5': '5-day log change in VIX',
}

# Same external anchor dates as Notebook 06.
EVENTS = {'Taper Tantrum': '2013-05-22', 'China Black Monday': '2015-08-24',
          'IL&FS/DHFL sell-off': '2018-09-21', 'WHO pandemic declaration': '2020-03-11',
          'Russia invades Ukraine': '2022-02-24', 'Election result': '2024-06-04'}

GARCH_START = 504          # first GJR fit uses ~2 years (2010-01 .. 2011-12)
GARCH_REFIT = 21
TRAIN_WINDOW = 756         # ~3 years
STEP = 21                  # score the next 21 days, then roll
IF_SEEDS = (0, 1, 2, 3, 4)
IF_TREES = 300
ALERT_Q = 0.95             # alert if score exceeds the training-window 95th percentile


# ----------------------------------------------------------------------------- features
def garch_inputs(master):
    r = master['log_ret'] * 100
    return rolling_one_step(r, SPECS['GJR-GARCH(1,1,1)'], start_idx=GARCH_START,
                            refit_every=GARCH_REFIT, ar_lags=3)


def build_features(master, garch_fc):
    """Daily past-only feature matrix. garch_fc: output of garch_inputs (one-step forecasts made
    at t-1 for day t, from parameters estimated on data before the last refit)."""
    r = master['log_ret'] * 100
    p = master['price']
    vix = master['vix'].ffill()
    f = pd.DataFrame(index=master.index)
    f['abs_ret'] = r.abs()
    f['rv5'] = np.sqrt((r ** 2).rolling(5).mean() * 252)
    f['rv21'] = np.sqrt((r ** 2).rolling(21).mean() * 252)
    f['down_semivol21'] = np.sqrt((r.clip(upper=0) ** 2).rolling(21).mean() * 252)
    f['drawdown252'] = p / p.rolling(252).max() - 1
    g = garch_fc.reindex(master.index)
    f['garch_z'] = (r - g['mu']) / np.sqrt(g['sigma2'])
    f['garch_sigma'] = np.sqrt(g['sigma2'] * 252)
    f['vix'] = vix
    f['dvix5'] = np.log(vix / vix.shift(5))
    return f[FEATURES].dropna()


# ----------------------------------------------------------------------------- detectors
def windows(n, start, train=TRAIN_WINDOW, step=STEP):
    """Yield (train_slice, test_slice) as integer ranges over a feature matrix of length n."""
    for i in range(start, n, step):
        yield slice(i - train, i), slice(i, min(i + step, n))


def fit_if(Xtr, seed):
    return IsolationForest(n_estimators=IF_TREES, random_state=seed).fit(Xtr)


def if_score(model, X):
    """Anomaly score: higher = more anomalous."""
    return -model.score_samples(X)


# ----------------------------------------------------------------------------- explanations
def treeshap_anomaly(explainer, X):
    """TreeSHAP attributions oriented towards ANOMALY (sign flipped: shap explains path length,
    where larger = more normal). Positive value = feature pushes the day towards 'anomalous'."""
    return -np.asarray(explainer.shap_values(X))


def deletion_curves(model, x, phi, baseline, n_random=100, rng=None):
    """Deletion test for one Isolation Forest instance (see deletion_curves_fn)."""
    return deletion_curves_fn(lambda R: if_score(model, R), x, phi, baseline, n_random=n_random, rng=rng)


def deletion_curves_fn(score_fn, x, phi, baseline, n_random=100, rng=None):
    """Deletion test for one instance and any anomaly-score function (higher = more anomalous).
    Replace the top-k features (ranked by anomaly attribution phi) with the training median and
    record the drop in anomaly score, for k = 1..d. Compare with the mean drop over n_random
    random k-subsets. Returns dict with arrays drop_top[k-1], drop_rand[k-1], drop_all."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = x.size
    order = np.argsort(-phi)
    rows = []
    for k in range(1, d + 1):
        z = x.copy(); z[order[:k]] = baseline[order[:k]]; rows.append(z)
    for k in range(1, d):
        for _ in range(n_random):
            idx = rng.permutation(d)[:k]
            z = x.copy(); z[idx] = baseline[idx]; rows.append(z)
    rows = np.vstack([x[None, :]] + rows)
    s = score_fn(rows)
    s0, s_top = s[0], s[1:d + 1]
    s_rand = s[d + 1:].reshape(d - 1, n_random)
    drop_top = s0 - s_top
    drop_rand = np.append(s0 - s_rand.mean(1), drop_top[-1])   # k = d: all replaced in both
    return {'drop_top': drop_top, 'drop_rand': drop_rand, 'drop_all': drop_top[-1]}


def deletion_summary(curves):
    """Per-instance scalar summaries of a deletion curve (k = 1..d-1, normalised by drop_all)."""
    da = curves['drop_all']
    if not np.isfinite(da) or da <= 0:
        return {'deletion_gain': np.nan, 'top1_share': np.nan, 'rand1_share': np.nan}
    t, r = curves['drop_top'][:-1] / da, curves['drop_rand'][:-1] / da
    return {'deletion_gain': float(np.mean(t - r)), 'top1_share': float(t[0]), 'rand1_share': float(r[0])}


def rank_corr(a, b):
    return spearmanr(a, b).statistic


# ----------------------------------------------------------------------------- conditions
def condition_masks(dates, regimes, stress_state, half_width=10):
    """Boolean Series over `dates`:
       shift  : within ±half_width trading days of an entry into / exit from the stress state
                (walk-forward filtered labels)
       event  : within ±half_width trading days of an EVENTS anchor
       stable : neither"""
    lab = regimes['state'].reindex(dates)
    is_s = (lab == stress_state).astype(int)
    change = is_s.diff().fillna(0) != 0
    pos = np.arange(len(dates))
    near = np.zeros(len(dates), bool)
    for c in pos[change.values]:
        near[max(c - half_width, 0): c + half_width + 1] = True
    ev = np.zeros(len(dates), bool)
    for d in EVENTS.values():
        c = dates.searchsorted(pd.Timestamp(d))
        if 0 < c < len(dates):
            ev[max(c - half_width, 0): c + half_width + 1] = True
    out = pd.DataFrame({'shift': near, 'event': ev}, index=dates)
    out['stable'] = ~(out['shift'] | out['event'])
    return out


def block_bootstrap_diff(values, mask_a, mask_b, block=21, n_boot=2000, seed=0):
    """Moving-block bootstrap over the daily timeline for mean(values[A]) - mean(values[B]).
    values may contain NaN (days where the metric is undefined, e.g. non-alert days)."""
    v = np.asarray(values, float); a = np.asarray(mask_a, bool); b = np.asarray(mask_b, bool)
    n = v.size
    rng = np.random.default_rng(seed)
    starts_max = n - block
    def stat(idx):
        va, vb = v[idx][a[idx]], v[idx][b[idx]]
        va, vb = va[np.isfinite(va)], vb[np.isfinite(vb)]
        if va.size == 0 or vb.size == 0:
            return np.nan
        return va.mean() - vb.mean()
    est = stat(np.arange(n))
    nb = int(np.ceil(n / block))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, starts_max + 1, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:n]
        boots[i] = stat(idx)
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {'diff': est, 'ci_low': lo, 'ci_high': hi,
            'n_A': int(np.isfinite(v[a]).sum()), 'n_B': int(np.isfinite(v[b]).sum())}


# ----------------------------------------------------------------------------- per-seed explanation run
def explain_seed(F, S, seed, n_random=100):
    """Re-fit the seed's Isolation Forests on the same rolling windows as Notebook 07, check that the
    scores are identical, then compute TreeSHAP anomaly attributions for every scored day and the
    deletion test for every day this seed flags. Also records the number of features outside the
    training window's [min, max] range (a label-free measure of drift)."""
    import shap
    Xv = F.values
    d = Xv.shape[1]
    phi_all, oor_all, dates = [], [], []
    del_rows = []
    max_score_diff = 0.0
    for tr, te in windows(len(F), TRAIN_WINDOW):
        mdl = fit_if(Xv[tr], seed)
        a = if_score(mdl, Xv[te])
        ref = S[f'if_s{seed}'].values[te.start - TRAIN_WINDOW: te.stop - TRAIN_WINDOW]
        max_score_diff = max(max_score_diff, float(np.max(np.abs(a - ref))))
        thr = np.quantile(if_score(mdl, Xv[tr]), ALERT_Q)
        ex = shap.TreeExplainer(mdl)
        phi = treeshap_anomaly(ex, Xv[te])
        lo, hi = Xv[tr].min(0), Xv[tr].max(0)
        oor = ((Xv[te] < lo) | (Xv[te] > hi)).sum(1)
        med = np.median(Xv[tr], 0)
        for j, ii in enumerate(range(te.start, te.stop)):
            if a[j] > thr:
                rng = np.random.default_rng(seed * 1_000_003 + ii)
                c = deletion_curves(mdl, Xv[ii], phi[j], med, n_random=n_random, rng=rng)
                row = {'date': F.index[ii], 'seed': seed, 'score': a[j], 'oor': int(oor[j]), **deletion_summary(c)}
                da = c['drop_all']
                for k in range(d):
                    row[f'top_{k+1}'] = c['drop_top'][k] / da if da > 0 else np.nan
                    row[f'rand_{k+1}'] = c['drop_rand'][k] / da if da > 0 else np.nan
                del_rows.append(row)
        phi_all.append(phi); oor_all.append(oor); dates.extend(F.index[te])
    return {'dates': pd.DatetimeIndex(dates), 'phi': np.vstack(phi_all), 'oor': np.concatenate(oor_all),
            'deletion': pd.DataFrame(del_rows), 'max_score_diff': max_score_diff}


def cached_explain_seed(F, S, seed, cache_dir='data/phase2_cache', n_random=100):
    """explain_seed with an on-disk cache (delete the folder to recompute from scratch)."""
    import os
    os.makedirs(cache_dir, exist_ok=True)
    f_npz, f_csv = f'{cache_dir}/seed{seed}.npz', f'{cache_dir}/seed{seed}_deletion.csv'
    if os.path.exists(f_npz) and os.path.exists(f_csv):
        z = np.load(f_npz, allow_pickle=False)
        return {'dates': pd.DatetimeIndex(z['dates'].astype('datetime64[ns]')), 'phi': z['phi'], 'oor': z['oor'],
                'deletion': pd.read_csv(f_csv, parse_dates=['date']), 'max_score_diff': float(z['max_score_diff'])}
    out = explain_seed(F, S, seed, n_random=n_random)
    np.savez_compressed(f_npz, dates=out['dates'].values.astype('datetime64[ns]'), phi=out['phi'],
                        oor=out['oor'], max_score_diff=out['max_score_diff'])
    out['deletion'].to_csv(f_csv, index=False)
    return out
