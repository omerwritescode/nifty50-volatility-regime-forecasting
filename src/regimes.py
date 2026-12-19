"""Walk-forward Gaussian-HMM volatility regimes with filtered (not smoothed) probabilities.

Features (both known at the close of day t):
    * daily log-return in %          (r_t)
    * log India VIX                   (log VIX_t; forward-filled on the 14 missing days)
At every refit date the features are z-scored with the mean/std of the training
window only, the HMM is estimated on that window only, and regime probabilities
for the following days come from the forward (filtering) recursion, which uses
data up to day t only. States are ordered by the variance of the return feature
(state 0 = calmest).
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from hmmlearn.hmm import GaussianHMM


def build_features(master):
    vix = master['vix'].ffill()
    feats = pd.DataFrame({'ret': master['log_ret'] * 100, 'log_vix': np.log(vix)},
                         index=master.index)
    return feats.dropna()


def _fit_one(X, K, seed, n_iter=500, tol=1e-4, warm=None):
    if warm is None:
        m = GaussianHMM(K, covariance_type='full', n_iter=n_iter, tol=tol, random_state=seed)
    else:
        m = GaussianHMM(K, covariance_type='full', n_iter=n_iter, tol=tol,
                        random_state=seed, init_params='')
        m.startprob_ = warm.startprob_.copy(); m.transmat_ = warm.transmat_.copy()
        m.means_ = warm.means_.copy(); m.covars_ = warm.covars_.copy()
    m.fit(X)
    return m, m.score(X)


def fit_hmm(X, K, seeds=(0, 1, 2, 3, 4), warm=None):
    """Best-likelihood GaussianHMM over several random starts (plus an optional warm start)."""
    best, best_ll = None, -np.inf
    cands = [(s, None) for s in seeds] + ([(0, warm)] if warm is not None else [])
    for s, w in cands:
        try:
            m, ll = _fit_one(X, K, s, warm=w)
        except Exception:
            continue
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    return best, best_ll


def state_order(model):
    """Permutation that sorts states by the variance of feature 0 (returns), ascending."""
    return np.argsort(model.covars_[:, 0, 0])


def forward_filter(model, X, return_loglik=False):
    """Filtered state probabilities P(S_t | X_1..X_t) for every row of X.
    With return_loglik=True also returns log p(X_t | X_1..X_{t-1}) for each t
    (the one-step-ahead predictive log-density, used for out-of-sample K selection)."""
    K = model.n_components
    logB = np.column_stack([multivariate_normal(model.means_[k], model.covars_[k],
                                                allow_singular=True).logpdf(X) for k in range(K)])
    logA = np.log(model.transmat_ + 1e-300)
    la = np.log(model.startprob_ + 1e-300) + logB[0]
    out = np.empty_like(logB)
    pred_ll = np.empty(len(X))
    pred_ll[0] = logsumexp(la)
    out[0] = la - pred_ll[0]
    for t in range(1, len(X)):
        la = logsumexp(out[t - 1][:, None] + logA, axis=0) + logB[t]
        pred_ll[t] = logsumexp(la)
        out[t] = la - pred_ll[t]
    return (np.exp(out), pred_ll) if return_loglik else np.exp(out)


def walk_forward(feats, K, first_target, refit_every=21, seeds=(0, 1, 2, 3, 4)):
    """Walk-forward regime probabilities.

    feats        : DataFrame from build_features
    first_target : integer position of the first day to label (needs a training window before it)
    Returns (probs, diag):
        probs : DataFrame [p0..p{K-1}, pred_loglik, state] indexed by date (filtered, ordered states;
                pred_loglik = out-of-sample one-step predictive log-density of that day's features;
                pred_loglik_ret = the same for the return feature alone)
        diag  : DataFrame of per-refit diagnostics (BIC, log-lik, expected durations, ...)
    """
    Xall = feats.values
    n = len(Xall)
    prob_rows, diag_rows = [], []
    warm = None
    for i in range(first_target, n, refit_every):
        mu, sd = Xall[:i].mean(0), Xall[:i].std(0)
        Z = (Xall - mu) / sd                    # scaling uses training data only
        model, ll = fit_hmm(Z[:i], K, seeds=seeds, warm=warm)
        warm = model
        order = state_order(model)
        stop = min(i + refit_every, n)
        filt, pll = forward_filter(model, Z[:stop], return_loglik=True)   # past data only
        filt = filt[:, order]
        jac = np.log(sd).sum()        # density of raw features = density of z / prod(sd)
        # returns-only predictive density: mixture over states of the return marginal, weights =
        # one-step-ahead state probabilities P(S_t | data to t-1)
        filt_raw = forward_filter(model, Z[:stop])
        pred_w = filt_raw[i - 1:stop - 1] @ model.transmat_
        m0 = model.means_[:, 0]; s0 = np.sqrt(model.covars_[:, 0, 0])
        zr = Z[i:stop, 0][:, None]
        dens = np.exp(-0.5 * ((zr - m0) / s0) ** 2) / (np.sqrt(2 * np.pi) * s0)
        pll_ret = np.log((pred_w * dens).sum(1)) - np.log(sd[0])
        for j, t in enumerate(range(i, stop)):
            prob_rows.append((feats.index[t], *filt[t], pll[t] - jac, pll_ret[j]))
        P = model.transmat_[np.ix_(order, order)]
        diag_rows.append({
            'refit_date': feats.index[i - 1], 'n_train': i, 'loglik': ll, 'bic': model.bic(Z[:i]),
            **{f'dur_{k}': 1.0 / max(1 - P[k, k], 1e-12) for k in range(K)},
            **{f'ret_sd_{k}': np.sqrt(model.covars_[order[k], 0, 0]) * sd[0] for k in range(K)},
            **{f'logvix_mean_{k}': model.means_[order[k], 1] * sd[1] + mu[1] for k in range(K)},
        })
    probs = pd.DataFrame(prob_rows, columns=['date'] + [f'p{k}' for k in range(K)] + ['pred_loglik', 'pred_loglik_ret']).set_index('date')
    probs['state'] = probs[[f'p{k}' for k in range(K)]].values.argmax(1)
    return probs, pd.DataFrame(diag_rows).set_index('refit_date')


# Number of regimes chosen in Notebook 06 (out-of-sample predictive likelihood subject to
# occupancy/persistence requirements). Notebook 06 asserts that its selection matches this value.
SELECTED_K = 4


def state_names(K):
    return {2: ['Calm', 'Stressed'],
            3: ['Calm', 'Elevated', 'Stressed'],
            4: ['Calm', 'Normal', 'Elevated', 'Stressed']}[K]


STATE_NAMES = state_names(SELECTED_K)


def state_colors(K):
    """Consistent regime colours across notebooks (calm = green ... stressed = red)."""
    return {2: ['#16a34a', '#dc2626'], 3: ['#16a34a', '#d97706', '#dc2626'],
            4: ['#16a34a', '#2563eb', '#d97706', '#dc2626']}[K]
