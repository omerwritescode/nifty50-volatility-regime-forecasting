"""Phase 2b: additional unsupervised detectors and a common, exact explainer.

All detectors take RAW feature rows (the 9 features of src.anomaly) and return an anomaly score
(higher = more anomalous). Standardisation, where used, is fitted on the training window only.

Detectors
---------
IFDet   : Isolation Forest, 300 trees (identical to Notebook 07).
AEDet   : autoencoder (MLP 9-16-4-16-9, tanh), score = mean squared reconstruction error of the
          standardised features. Trained on the first 80% of each window; alert threshold from
          the held-out last 20%.
KNNDet  : mean distance to the k = 10 nearest training points (standardised features); training
          scores leave the point itself out.
MCDDet  : robust Mahalanobis distance (Minimum Covariance Determinant), standardised features.

Explainer
---------
exact_interventional_shapley: exact Shapley values of the game
    v(S) = mean_b f(x_S, b_{-S})  over a background sample b of training rows,
i.e. the quantity KernelSHAP estimates, computed exactly by enumerating all 2^9 = 512 coalitions.
"""
import itertools
import math
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import MinCovDet

from src.anomaly import IF_TREES


class _Std:
    def _fit_std(self, X):
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0

    def _z(self, X):
        return (X - self.mu_) / self.sd_


class IFDet:
    name = 'IsolationForest'
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X):
        self.m_ = IsolationForest(n_estimators=IF_TREES, random_state=self.seed).fit(X)
        self.train_scores_ = self.score(X); return self
    def score(self, X): return -self.m_.score_samples(X)


class AEDet(_Std):
    name = 'Autoencoder'
    def __init__(self, seed=0, hidden=(16, 4, 16), max_iter=800):
        self.seed, self.hidden, self.max_iter = seed, hidden, max_iter
    def fit(self, X, holdout=0.2):
        # Train on the first 80% of the window; the alert threshold comes from reconstruction errors on
        # the held-out last 20% (in-sample errors are optimistic: they gave an 11.2% alert rate).
        cut = int(round(len(X) * (1 - holdout)))
        self._fit_std(X[:cut]); Z = self._z(X[:cut])
        self.m_ = MLPRegressor(hidden_layer_sizes=self.hidden, activation='tanh', max_iter=self.max_iter,
                               tol=1e-5, n_iter_no_change=20, random_state=self.seed).fit(Z, Z)
        self.train_scores_ = self.score(X[cut:]); return self
    def score(self, X):
        Z = self._z(X); return ((self.m_.predict(Z) - Z) ** 2).mean(1)


class KNNDet(_Std):
    name = 'kNN'
    def __init__(self, k=10): self.k = k
    def fit(self, X):
        self._fit_std(X); Z = self._z(X)
        self.nn_ = NearestNeighbors(n_neighbors=self.k + 1).fit(Z)
        d, _ = self.nn_.kneighbors(Z)
        self.train_scores_ = d[:, 1:].mean(1)            # leave the point itself out
        return self
    def score(self, X):
        d, _ = self.nn_.kneighbors(self._z(X), n_neighbors=self.k); return d.mean(1)


class MCDDet(_Std):
    name = 'RobustMahalanobis'
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X):
        self._fit_std(X)
        self.m_ = MinCovDet(random_state=self.seed).fit(self._z(X))
        self.train_scores_ = self.score(X); return self
    def score(self, X): return np.sqrt(self.m_.mahalanobis(self._z(X)))


DETECTORS = {'IF': IFDet, 'AE': AEDet, 'kNN': KNNDet, 'MCD': MCDDet}
SEEDED = {'IF': (0, 1, 2, 3, 4), 'AE': (0, 1, 2, 3, 4), 'kNN': (None,), 'MCD': (0,)}


def make_detector(name, seed):
    if name == 'kNN':
        return KNNDet()
    return DETECTORS[name](seed=seed)


# ----------------------------------------------------------------------------- exact Shapley
class ExactShapley:
    """Exact interventional Shapley values for d features (2^d coalitions)."""
    def __init__(self, d):
        self.d = d
        self.masks = np.array(list(itertools.product([0, 1], repeat=d)), dtype=bool)    # 2^d x d
        self.index = {tuple(m): i for i, m in enumerate(self.masks)}
        sizes = self.masks.sum(1)
        w = np.array([math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d) if s < d else 0.0 for s in sizes])
        # for each feature i: pairs (S without i, S with i) and weights
        self.pairs = []
        for i in range(d):
            without = np.where(~self.masks[:, i])[0]
            with_i = np.array([self.index[tuple(np.where(np.arange(d) == i, True, self.masks[s]))] for s in without])
            self.pairs.append((without, with_i, w[without]))

    def coalition_values(self, score_fn, x, background):
        B = background.shape[0]
        rows = np.where(self.masks[:, None, :], x[None, None, :], background[None, :, :]).reshape(-1, self.d)
        return score_fn(rows).reshape(len(self.masks), B).mean(1)

    def explain(self, score_fn, x, background):
        v = self.coalition_values(score_fn, x, background)
        phi = np.array([(wt * (v[wi] - v[wo])).sum() for wo, wi, wt in self.pairs])
        return phi, v[-1] - v[0]          # efficiency: sum(phi) == f(x) - E_b f(b)


# ----------------------------------------------------------------------------- rolling run
N_BACKGROUND = 50


def run_detector(F, name, seed, explain_all_days, n_random=100):
    """Rolling-origin run of one detector/seed on the Notebook 07 windows.
    Returns scores, thresholds, alerts for every scored day; exact interventional Shapley
    attributions (all days, or alert days only); deletion-test rows for alert days;
    and the out-of-range feature count per day."""
    import pandas as pd
    from src.anomaly import (windows, TRAIN_WINDOW, ALERT_Q, deletion_curves_fn, deletion_summary)
    Xv = F.values; d = Xv.shape[1]
    es = ExactShapley(d)
    n_sc = len(F) - TRAIN_WINDOW
    score = np.empty(n_sc); thr = np.empty(n_sc); oor = np.empty(n_sc, int)
    phi = np.full((n_sc, d), np.nan); efficiency_err = 0.0
    del_rows = []
    for tr, te in windows(len(F), TRAIN_WINDOW):
        det = make_detector(name, seed).fit(Xv[tr])
        t_thr = np.quantile(det.train_scores_, ALERT_Q)
        a = det.score(Xv[te])
        o = slice(te.start - TRAIN_WINDOW, te.stop - TRAIN_WINDOW)
        score[o] = a; thr[o] = t_thr
        lo, hi = Xv[tr].min(0), Xv[tr].max(0)
        oor[o] = ((Xv[te] < lo) | (Xv[te] > hi)).sum(1)
        bg = Xv[tr][np.random.default_rng(te.start).choice(tr.stop - tr.start, N_BACKGROUND, replace=False)]
        med = np.median(Xv[tr], 0)
        for j, ii in enumerate(range(te.start, te.stop)):
            alert = a[j] > t_thr
            if not (alert or explain_all_days):
                continue
            p, tot = es.explain(det.score, Xv[ii], bg)
            efficiency_err = max(efficiency_err, abs(p.sum() - tot))
            phi[ii - TRAIN_WINDOW] = p
            if alert:
                c = deletion_curves_fn(det.score, Xv[ii], p, med, n_random=n_random,
                                       rng=np.random.default_rng((seed or 0) * 1_000_003 + ii))
                row = {'date': F.index[ii], 'detector': name, 'seed': seed, 'score': a[j],
                       'score_rel': a[j] / t_thr, 'oor': int(oor[ii - TRAIN_WINDOW]), **deletion_summary(c)}
                da = c['drop_all']
                for k in range(d):
                    row[f'top_{k+1}'] = c['drop_top'][k] / da if da > 0 else np.nan
                    row[f'rand_{k+1}'] = c['drop_rand'][k] / da if da > 0 else np.nan
                del_rows.append(row)
    return {'score': score, 'thr': thr, 'oor': oor, 'phi': phi,
            'deletion': pd.DataFrame(del_rows), 'efficiency_err': efficiency_err}


def cached_run_detector(F, name, seed, explain_all_days, cache_dir='data/phase2b_cache'):
    import os
    import pandas as pd
    os.makedirs(cache_dir, exist_ok=True)
    tag = f'{name}_s{seed}'
    f_npz, f_csv = f'{cache_dir}/{tag}.npz', f'{cache_dir}/{tag}_deletion.csv'
    if os.path.exists(f_npz) and os.path.exists(f_csv):
        z = np.load(f_npz)
        return {'score': z['score'], 'thr': z['thr'], 'oor': z['oor'], 'phi': z['phi'],
                'deletion': pd.read_csv(f_csv, parse_dates=['date']), 'efficiency_err': float(z['efficiency_err'])}
    out = run_detector(F, name, seed, explain_all_days)
    np.savez_compressed(f_npz, score=out['score'], thr=out['thr'], oor=out['oor'], phi=out['phi'],
                        efficiency_err=out['efficiency_err'])
    out['deletion'].to_csv(f_csv, index=False)
    return out
