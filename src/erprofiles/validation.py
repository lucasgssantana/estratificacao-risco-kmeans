"""Out-of-sample comparison of severity scores, profiles and their combinations.

Every model is refitted inside each training fold: standardisation, principal
components and K-Means included. Two kinds of interval are reported for the
difference between two models:

* a paired participant bootstrap (kept for continuity with earlier versions);
* the corrected resampled t interval of Nadeau and Bengio (2003), which
  accounts for the overlap between training sets across folds and repetitions.
  This is the interval used for inference.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .models import kmeans

# A feature builder receives (train_index, test_index) and returns (F_train, F_test).
Builder = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class FoldFeatures:
    """Lazily computes per-fold derived features shared by several models."""

    def __init__(self, dims: np.ndarray, ders: np.ndarray, extra: dict[str, np.ndarray] | None = None):
        self.dims, self.ders, self.extra = dims, ders, extra or {}
        self._cache: dict = {}

    def _fold(self, tr, te):
        key = (tr.tobytes(), te.tobytes())
        if key not in self._cache:
            sc = StandardScaler().fit(self.dims[tr])
            xt, xv = np.ascontiguousarray(sc.transform(self.dims[tr])), np.ascontiguousarray(sc.transform(self.dims[te]))
            pca = PCA(n_components=1, svd_solver="full").fit(xt)
            ct, cv = pca.transform(xt).ravel(), pca.transform(xv).ravel()
            sign = np.sign(spearmanr(ct, self.ders[tr]).statistic)
            ct, cv = ct * sign, cv * sign
            km = kmeans(xt, 2)
            high = max(np.unique(km.labels_), key=lambda v: self.ders[tr][km.labels_ == v].mean())
            ht, hv = (km.labels_ == high).astype(float), (km.predict(xv) == high).astype(float)
            med = np.median(ct)
            self._cache = {key: dict(pc1=(ct, cv), profile=(ht, hv),
                                     pc1_median=((ct >= med).astype(float), (cv >= med).astype(float)))}
        return self._cache[key]

    def build(self, parts: list[str]) -> Builder:
        def f(tr, te):
            cols_t, cols_v = [], []
            fold = None
            for p in parts:
                if p == "ders":
                    cols_t.append(self.ders[tr]); cols_v.append(self.ders[te])
                elif p in self.extra:
                    v = self.extra[p]
                    v = v if v.ndim == 2 else v[:, None]
                    cols_t.extend(v[tr].T); cols_v.extend(v[te].T)
                else:
                    fold = fold or self._fold(tr, te)
                    a, b = fold[p]
                    cols_t.append(a); cols_v.append(b)
            return np.column_stack(cols_t), np.column_stack(cols_v)
        return f


def _pair_auc(prob, y):
    delta = prob[y == 1][:, None] - prob[y == 0][None, :]
    return (delta > 0).astype(float) + 0.5 * (delta == 0)


def nadeau_bengio(diffs: np.ndarray, n_train: float, n_test: float) -> dict:
    """Corrected resampled t interval for the mean of per-fold differences."""
    j = len(diffs)
    mean = float(np.mean(diffs))
    var = float(np.var(diffs, ddof=1)) * (1 / j + n_test / n_train)
    se = np.sqrt(var)
    t = stats.t.ppf(0.975, j - 1)
    return {"mean": mean, "se": float(se), "ci95": [mean - t * se, mean + t * se],
            "p": float(2 * stats.t.sf(abs(mean / se), j - 1)) if se > 0 else float("nan"), "folds": j}


def compare(models: dict[str, Builder], y: np.ndarray, cut: float, pairs: list[tuple[str, str]],
            folds: int = 5, repeats: int = 20, base_seed: int = 42,
            n_boot: int = 2000, boot_seed: int = 20261125) -> dict:
    """Fit every model on the same folds and contrast the requested pairs."""
    n = len(y)
    event = (y >= cut).astype(int)
    names = list(models)
    pred = {m: np.zeros((repeats, n)) for m in names}
    fold_auc = {m: [] for m in names}
    fold_sse = {m: [] for m in names}
    fold_n = []
    weights = np.vstack([np.bincount(i, minlength=n)
                         for i in np.random.default_rng(boot_seed).integers(0, n, size=(n_boot, n))])
    boot_auc = {p: np.zeros(n_boot) for p in pairs}
    ok = {p: np.ones(n_boot, bool) for p in pairs}
    for r in range(repeats):
        seen = np.zeros(n, int)
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=base_seed + r).split(y[:, None], event):
            seen[te] += 1
            fold_n.append(len(te))
            prob = {}
            for m in names:
                ft, fv = models[m](tr, te)
                sc = StandardScaler().fit(ft)
                ft, fv = sc.transform(ft), sc.transform(fv)
                pred[m][r, te] = LinearRegression().fit(ft, y[tr]).predict(fv)
                prob[m] = LogisticRegression(C=1.0, max_iter=1000).fit(ft, event[tr]).predict_proba(fv)[:, 1]
                fold_auc[m].append(float(roc_auc_score(event[te], prob[m])))
                fold_sse[m].append(float(((pred[m][r, te] - y[te]) ** 2).sum()))
            yt = event[te]
            for a, b in pairs:
                d = _pair_auc(prob[a], yt) - _pair_auc(prob[b], yt)
                wp, wn = weights[:, te[yt == 1]], weights[:, te[yt == 0]]
                den = wp.sum(axis=1) * wn.sum(axis=1)
                good = den > 0
                val = np.zeros(n_boot)
                val[good] = ((wp @ d) * wn).sum(axis=1)[good] / den[good]
                boot_auc[(a, b)] += val
                ok[(a, b)] &= good
        if not np.all(seen == 1):
            raise RuntimeError("Each participant must be tested exactly once per repetition.")
    sst = ((y - y.mean()) ** 2).sum()
    var_y = sst / n
    sq = {m: ((pred[m] - y[None, :]) ** 2).mean(axis=0) for m in names}
    out = {"n": n, "events": int(event.sum()), "folds": folds, "repeats": repeats,
           "models": {m: {"r2": float(1 - sq[m].sum() / sst), "auc": float(np.mean(fold_auc[m]))} for m in names},
           "contrasts": {}}
    den_b = weights @ (y * y) - (weights @ y) ** 2 / weights.sum(axis=1)
    fold_n = np.asarray(fold_n, float)
    n_test = fold_n.mean()
    for a, b in pairs:
        d_auc = np.asarray(fold_auc[a]) - np.asarray(fold_auc[b])
        d_r2 = (np.asarray(fold_sse[b]) - np.asarray(fold_sse[a])) / (fold_n * var_y)
        boot_r2 = (weights[den_b > 0] @ (sq[b] - sq[a])) / den_b[den_b > 0]
        out["contrasts"][f"{a}-{b}"] = {
            "delta_r2": out["models"][a]["r2"] - out["models"][b]["r2"],
            "delta_auc": out["models"][a]["auc"] - out["models"][b]["auc"],
            "nadeau_bengio_r2": nadeau_bengio(d_r2, n - n_test, n_test),
            "nadeau_bengio_auc": nadeau_bengio(d_auc, n - n_test, n_test),
            "bootstrap_r2_ci95": np.quantile(boot_r2, [.025, .975]).tolist(),
            "bootstrap_auc_ci95": np.quantile(boot_auc[(a, b)][ok[(a, b)]] / (folds * repeats), [.025, .975]).tolist(),
        }
    return out
