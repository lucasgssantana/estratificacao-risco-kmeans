"""Clustering, null models and mixture comparisons."""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import ndtr
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def kmeans(x: np.ndarray, k: int, seed: int = 42, n_init: int = 10) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed, init="k-means++",
                  algorithm="lloyd", max_iter=300).fit(np.ascontiguousarray(x, dtype=float))


def order_by_severity(labels: np.ndarray, severity: np.ndarray) -> np.ndarray:
    """Relabel clusters 0..K-1 from the lowest to the highest mean severity."""
    groups = np.unique(labels)
    rank = np.argsort([severity[labels == g].mean() for g in groups])
    mapping = {groups[r]: i for i, r in enumerate(rank)}
    return np.array([mapping[g] for g in labels])


def internal_curve(z: np.ndarray, k_max: int = 10) -> list[dict]:
    rows = []
    for k in range(1, k_max + 1):
        m = kmeans(z, k)
        row = {"K": k, "inertia": float(m.inertia_)}
        if k > 1:
            row.update(silhouette=float(silhouette_score(z, m.labels_)),
                       calinski_harabasz=float(calinski_harabasz_score(z, m.labels_)),
                       davies_bouldin=float(davies_bouldin_score(z, m.labels_)))
        rows.append(row)
    return rows


def silhouettes(z: np.ndarray, ks=(2, 3)) -> list[float]:
    return [float(silhouette_score(z, kmeans(z, k).labels_)) for k in ks]


# ---------------------------------------------------------------- null models
def null_parameters(x: np.ndarray, jitter: float = 1e-9):
    """Moments for the Gaussian null and the copula factor for the copula null."""
    z = StandardScaler().fit_transform(x)
    rho = stats.spearmanr(z).statistic
    chol = np.linalg.cholesky(2 * np.sin(np.pi * rho / 6) + jitter * np.eye(x.shape[1]))
    return z.mean(axis=0), np.cov(z.T), chol, np.sort(x, axis=0)


def copula_draw(rng: np.random.Generator, chol: np.ndarray, sorted_x: np.ndarray) -> np.ndarray:
    """Gaussian copula with the observed rank dependence and empirical margins.

    Margins are mapped through the empirical quantile function with linear
    interpolation, so every simulated variable has the observed distribution
    shape while the data contain no clusters by construction.
    """
    n, p = sorted_x.shape
    u = ndtr(rng.standard_normal((n, p)) @ chol.T)
    h = u * (n - 1)
    lo = h.astype(int)
    hi = np.minimum(lo + 1, n - 1)
    col = np.arange(p)
    a, b = sorted_x[lo, col], sorted_x[hi, col]
    t = h - lo
    margin = np.where(t >= 0.5, b - (b - a) * (1 - t), a + (b - a) * t)
    return StandardScaler().fit_transform(margin)


def gaussian_draw(rng: np.random.Generator, mean: np.ndarray, cov: np.ndarray, n: int) -> np.ndarray:
    return StandardScaler().fit_transform(rng.multivariate_normal(mean, cov, n))


def monte_carlo_p(null: np.ndarray, observed: float) -> dict:
    b = int((null >= observed).sum())
    ci = stats.binomtest(b, len(null)).proportion_ci()
    return {"exceedances": b, "replicates": int(len(null)), "p": (b + 1) / (len(null) + 1),
            "p95": float(np.quantile(null, 0.95)), "mc_ci95": [float(ci.low), float(ci.high)]}


# -------------------------------------------------------------- mixture models
def mixture_grid(z: np.ndarray, k_range=(1, 5), covariances=("spherical", "diag", "tied", "full"),
                 n_init: int = 10, reg_covar: float = 1e-6, reference: dict | None = None) -> list[dict]:
    rows = []
    for cov in covariances:
        for k in range(k_range[0], k_range[1] + 1):
            m = GaussianMixture(n_components=k, covariance_type=cov, n_init=n_init, random_state=42,
                                max_iter=300, reg_covar=reg_covar).fit(z)
            lab = m.predict(z)
            row = {"covariance": cov, "K": k, "BIC": float(m.bic(z)),
                   "smallest_class": int(np.bincount(lab, minlength=k).min()), "converged": bool(m.converged_)}
            if reference and k in reference:
                row["ARI_vs_kmeans"] = float(adjusted_rand_score(reference[k], lab))
            rows.append(row)
    return rows


def best_by_covariance(rows: list[dict]) -> dict:
    out = {}
    for cov in dict.fromkeys(r["covariance"] for r in rows):
        sub = [r for r in rows if r["covariance"] == cov]
        best = min(sub, key=lambda r: r["BIC"])
        out[cov] = {"K": best["K"], "BIC": best["BIC"], "smallest_class": best["smallest_class"]}
    return out


# ------------------------------------------------------------------ stability
def _summary(v) -> dict:
    v = np.asarray(v)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "q025": float(np.quantile(v, .025)), "q975": float(np.quantile(v, .975))}


def split_half(z: np.ndarray, reference: np.ndarray, k: int, n_split: int = 200, seed: int = 42,
               restandardise_halves: bool = False) -> tuple[list, list]:
    """Agreement between partitions fitted on two random halves (and with the reference).

    With ``restandardise_halves`` each half is standardised with its own mean and
    SD before fitting, and the other half is projected with those parameters.
    """
    n = len(z)
    rng = np.random.RandomState(seed)
    between, vs_ref = [], []
    for _ in range(n_split):
        a, b = np.array_split(rng.permutation(n), 2)
        if restandardise_halves:
            labs = []
            for half in (a, b):
                sc = StandardScaler().fit(z[half])
                labs.append(kmeans(sc.transform(z[half]), k).predict(sc.transform(z)))
            l1, l2 = labs
        else:
            l1, l2 = kmeans(z[a], k).predict(z), kmeans(z[b], k).predict(z)
        between.append(adjusted_rand_score(l1, l2))
        vs_ref.append(adjusted_rand_score(reference, l1))
    return between, vs_ref


def stability(z: np.ndarray, reference: np.ndarray, k: int, n_boot=100, n_split=200, n_seeds=100,
              seed: int = 42) -> dict:
    n = len(z)
    rng = np.random.RandomState(seed)
    boots = [adjusted_rand_score(reference, kmeans(z[rng.choice(n, n, replace=True)], k).predict(z))
             for _ in range(n_boot)]
    between, vs_ref = split_half(z, reference, k, n_split, seed)
    restd, _ = split_half(z, reference, k, n_split, seed, restandardise_halves=True)
    seeds = [adjusted_rand_score(reference, kmeans(z, k, seed=s).labels_) for s in range(n_seeds)]
    return {"bootstrap": _summary(boots), "split_half_between": _summary(between),
            "split_half_vs_reference": _summary(vs_ref), "split_half_restandardised": _summary(restd),
            "seeds": _summary(seeds)}
