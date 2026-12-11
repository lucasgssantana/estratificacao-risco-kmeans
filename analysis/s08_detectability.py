"""Step 8. How much latent separation could this design detect?

Populations are simulated that match the observed sample in size, correlation
matrix and marginal distributions, but contain two latent groups (43.3% /
56.7%) separated by a chosen Mahalanobis distance d:

* level: the groups differ along the first principal component (overall
  severity), the kind of profile the observed partition resembles;
* shape: the groups differ along the second principal component, i.e. in the
  pattern of dimensions at similar overall severity.

Construction. With R the observed correlation matrix, u an eigenvector with
eigenvalue lambda and pi the mixing proportion, the within-group covariance is
R - pi(1 - pi) Delta^2 u u', with Delta^2 = d^2 lambda / (1 + pi(1 - pi) d^2),
so the total covariance stays exactly R. Each simulated variable is then mapped
onto the observed margin by ranks. Every simulated data set goes through the
same procedure as the real one: K-Means with K = 2, silhouette, and a copula
null fitted to that data set. Detection means p < .05.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M

DIRECTIONS = {"level": 0, "shape": 1}


def simulate(rng, sorted_obs, R, u, lam, d, pi):
    n, p = sorted_obs.shape
    n1 = int(round(pi * n))
    truth = np.zeros(n, int)
    truth[rng.permutation(n)[:n1]] = 1
    delta = np.sqrt(d * d * lam / (1 + pi * (1 - pi) * d * d)) if d > 0 else 0.0
    within = R - pi * (1 - pi) * delta ** 2 * np.outer(u, u)
    x = rng.multivariate_normal(np.zeros(p), within, n) + np.outer((truth - pi) * delta, u)
    ranks = np.argsort(np.argsort(x, axis=0), axis=0)
    return np.take_along_axis(sorted_obs, ranks, axis=0), truth


def _cell(args):
    direction, d_index, d, reps, B, seed, sorted_obs, R, u, lam, pi = args
    rows = []
    with threadpool_limits(1):
        for rep in reps:
            rng = np.random.default_rng(np.random.SeedSequence([seed, DIRECTIONS[direction], d_index, rep]))
            x, truth = simulate(rng, sorted_obs, R, u, lam, d, pi)
            z = StandardScaler().fit_transform(x)
            lab = M.kmeans(z, 2).labels_
            obs = silhouette_score(z, lab)
            _, _, chol, srt = M.null_parameters(x)
            null = np.array([silhouette_score(zc := M.copula_draw(rng, chol, srt), M.kmeans(zc, 2).labels_)
                             for _ in range(B)])
            p = ((null >= obs).sum() + 1) / (B + 1)
            rows.append((obs, p, adjusted_rand_score(truth, lab)))
    return direction, d_index, rows


def run(study, ctx):
    cfg = study.cfg["detectability"]
    n_sets = cfg["quick_datasets_per_cell"] if ctx.quick else cfg["datasets_per_cell"]
    B = cfg["quick_null_replicates"] if ctx.quick else cfg["null_replicates"]
    x = study.dims.to_numpy(float)
    R = np.corrcoef(StandardScaler().fit_transform(x).T)
    lam, vecs = np.linalg.eigh(R)
    lam, vecs = lam[::-1], vecs[:, ::-1]
    sorted_obs = np.sort(x, axis=0)
    pi = cfg["mixing_proportion"]
    jobs = []
    chunk = max(1, n_sets // max(1, ctx.jobs * 2))
    for direction, j in DIRECTIONS.items():
        for di, d in enumerate(cfg["separations"]):
            for s in range(0, n_sets, chunk):
                jobs.append((direction, di, d, range(s, min(s + chunk, n_sets)), B, cfg["seed"],
                             sorted_obs, R, vecs[:, j], lam[j], pi))
    cells = {}
    with ProcessPoolExecutor(max_workers=ctx.jobs) as ex:
        for direction, di, rows in ex.map(_cell, jobs):
            cells.setdefault((direction, di), []).extend(rows)
    out = {"datasets_per_cell": n_sets, "null_replicates": B, "mixing_proportion": pi,
           "eigenvalues_used": {"level": float(lam[0]), "shape": float(lam[1])}, "cells": []}
    for (direction, di), rows in sorted(cells.items()):
        a = np.asarray(rows)
        d = cfg["separations"][di]
        share = pi * (1 - pi) * d * d / (1 + pi * (1 - pi) * d * d)
        out["cells"].append({
            "direction": direction, "d": d, "between_share_of_axis_variance": share,
            "detection_rate": float((a[:, 1] < 0.05).mean()),
            "detection_rate_mc_se": float(np.sqrt((a[:, 1] < 0.05).mean() * (1 - (a[:, 1] < 0.05).mean()) / len(a))),
            "median_silhouette": float(np.median(a[:, 0])),
            "median_ARI_true_vs_kmeans": float(np.median(a[:, 2])),
            "q25_ARI": float(np.quantile(a[:, 2], .25)), "q75_ARI": float(np.quantile(a[:, 2], .75))})
    # Benchmark: apparent separation produced by splitting a single normal distribution in two
    rng = np.random.default_rng(1)
    v = rng.standard_normal(200000)
    hi = v >= np.quantile(v, 1 - pi)
    pooled = np.sqrt(((v[hi] - v[hi].mean()) ** 2).sum() + ((v[~hi] - v[~hi].mean()) ** 2).sum()) / np.sqrt(len(v) - 2)
    out["benchmark_split_of_one_normal_d"] = float((v[hi].mean() - v[~hi].mean()) / pooled)
    ctx.write_json("08_detectability", out)
    return {}
