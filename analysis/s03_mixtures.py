"""Step 3. Gaussian mixture models: does BIC prefer two classes?"""
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M


def _grid_9d(z):
    rows = []
    for cov in ("spherical", "diag", "tied", "full"):
        for k in range(1, 6):
            g = GaussianMixture(n_components=k, covariance_type=cov, n_init=5, init_params="kmeans",
                                random_state=42, reg_covar=1e-4, tol=1e-3, max_iter=100).fit(z)
            rows.append({"covariance": cov, "K": k, "BIC": float(g.bic(z)),
                         "smallest_class": int(np.bincount(g.predict(z), minlength=k).min()),
                         "converged": bool(g.converged_)})
    return rows


def run(study, ctx, labels):
    cfg = study.cfg["mixtures"]
    with threadpool_limits(1):
        main = M.mixture_grid(study.z, cfg["k_range"], cfg["covariances"], cfg["n_init_main"],
                              cfg["reg_covar_main"], reference={k: labels[k] for k in (2, 3)})
        out = {"main_22": {"grid": main, "best": M.best_by_covariance(main)}, "scenarios": {}}
        for name, frame in study.scenario_matrices().items():
            if name == "main_22":
                continue
            zs = StandardScaler().fit_transform(frame.to_numpy(float))
            km = {k: M.order_by_severity(M.kmeans(zs, k).labels_, study.ders_total) for k in (2, 3)}
            best = {}
            for cov in cfg["covariances"]:
                bics = [GaussianMixture(k, covariance_type=cov, n_init=cfg["n_init_sensitivity"], random_state=42,
                                        reg_covar=cfg["reg_covar_sensitivity"]).fit(zs).bic(zs) for k in range(1, 6)]
                best[cov] = {"K": int(np.argmin(bics) + 1), "BIC": [float(b) for b in bics]}
            out["scenarios"][name] = {
                "dimensions": frame.shape[1],
                "kmeans": {k: {"sizes": np.bincount(km[k]).tolist(), "silhouette": float(silhouette_score(zs, km[k])),
                               "ARI_vs_main": float(adjusted_rand_score(labels[k], km[k]))} for k in (2, 3)},
                "best_bic": best}
        nine = study.dims[list(study.keys["ders"]["subscales"]) + ["supressao", "reavaliacao"]].copy()
        nine["less_total"] = study.less_total()
        z9 = StandardScaler().fit_transform(nine.to_numpy(float))
        km9 = {k: M.order_by_severity(M.kmeans(z9, k).labels_, study.ders_total) for k in (2, 3)}
        grid9 = _grid_9d(z9)
        out["less_total_9"] = {
            "kmeans": {k: {"sizes": np.bincount(km9[k]).tolist(), "silhouette": float(silhouette_score(z9, km9[k])),
                           "ARI_vs_main": float(adjusted_rand_score(labels[k], km9[k]))} for k in (2, 3)},
            "grid": grid9, "best": M.best_by_covariance(grid9)}
    ctx.write_json("03_mixtures", out)
    return {}
