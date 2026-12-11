"""Step 1. Canonical partition, internal indices, principal components and profile description.

The canonical order is the anonymised participant ID. K = 2 is identical in
every row order tried; K = 3 is reported in the supplement from this single run.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from erprofiles import models as M
from erprofiles.data import cronbach_alpha
from erprofiles.stats import adjust, group_test


def canonical_labels(study, k):
    return M.order_by_severity(M.kmeans(study.z, k).labels_, study.ders_total)


def run(study, ctx):
    keys = study.keys
    labels = {k: canonical_labels(study, k) for k in (2, 3)}
    out = {"n": len(study.z),
           "sizes": {k: np.bincount(v).tolist() for k, v in labels.items()},
           "agreement_with_deposited": {k: float(adjusted_rand_score(study.deposited[k], labels[k])) for k in (2, 3)},
           "internal_indices": M.internal_curve(study.z, study.cfg["kmeans"]["k_curve_max"])}

    pca = PCA(svd_solver="full").fit(study.z)
    pc = pca.transform(study.z)
    sign = np.sign(stats.spearmanr(pc[:, 0], study.ders_total).statistic)
    pc1 = pc[:, 0] * sign
    loadings = pca.components_[:2].T * np.sqrt(pca.explained_variance_[:2]) * np.array([sign, 1])
    high = labels[2] == 1
    h = int(high.sum())
    ordered = np.sort(pc1)
    top = pc1 >= (ordered[-h] + ordered[-h - 1]) / 2
    median_cut = pc1 >= np.median(pc1)
    out["pca"] = {
        "explained_variance": pca.explained_variance_ratio_[:5].tolist(),
        "loadings": {d: {"pc1": float(a), "pc2": float(b)} for d, (a, b) in zip(study.dims.columns, loadings)},
        "rho_pc1_ders_total": float(stats.spearmanr(pc1, study.ders_total).statistic),
        "median_cut": {"agreement": int((median_cut == high).sum()), "ARI": float(adjusted_rand_score(median_cut, high))},
        "proportional_cut": {"n_top": h, "agreement": int((top == high).sum()), "ARI": float(adjusted_rand_score(top, high))},
    }

    profiles = {}
    for k, lab in labels.items():
        rows = {d: group_test(study.dims[d].to_numpy(), lab) for d in study.dims}
        adjust(rows)
        profiles[k] = rows
    out["profiles"] = profiles
    out["centroids_z"] = {k: [study.z[lab == g].mean(axis=0).tolist() for g in range(k)] for k, lab in labels.items()}

    rev = study.items.copy()
    for inst in ("ders", "less"):
        top_ = keys[inst]["scale"][1]
        cols = [f"{inst}_{i}" for i in keys[inst]["reverse"]]
        rev[cols] = top_ + 1 - rev[cols]
    out["cronbach_alpha"] = {name: cronbach_alpha(rev[[f"{inst}_{i}" for i in sub["items"]]])
                             for inst in ("dass", "eqr", "ders", "less")
                             for name, sub in keys[inst]["subscales"].items()}

    labels_en = {n: s["label"] for i in ("ders", "eqr", "less") for n, s in keys[i]["subscales"].items()}
    table = pd.DataFrame([{
        "dimension": labels_en[d], "lower_mean": r["groups"][0]["mean"], "lower_sd": r["groups"][0]["sd"],
        "higher_mean": r["groups"][1]["mean"], "higher_sd": r["groups"][1]["sd"], "r_rb": r["r_rb"],
        "p_holm": r["p_holm"], "p_bh": r["p_bh"]} for d, r in profiles[2].items()]).sort_values("r_rb", ascending=False)
    # Aggregated view of the severity axis for the figures: counts per bin, never individual scores.
    edges = np.arange(np.floor(pc1.min() * 2) / 2, np.ceil(pc1.max() * 2) / 2 + 0.25, 0.25)
    ctx.write_table("pc1_histogram", pd.DataFrame({
        "bin_left": edges[:-1], "bin_right": edges[1:],
        "lower_profile": np.histogram(pc1[~high], edges)[0], "higher_profile": np.histogram(pc1[high], edges)[0]}))
    out["pca"]["proportional_cut"]["threshold"] = float((ordered[-h] + ordered[-h - 1]) / 2)
    out["pca"]["loadings_note"] = "PC1 oriented to correlate positively with the DERS total"
    ctx.write_table("profiles_k2_dimensions", table)
    ctx.write_table("internal_indices", pd.DataFrame(out["internal_indices"]))
    ctx.write_json("01_partition", out)
    return {"labels": labels, "pc1": pc1, "pc2": pc[:, 1]}
