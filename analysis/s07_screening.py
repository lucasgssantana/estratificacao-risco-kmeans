"""Step 7. Careless responding: how many participants are flagged, and does it matter?"""
import numpy as np
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M
from erprofiles.screening import indicators
from erprofiles.stats import group_test, nested_f


def reanalyse(study, labels, keep, B, seed):
    dims = study.dims.to_numpy(float)[keep]
    z = StandardScaler().fit_transform(dims)
    lab = M.order_by_severity(M.kmeans(z, 2).labels_, study.ders_total[keep])
    obs = float(silhouette_score(z, lab))
    _, _, chol, srt = M.null_parameters(dims)
    rng = np.random.default_rng(seed)
    null = np.array([M.silhouettes(M.copula_draw(rng, chol, srt), ks=(2,))[0] for _ in range(B)])
    out = {"n": int(keep.sum()), "sizes": np.bincount(lab).tolist(),
           "ARI_vs_main": float(adjusted_rand_score(labels[2][keep], lab)),
           "silhouette": obs, "copula_null": M.monte_carlo_p(null, obs), "distress": {}}
    for name in study.cfg["dass21"]["moderate_or_above"]:
        y = study.outcomes[name].to_numpy()[keep]
        out["distress"][name] = {"r_rb": group_test(y, lab)["r_rb"],
                                 "incremental_over_ders": nested_f(y, study.ders_total[keep], lab[:, None])}
    return out


def run(study, ctx, labels):
    cfg = study.cfg["screening"]
    ind = indicators(study.items, study.supplement, study.keys, cfg)
    flags = [c for c in ind if c.startswith("flag_")]
    out = {"rules": cfg,
           "timestamp_resolution_seconds": 60,
           "indicators": {c: {"median": float(ind[c].median()), "q05": float(ind[c].quantile(.05)),
                              "q95": float(ind[c].quantile(.95)), "min": float(ind[c].min()), "max": float(ind[c].max())}
                          for c in ind if not c.startswith(("flag_", "n_flags", "exclude"))},
           "flagged": {c: int(ind[c].sum()) for c in flags},
           "n_flags_distribution": {int(k): int(v) for k, v in ind["n_flags"].value_counts().sort_index().items()},
           "flagged_by_profile": {c: [int(ind[c][labels[2] == g].sum()) for g in (0, 1)] for c in flags},
           "reanalysis": {}}
    B = 500 if ctx.quick else 2000
    with threadpool_limits(1):
        for rule, keep in {"exclude_two_or_more_flags": ~ind["exclude"].to_numpy(),
                           "exclude_any_flag": ind["n_flags"].to_numpy() == 0}.items():
            out["reanalysis"][rule] = (reanalyse(study, labels, keep, B, 20261212) if (~keep).any()
                                       else {"n": int(keep.sum()), "note": "no participant met this rule"})
    ctx.write_json("07_screening", out)
    return {}
