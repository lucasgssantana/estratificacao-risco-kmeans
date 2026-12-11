"""Step 2. Is there more cluster structure than a continuum would produce?

The observed silhouette is compared with silhouettes from data sets that have
no clusters by construction:

* Gaussian null: multivariate normal with the observed mean and covariance;
* copula null: the observed rank dependence with the observed (non-normal)
  margins, which is the realistic reference for bounded questionnaire scores.

The random streams match the archived 2025 audit, so the main vectors are
reproduced bit for bit.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M

SCENARIO_ID = {"main_22": 0, "alpha_ge_050_16": 1, "less_factors_13": 2, "ders_erq_8": 3, "without_duration_21": 4}
SEED = 20261118


def _batch(args):
    name, start, stop, x = args
    with threadpool_limits(1):
        mean, cov, chol, srt = M.null_parameters(x)
        rows = []
        if name == "main_22":
            rng = np.random.default_rng(SEED + start)
            for _ in range(start, stop):
                zg = M.gaussian_draw(rng, mean, cov, len(x))
                zc = M.copula_draw(rng, chol, srt)
                rows.append(M.silhouettes(zg) + M.silhouettes(zc))
        else:
            for rep in range(start, stop):
                rng = np.random.default_rng(np.random.SeedSequence([SEED, SCENARIO_ID[name], rep]))
                rows.append(M.silhouettes(M.copula_draw(rng, chol, srt)))
    return name, start, np.asarray(rows)


def run(study, ctx):
    B = 1000 if ctx.quick else study.cfg["null_models"]["replicates"]
    frames = study.scenario_matrices()
    summary = {"replicates": B, "seed": SEED, "scenarios": {}}
    jobs, store = [], {}
    for name, frame in frames.items():
        x = frame.to_numpy(float)
        codes = ["gaussian_k2", "gaussian_k3", "copula_k2", "copula_k3"] if name == "main_22" else ["copula_k2", "copula_k3"]
        with threadpool_limits(1):
            observed = M.silhouettes(StandardScaler().fit_transform(x))
        summary["scenarios"][name] = {"dimensions": list(frame.columns), "observed": {"k2": observed[0], "k3": observed[1]},
                                      "tests": {}}
        store[name] = (codes, np.empty((B, len(codes))))
        step = 1000 if name == "main_22" else 125
        jobs += [(name, s, min(s + step, B), x) for s in range(0, B, step)]
    with ProcessPoolExecutor(max_workers=ctx.jobs) as ex:
        for name, start, rows in ex.map(_batch, jobs):
            store[name][1][start:start + len(rows)] = rows
    vectors = ctx.out / "null_distributions"
    vectors.mkdir(parents=True, exist_ok=True)
    for name, (codes, arr) in store.items():
        info = summary["scenarios"][name]
        for j, code in enumerate(codes):
            obs = info["observed"][code[-2:]]
            info["tests"][code] = M.monte_carlo_p(arr[:, j], obs)
            info["tests"][code]["margin_over_p95"] = float(obs - info["tests"][code]["p95"])
            if not ctx.quick:
                np.save(vectors / f"{name}__{code}.npy", arr[:, j], allow_pickle=False)
    ctx.write_json("02_null_models", summary)
    return {"null_vectors": {n: dict(zip(c, a.T)) for n, (c, a) in store.items()}}
