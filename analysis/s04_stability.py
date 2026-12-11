"""Step 4. Stability of the partition and sensitivity to missing data."""
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M
from erprofiles.data import HISTORICAL, USP, item_columns, score


def _numeric(s):
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


def _historical(path):
    f = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str)
    f.columns = f.columns.str.strip()
    n_rows = len(f)
    f.index = _numeric(f["id_registro"])
    return f.loc[f.index.notna()], n_rows


def multiple_imputation(study, labels):
    keys = study.keys
    items = sum((item_columns(i, keys[i]["items"]) for i in ("ders", "eqr", "less")), [])
    all95 = items + item_columns("dass", 21)
    hist, n_rows = _historical(study.folder / HISTORICAL)
    usp, _ = _historical(study.folder / USP)
    valid = hist[_numeric(hist["genero"]).isin([0, 1])][all95].apply(_numeric)
    complete = valid.dropna()
    external = sorted(set(usp.index) - set(hist.index))
    extra = usp.loc[external, items].apply(_numeric).dropna(how="all")
    pool = pd.concat([valid[items], extra])
    common = pool.index.get_indexer(complete.index)
    # canonical order of the complete cases, linked through their unique 95-item signature
    lookup = {tuple(r): i for i, r in enumerate(study.items[all95].to_numpy())}
    canon = np.array([lookup[tuple(r.astype(int))] for r in complete.to_numpy()])
    lower = np.ones(len(items))
    upper = np.array([5] * 36 + [7] * 10 + [6] * 28)
    draws = []
    for seed in range(study.cfg["imputation"]["imputations"]):
        imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10,
                               min_value=lower, max_value=upper, initial_strategy="mean", random_state=seed)
        filled = pd.DataFrame(imp.fit_transform(pool.to_numpy()), columns=items)
        z = StandardScaler().fit_transform(score(filled, keys))
        row = {"imputation": seed}
        for k in (2, 3):
            lab = M.kmeans(z, k).labels_[common]
            row[f"ARI_k{k}"] = float(adjusted_rand_score(labels[k][canon], lab))
        draws.append(row)
    summary = {f"k{k}": {"mean": float(np.mean([d[f'ARI_k{k}'] for d in draws])),
                         "sd": float(np.std([d[f'ARI_k{k}'] for d in draws], ddof=1))} for k in (2, 3)}
    flow = {"export_rows": n_rows, "union_ids": len(set(hist.index) | set(usp.index)), "historical": len(hist),
            "historical_valid": len(valid), "usp_only": len(external), "usp_only_eligible": len(extra),
            "imputation_pool": len(pool), "complete_cases": len(complete)}
    return {"flow": flow, "draws": draws, "summary": summary}


def run(study, ctx, labels):
    cfg = study.cfg["stability"]
    nb, ns, nseed = (20, 40, 20) if ctx.quick else (cfg["bootstrap"], cfg["split_half"], cfg["seeds"])
    out = {}
    with threadpool_limits(1):
        for k in (2, 3):
            out[f"k{k}"] = M.stability(study.z, labels[k], k, nb, ns, nseed, cfg["seed"])
        out["multiple_imputation"] = multiple_imputation(study, labels)
    ctx.write_json("04_stability", out)
    return {}
