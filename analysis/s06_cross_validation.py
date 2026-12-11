"""Step 6. Out-of-sample comparison: severity scores, profiles and emotional schemas.

Models (all refitted inside each training fold)
  M1  DERS total
  M2  first principal component of the 22 dimensions (PC1)
  M3  K-Means profile (K = 2) alone
  M4  DERS total + profile
  M5  PC1 split at the training median
  M6  DERS total + LESS-II total
  M7  DERS total + five empirical LESS-II factors
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from erprofiles.data import less_factors
from erprofiles.validation import FoldFeatures, compare

PAIRS = [("M4", "M1"), ("M2", "M1"), ("M3", "M1"), ("M3", "M2"), ("M6", "M1"), ("M7", "M1"), ("M2", "M3")]


def run(study, ctx, labels):
    cfg = study.cfg["cross_validation"]
    extra = {"less_total": study.less_total(), "less_factors": less_factors(study.items, study.keys).to_numpy()}
    ff = FoldFeatures(study.dims.to_numpy(float), study.ders_total, extra)
    models = {"M1": ff.build(["ders"]), "M2": ff.build(["pc1"]), "M3": ff.build(["profile"]),
              "M4": ff.build(["ders", "profile"]), "M5": ff.build(["pc1_median"]),
              "M6": ff.build(["ders", "less_total"]), "M7": ff.build(["ders", "less_factors"])}
    out, rows = {}, []
    repeats = 5 if ctx.quick else cfg["repeats"]
    with threadpool_limits(1):
        for name, cut in study.cfg["dass21"]["moderate_or_above"].items():
            res = compare(models, study.outcomes[name].to_numpy(), cut, PAIRS, cfg["folds"], repeats,
                          cfg["base_seed"], cfg["bootstrap"], cfg["bootstrap_seed"])
            out[name] = res
            for pair, c in res["contrasts"].items():
                rows.append({"outcome": name, "contrast": pair,
                             "delta_r2": c["delta_r2"], "r2_ci_low": c["nadeau_bengio_r2"]["ci95"][0],
                             "r2_ci_high": c["nadeau_bengio_r2"]["ci95"][1],
                             "delta_auc": c["delta_auc"], "auc_ci_low": c["nadeau_bengio_auc"]["ci95"][0],
                             "auc_ci_high": c["nadeau_bengio_auc"]["ci95"][1]})
    perf = pd.DataFrame([{"outcome": o, "model": m, "r2": v["r2"], "auc": v["auc"]}
                         for o, r in out.items() for m, v in r["models"].items()])
    ctx.write_table("cv_models", perf)
    ctx.write_table("cv_contrasts_nadeau_bengio", pd.DataFrame(rows))
    ctx.write_json("06_cross_validation", out)
    return {}
