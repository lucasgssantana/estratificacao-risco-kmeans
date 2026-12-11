"""Step 10 (supplementary). Which items drive the assignment to the profiles?

A random forest is trained on the 74 raw emotion-regulation items to reproduce
the K = 2 labels. Its labels come from the same answers, so its accuracy is
circular by design and says nothing about external validity; the importance
ranking only describes how the partition is built.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from erprofiles.data import item_columns


def run(study, ctx, labels):
    cols = sum((item_columns(i, study.keys[i]["items"]) for i in ("ders", "eqr", "less")), [])
    x, y = study.items[cols].to_numpy(float), labels[2]
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=1)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    with threadpool_limits(1):
        prob = cross_val_predict(rf, x, y, cv=cv, method="predict_proba")[:, 1]
        fit = rf.fit(x, y)
        perm = permutation_importance(fit, x, y, n_repeats=20, random_state=42, scoring="roc_auc")
    table = pd.DataFrame({"item": cols, "gini_percent": 100 * fit.feature_importances_,
                          "permutation_auc_drop": perm.importances_mean}).sort_values("gini_percent", ascending=False)
    out = {"out_of_fold_auc": float(roc_auc_score(y, prob)),
           "out_of_fold_accuracy": float(((prob >= .5) == y).mean()),
           "top_items": table.head(15).to_dict(orient="records")}
    ctx.write_table("surrogate_item_importance", table)
    ctx.write_json("10_surrogate", out)
    return {}
