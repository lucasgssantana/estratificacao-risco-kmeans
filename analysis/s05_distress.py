"""Step 5. Association of the profiles with DASS-21 distress, measured in the same survey.

Includes the sample description, gender and collection-period checks, and the
in-sample incremental tests reported in the manuscript.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from erprofiles import models as M
from erprofiles.stats import group_test, nested_f, ols, two_by_two

MARITAL = {1: "single", 2: "married", 3: "separated", 4: "widowed", 5: "other"}
INCOME = {1: "1-3 minimum wages", 2: "4-5 minimum wages", 3: "more than 5 minimum wages"}


def counts(series, names):
    vc = series.value_counts().sort_index()
    return {names.get(int(k), str(k)): {"n": int(v), "percent": float(100 * v / len(series))} for k, v in vc.items()}


def transductive_auc(y, ders, design, cut):
    """Table 7 style AUC: profiles fixed on the whole sample before splitting."""
    x = np.column_stack([ders, design])
    event = (y >= cut).astype(int)
    scores = []
    for rep in range(20):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + rep).split(x, event):
            row = []
            for xx in (x[:, 1:], x):
                clf = LogisticRegression(max_iter=1000, random_state=42).fit(xx[tr], event[tr])
                row.append(roc_auc_score(event[te], clf.predict_proba(xx[te])[:, 1]))
            scores.append(row)
    return np.mean(scores, axis=0).tolist()


def run(study, ctx, labels):
    cuts = study.cfg["dass21"]["moderate_or_above"]
    g = labels[2]
    sup = study.supplement
    out = {"sample": {
        "n": len(g), "women": int(study.female.sum()), "men": int((1 - study.female).sum()),
        "age": {"mean": float(study.age.mean()), "sd": float(study.age.std(ddof=1)),
                "median": float(np.median(study.age)), "min": int(study.age.min()), "max": int(study.age.max()),
                "share_18_29": float((study.age <= 29).mean())},
        "marital_status": counts(sup["marital_status"], MARITAL),
        "income": counts(sup["income_band"], INCOME),
        "student": counts(sup["student"], {1: "yes", 2: "no"}),
        "collection_year": counts(sup["year"], {}),
    }}
    bands, assoc, incr, adjusted, interaction, strata = {}, {}, {}, {}, {}, {}
    events = []
    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(g), size=(1000, len(g)))
    nominal3 = (labels[3][:, None] == [1, 2]).astype(float)
    for name, cut in cuts.items():
        y = study.outcomes[name].to_numpy()
        events.append(y >= cut)
        assoc[name] = {k: group_test(y, lab) for k, lab in labels.items()}
        bands[name] = two_by_two(y >= cut, g)
        incr[name] = {
            "k2": {**nested_f(y, study.ders_total, g[:, None]),
                   "auc_profile_and_combined": transductive_auc(y, study.ders_total, g[:, None], cut)},
            "k3_ordinal": {**nested_f(y, study.ders_total, labels[3][:, None]),
                           "auc_profile_and_combined": transductive_auc(y, study.ders_total, labels[3][:, None], cut)},
            "k3_nominal": nested_f(y, study.ders_total, nominal3),
            "ders_ge_98": {"n_above": int((study.ders_total >= 98).sum()),
                           "auc": float(roc_auc_score(y >= cut, study.ders_total >= 98))}}
        design = np.column_stack([g, study.female, study.age])
        fit = ols(y, design, ["profile", "female", "age"])
        X = np.column_stack([np.ones(len(y)), design])
        coefs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in boot_idx])
        fit["bootstrap_profile_ci95"] = np.quantile(coefs[:, 1], [.025, .975]).tolist()
        adjusted[name] = fit
        strata[name] = {"women": group_test(y[study.female == 1], g[study.female == 1]),
                        "men": group_test(y[study.female == 0], g[study.female == 0])}
        inter = np.column_stack([g, study.female, g * study.female, study.age])
        interaction[name] = {"classical": ols(y, inter, ["profile", "female", "profile_x_female", "age"]),
                             "hc3": ols(y, inter, ["profile", "female", "profile_x_female", "age"], robust=True)}
    bands["any_subscale"] = two_by_two(np.any(events, axis=0), g)
    bands["all_three"] = two_by_two(np.all(events, axis=0), g)
    bands["prevalence"] = {n: float(np.mean(study.outcomes[n] >= c)) for n, c in cuts.items()}
    out.update(association=assoc, moderate_or_above=bands, incremental_in_sample=incr,
               adjusted_gender_age=adjusted, gender_strata=strata, profile_by_gender_interaction=interaction)

    # Collection period: 2021 (pandemic year) versus 2022-2024
    later = (sup["year"].to_numpy() >= 2022).astype(int)
    period = {"n_2021": int((later == 0).sum()), "n_2022_2024": int(later.sum()),
              "high_profile_share": {"2021": float(g[later == 0].mean()), "2022_2024": float(g[later == 1].mean())},
              "profile_by_period": two_by_two(g.astype(bool), later), "outcomes": {}}
    z21 = StandardScaler().fit_transform(study.dims.to_numpy()[later == 0])
    with threadpool_limits(1):
        lab21 = M.order_by_severity(M.kmeans(z21, 2).labels_, study.ders_total[later == 0])
    period["refit_2021_only"] = {"sizes": np.bincount(lab21).tolist(),
                                 "ARI_vs_main": float(adjusted_rand_score(g[later == 0], lab21))}
    for name in cuts:
        y = study.outcomes[name].to_numpy()
        period["outcomes"][name] = {
            "by_period": group_test(y, later),
            "adjusted": ols(y, np.column_stack([g, later, study.female, study.age]),
                            ["profile", "later_period", "female", "age"], robust=True),
            "interaction": ols(y, np.column_stack([g, later, g * later, study.female, study.age]),
                               ["profile", "later_period", "profile_x_later", "female", "age"], robust=True),
            "association_2021_only": group_test(y[later == 0], lab21)}
    out["collection_period"] = period

    rows = []
    for name in cuts:
        a = assoc[name][2]
        rows.append({"outcome": name, "lower_mean": a["groups"][0]["mean"], "lower_sd": a["groups"][0]["sd"],
                     "higher_mean": a["groups"][1]["mean"], "higher_sd": a["groups"][1]["sd"], "r_rb": a["r_rb"],
                     "pct_moderate_lower": bands[name]["percent"][0], "pct_moderate_higher": bands[name]["percent"][1],
                     "odds_ratio": bands[name]["odds_ratio"],
                     "interaction_b": interaction[name]["hc3"]["coefficients"]["profile_x_female"]["b"],
                     "interaction_p_hc3": interaction[name]["hc3"]["coefficients"]["profile_x_female"]["p"]})
    ctx.write_table("distress_by_profile", pd.DataFrame(rows))
    ctx.write_json("05_distress", out)
    return {}
