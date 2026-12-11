"""Group comparisons, contingency summaries and linear models."""
from __future__ import annotations

import numpy as np
from scipy import stats

Z975 = 1.959963984540054


def describe(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "n": int(len(x))}


def group_test(y: np.ndarray, g: np.ndarray) -> dict:
    """Mann-Whitney (two groups, with rank-biserial r) or Kruskal-Wallis (more)."""
    groups = [y[g == i] for i in np.unique(g)]
    out = {"groups": [describe(x) for x in groups]}
    if len(groups) == 2:
        u, p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        out.update(U=float(u), p=float(p), r_rb=float(1 - 2 * u / (len(groups[0]) * len(groups[1]))))
    else:
        h, p = stats.kruskal(*groups)
        k, n = len(groups), len(y)
        out.update(H=float(h), p=float(p), epsilon2=float((h - k + 1) / (n - k)))
    return out


def adjust(rows: dict) -> None:
    """Add Holm and Benjamini-Hochberg adjusted p-values in place."""
    keys = list(rows)
    p = np.array([rows[k]["p"] for k in keys])
    order = np.argsort(p)
    holm = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    holm_by = np.empty_like(holm)
    holm_by[order] = holm
    bh = stats.false_discovery_control(p)
    for i, k in enumerate(keys):
        rows[k]["p_holm"] = float(holm_by[i])
        rows[k]["p_bh"] = float(bh[i])


def two_by_two(event: np.ndarray, g: np.ndarray) -> dict:
    table = np.array([np.bincount(event[g == i].astype(int), minlength=2) for i in (0, 1)])
    a, b = table[0]
    c, d = table[1]
    odds = float(d * a / (b * c))
    se = float(np.sqrt((1 / table).sum()))
    chi, p, *_ = stats.chi2_contingency(table, correction=False)
    return {"events": [int(b), int(d)], "n": table.sum(axis=1).tolist(),
            "percent": [float(100 * b / table[0].sum()), float(100 * d / table[1].sum())],
            "p": float(p), "cramers_v": float(np.sqrt(chi / len(g))), "odds_ratio": odds,
            "or_ci95": np.exp(np.log(odds) + np.array([-1, 1]) * Z975 * se).tolist()}


def ols(y: np.ndarray, x: np.ndarray, names: list[str] | None = None, robust: bool = False) -> dict:
    """OLS with an intercept. ``robust`` uses HC3 standard errors."""
    X = np.column_stack([np.ones(len(y)), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    n, k = X.shape
    df = n - k
    if robust:
        h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
        meat = X.T @ (X * (resid / (1 - h))[:, None] ** 2)
        cov = xtx_inv @ meat @ xtx_inv
    else:
        cov = xtx_inv * (resid @ resid / df)
    se = np.sqrt(np.diag(cov))
    t = stats.t.ppf(0.975, df)
    names = ["intercept"] + (names or [f"x{i}" for i in range(1, k)])
    sst = ((y - y.mean()) ** 2).sum()
    return {"coefficients": {nm: {"b": float(b), "se": float(s), "ci95": [float(b - t * s), float(b + t * s)],
                                  "p": float(2 * stats.t.sf(abs(b / s), df))}
                             for nm, b, s in zip(names, beta, se)},
            "r2": float(1 - resid @ resid / sst), "df_resid": int(df), "se_type": "HC3" if robust else "classical"}


def nested_f(y: np.ndarray, base: np.ndarray, extra: np.ndarray) -> dict:
    a = ols(y, base)
    b = ols(y, np.column_stack([base, extra]))
    df1 = a["df_resid"] - b["df_resid"]
    delta = b["r2"] - a["r2"]
    f = (delta / df1) / ((1 - b["r2"]) / b["df_resid"])
    return {"delta_r2": float(delta), "F": float(f), "df": [int(df1), b["df_resid"]],
            "p": float(stats.f.sf(f, df1, b["df_resid"]))}
