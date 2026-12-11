"""Careless-responding indicators (Curran, 2016; Meade & Craig, 2012).

Four indicators are computed for each participant. None of them is decisive
alone, so a participant is set aside in the sensitivity analysis only when at
least ``flags_to_exclude`` indicators agree.

* speed: seconds per item below a threshold in any instrument. The survey
  platform stored submission times to the minute, so this is a lower bound.
* longstring: the longest run of identical consecutive answers covers at least
  a given fraction of an instrument, in administration order. Only scales with
  reverse-keyed items count (DERS, LESS-II): answering 0 to every DASS-21 item
  is a plausible honest response for someone without symptoms.
* Mahalanobis distance across the 95 items (chi-square tail).
* even-odd consistency: correlation between scores built from odd and even
  items of each multi-item subscale (after reverse scoring), Spearman-Brown
  corrected; low values indicate inconsistent answering.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def longest_run(row: np.ndarray) -> int:
    best = run = 1
    for a, b in zip(row[:-1], row[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def even_odd(items: pd.DataFrame, keys: dict) -> np.ndarray:
    x = items.copy()
    for inst in ("ders", "less"):
        top = keys[inst]["scale"][1]
        cols = [f"{inst}_{i}" for i in keys[inst]["reverse"]]
        x[cols] = top + 1 - x[cols]
    odd, even = [], []
    for inst in ("ders", "eqr", "dass"):
        for sub in keys[inst]["subscales"].values():
            idx = sub["items"]
            if len(idx) < 4:
                continue
            odd.append(x[[f"{inst}_{i}" for i in idx[0::2]]].mean(axis=1))
            even.append(x[[f"{inst}_{i}" for i in idx[1::2]]].mean(axis=1))
    o, e = np.column_stack(odd), np.column_stack(even)
    r = np.array([np.corrcoef(o[i], e[i])[0, 1] if o[i].std() > 0 and e[i].std() > 0 else np.nan
                  for i in range(len(o))])
    return 2 * r / (1 + r)


def indicators(items: pd.DataFrame, seconds: pd.DataFrame, keys: dict, cfg: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=items.index)
    per_item = []
    for inst in keys["administration_order"]:
        n = keys[inst]["items"]
        cols = [f"{inst}_{i}" for i in range(1, n + 1)]
        per_item.append(seconds[f"sec_{inst}"].to_numpy() / n)
        out[f"longstring_{inst}"] = [longest_run(r) / n for r in items[cols].to_numpy()]
    out["min_seconds_per_item"] = np.min(np.column_stack(per_item), axis=1)
    x = items.to_numpy(float)
    d = x - x.mean(axis=0)
    inv = np.linalg.pinv(np.cov(x.T))
    out["mahalanobis_d2"] = np.einsum("ij,jk,ik->i", d, inv, d)
    out["mahalanobis_p"] = stats.chi2.sf(out["mahalanobis_d2"], x.shape[1])
    out["even_odd"] = even_odd(items, keys)

    out["flag_speed"] = out["min_seconds_per_item"] < cfg["min_seconds_per_item"]
    ls_cols = [f"longstring_{i}" for i in cfg["longstring_instruments"]]
    out["flag_longstring"] = (out[ls_cols] >= cfg["longstring_fraction"]).any(axis=1)
    out["flag_mahalanobis"] = out["mahalanobis_p"] < cfg["mahalanobis_alpha"]
    out["flag_even_odd"] = out["even_odd"].fillna(-1) < cfg["even_odd_min"]
    flags = [c for c in out if c.startswith("flag_")]
    out["n_flags"] = out[flags].sum(axis=1)
    out["exclude"] = out["n_flags"] >= cfg["flags_to_exclude"]
    return out
