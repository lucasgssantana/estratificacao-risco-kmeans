"""Writing aggregated results. Nothing participant-level ever passes through here."""
from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT

RESULTS = ROOT / "results"


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if np.isnan(v) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


@dataclass
class Context:
    out: Path = RESULTS
    jobs: int = 1
    quick: bool = False

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.out / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_plain(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                        encoding="utf-8")
        return path

    def write_table(self, name: str, frame: pd.DataFrame, digits: int = 4) -> Path:
        path = self.out / "tables" / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.round(digits).to_csv(path, index=False, lineterminator="\n")
        return path


def environment() -> dict:
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}


def write_manifest(folder: Path = RESULTS) -> Path:
    """SHA-256 of every published numerical result, so anyone can confirm what they downloaded.

    Figures are left out: they are redrawn from these results, and their bytes
    depend on the plotting library's version.
    """
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"
                   and "figures" not in p.relative_to(folder).parts)
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder).as_posix()}" for p in files]
    path = folder / "MANIFEST.sha256"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
