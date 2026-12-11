"""Loading, integrity checks and scoring.

Participant-level files live outside the repository. They are identified by
their SHA-256 digests in ``config/inputs_sha256.json``; the pipeline refuses to
run on anything else.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"

ANON = "BASE_ANONIMIZADA_n238_v2_faixas.csv"
DIMS = "D22_scored.csv"
SCORED = "scored_238.csv"
ZMAT = "Z.npy"
HISTORICAL = "BANCO_DE_DADOS_REFORMADO.csv"
USP = "USP.CSV"
SUPPLEMENT = "supplement_n238.csv"

OUTCOMES = {"depressao": "depression", "ansiedade": "anxiety", "estresse": "stress"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config() -> dict:
    study = yaml.safe_load((CONFIG / "study.yaml").read_text(encoding="utf-8"))
    study["instruments"] = json.loads((CONFIG / "instruments.json").read_text(encoding="utf-8"))
    return study


def verify_inputs(folder: Path, required: tuple[str, ...] | None = None) -> dict[str, str]:
    """Check every private input against the manifest before anything is read."""
    manifest = json.loads((CONFIG / "inputs_sha256.json").read_text(encoding="utf-8"))
    names = required or tuple(manifest)
    found = {}
    for name in names:
        path = Path(folder) / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing private input: {name}")
        digest = sha256(path)
        if digest != manifest[name]:
            raise ValueError(f"Input does not match the manifest: {name}")
        found[name] = digest
    return found


def item_columns(instrument: str, n: int) -> list[str]:
    return [f"{instrument}_{i}" for i in range(1, n + 1)]


def score(items: pd.DataFrame, keys: dict) -> pd.DataFrame:
    """Score the 22 clustering dimensions from raw item responses."""
    x = items.copy()
    for inst in ("ders", "less"):
        top = keys[inst]["scale"][1]
        cols = [f"{inst}_{i}" for i in keys[inst]["reverse"]]
        x[cols] = top + 1 - x[cols]
    out = {}
    for inst in ("eqr", "less", "ders"):
        spec = keys[inst]
        for name, sub in spec["subscales"].items():
            block = x[[f"{inst}_{i}" for i in sub["items"]]]
            out[name] = block.sum(axis=1) if spec["aggregate"] == "sum" else block.mean(axis=1)
    return pd.DataFrame(out)[keys["clustering_dimensions"]]


def less_factors(items: pd.DataFrame, keys: dict) -> pd.DataFrame:
    spec = keys["less"]["empirical_factors"]
    out = pd.DataFrame(index=items.index)
    for j in range(1, 6):
        block = items[[f"less_{i}" for i in spec[f"F{j}"]]].copy()
        if j == 5:
            rev = [f"less_{i}" for i in spec["F5_reverse_raw"]]
            block[rev] = 7 - block[rev]
        out[f"F{j}"] = block.mean(axis=1)
    return out


def cronbach_alpha(block: pd.DataFrame) -> float:
    k = block.shape[1]
    return float(k / (k - 1) * (1 - block.var(ddof=1).sum() / block.sum(axis=1).var(ddof=1)))


@dataclass
class Study:
    """Everything the analyses need, in the canonical (anonymised-ID) order."""
    cfg: dict
    items: pd.DataFrame            # 95 raw item responses
    dims: pd.DataFrame             # 22 clustering dimensions
    z: np.ndarray                  # standardised dimensions
    outcomes: pd.DataFrame         # DASS-21 subscales (x2)
    ders_total: np.ndarray
    age: np.ndarray
    female: np.ndarray             # 1 = woman, 0 = man
    deposited: dict[int, np.ndarray]
    supplement: pd.DataFrame | None = None
    folder: Path | None = None
    digests: dict = field(default_factory=dict)

    @property
    def keys(self) -> dict:
        return self.cfg["instruments"]

    def scenario_matrices(self) -> dict[str, pd.DataFrame]:
        """Variable-composition sensitivity scenarios (main + four alternatives)."""
        keys = self.keys
        reversed_items = self.items.copy()
        for inst in ("ders", "less"):
            top = keys[inst]["scale"][1]
            cols = [f"{inst}_{i}" for i in keys[inst]["reverse"]]
            reversed_items[cols] = top + 1 - reversed_items[cols]
        alphas = {}
        for inst in ("ders", "eqr", "less"):
            for name, sub in keys[inst]["subscales"].items():
                alphas[name] = cronbach_alpha(reversed_items[[f"{inst}_{i}" for i in sub["items"]]])
        ders = list(keys["ders"]["subscales"])
        erq = ["supressao", "reavaliacao"]
        reliable = self.dims[[c for c in self.dims if alphas[c] >= 0.50]]
        if reliable.shape[1] != 16:
            raise ValueError("The alpha >= .50 selection should keep 16 dimensions.")
        return {
            "main_22": self.dims,
            "alpha_ge_050_16": reliable,
            "less_factors_13": pd.concat([self.dims[erq + ders], less_factors(self.items, keys)], axis=1),
            "ders_erq_8": self.dims[erq + ders],
            "without_duration_21": self.dims.drop(columns="duracao"),
        }

    def less_total(self) -> np.ndarray:
        keys = self.keys["less"]
        block = self.items[item_columns("less", 28)].copy()
        cols = [f"less_{i}" for i in keys["reverse"]]
        block[cols] = 7 - block[cols]
        return block.sum(axis=1).to_numpy(float)


def load_study(folder: Path, with_supplement: bool = True) -> Study:
    cfg = load_config()
    keys = cfg["instruments"]
    required = (ANON, DIMS, SCORED, ZMAT) + ((SUPPLEMENT,) if with_supplement else ())
    digests = verify_inputs(folder, required)
    anon = pd.read_csv(folder / ANON)
    dims = pd.read_csv(folder / DIMS)
    scored = pd.read_csv(folder / SCORED)
    z_archived = np.load(folder / ZMAT, allow_pickle=False)

    if not anon["pid"].is_monotonic_increasing:
        raise ValueError("The anonymised file must be sorted by pid (canonical order).")
    items = anon[sum((item_columns(i, keys[i]["items"]) for i in ("ders", "eqr", "less", "dass")), [])]
    rescored = score(items, keys)
    np.testing.assert_allclose(rescored.to_numpy(), dims.to_numpy(), atol=1e-12, rtol=0)
    z = StandardScaler().fit_transform(dims.to_numpy())
    np.testing.assert_allclose(z, z_archived, atol=1e-12, rtol=0)

    outcomes = pd.DataFrame({
        OUTCOMES[k]: 2 * items[[f"dass_{i}" for i in v["items"]]].sum(axis=1)
        for k, v in keys["dass"]["subscales"].items()
    }).astype(float)
    for pt, en in OUTCOMES.items():
        np.testing.assert_array_equal(outcomes[en].to_numpy(), scored[pt].to_numpy(dtype=float))
    np.testing.assert_array_equal(anon["genero"].to_numpy(), scored["genero"].to_numpy())

    supplement = None
    if with_supplement:
        supplement = pd.read_csv(folder / SUPPLEMENT)
        if not (supplement["pid"].to_numpy() == anon["pid"].to_numpy()).all():
            raise ValueError("Supplement rows must follow the canonical pid order.")

    return Study(
        cfg=cfg, items=items, dims=dims, z=np.ascontiguousarray(z), outcomes=outcomes,
        ders_total=dims[list(keys["ders"]["subscales"])].sum(axis=1).to_numpy(float),
        age=scored["idade"].to_numpy(float), female=scored["genero"].to_numpy(int),
        deposited={2: anon["perfil_k2_ref"].to_numpy(), 3: anon["perfil_k3_ref"].to_numpy()},
        supplement=supplement, folder=Path(folder), digests=digests,
    )
