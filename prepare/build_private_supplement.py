"""Build the private supplementary file used by the screening and period analyses.

Run once, by the authorised researcher, on the original survey export. The
script keeps only what the analyses need, in the canonical pid order:

* seconds spent on each instrument (from per-instrument submission timestamps),
* year of participation,
* coded marital status, income band and student status.

Identifier fields flagged in the REDCap data dictionary (name, telephone,
e-mail, record id) are dropped before anything else happens. Absolute dates are
reduced to the year. The output stays in the private folder; only its SHA-256
digest goes into ``config/inputs_sha256.json``.

Usage
-----
python prepare/build_private_supplement.py --data PRIVATE_FOLDER \
    --export REDCAP_EXPORT.xls --dictionary REDCAP_DICTIONARY.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = [f"{inst}_{i}" for inst, n in (("ders", 36), ("eqr", 10), ("less", 28), ("dass", 21))
         for i in range(1, n + 1)]
FORMS = [  # REDCap form timestamps, in administration order
    "dados_scio_demogrficos_timestamp",
    "escala_de_dificuldade_de_regulao_emocional_timestamp",
    "questionrio_de_regulao_emocional_timestamp",
    "escala_de_esquemas_emocionais_de_leahy_timestamp",
    "escala_de_ansiedade_depresso_e_estresse_dass21_timestamp",
]
CONSENT = "termo_de_consentimento_livre_e_esclarecido_tcle_av_timestamp"
KEEP_CODED = {"estado_civil": "marital_status", "renda_mensal": "income_band", "estudante": "student"}


def numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")


def identifiers(dictionary: Path) -> set[str]:
    with dictionary.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    flag = rows[0].index("Identifier?")
    return {r[0] for r in rows[1:] if len(r) > flag and r[flag].strip().lower() == "y"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="private folder with the verified inputs")
    ap.add_argument("--export", type=Path, required=True, help="REDCap data export (.xls/.xlsx/.csv)")
    ap.add_argument("--dictionary", type=Path, required=True, help="REDCap data dictionary (.csv)")
    args = ap.parse_args()

    reader = pd.read_csv if args.export.suffix.lower() == ".csv" else pd.read_excel
    export = reader(args.export, dtype=str)
    drop = (identifiers(args.dictionary) - {"id_registro"}) | {c for c in export if c.startswith("Unnamed")}
    export = export.drop(columns=[c for c in drop if c in export])
    export["id_registro"] = numeric(export["id_registro"])
    per_record = export.groupby("id_registro").first()

    hist = pd.read_csv(args.data / "BANCO_DE_DADOS_REFORMADO.csv", sep=";", encoding="utf-8-sig", dtype=str)
    hist.columns = hist.columns.str.strip()
    hist["id_registro"] = numeric(hist["id_registro"])
    hist = hist[hist["id_registro"].notna() & numeric(hist["genero"]).isin([0, 1])]
    responses = hist[ITEMS].apply(numeric)
    complete = hist[responses.notna().all(axis=1)]

    anon = pd.read_csv(args.data / "BASE_ANONIMIZADA_n238_v2_faixas.csv")
    signature = {tuple(r): i for i, r in enumerate(anon[ITEMS].to_numpy())}
    if len(signature) != len(anon):
        raise ValueError("Item signatures are not unique; the link would be ambiguous.")
    link = {}
    for rid, row in zip(complete["id_registro"], complete[ITEMS].apply(numeric).to_numpy()):
        link[signature[tuple(row.astype(int))]] = rid
    if len(link) != len(anon):
        raise ValueError("Could not link every analysed participant to the export.")
    ids = [link[i] for i in range(len(anon))]

    rec = per_record.loc[ids]
    if not np.array_equal(rec[ITEMS].apply(numeric).to_numpy(), anon[ITEMS].to_numpy()):
        raise ValueError("Export and analysed responses differ.")
    stamps = rec[FORMS].apply(pd.to_datetime, errors="coerce")
    seconds = stamps.diff(axis=1).iloc[:, 1:].apply(lambda s: s.dt.total_seconds())
    seconds.columns = ["sec_ders", "sec_eqr", "sec_less", "sec_dass"]
    year = pd.to_datetime(rec[CONSENT], errors="coerce").dt.year

    out = pd.DataFrame({"pid": anon["pid"].to_numpy()})
    out[seconds.columns] = seconds.to_numpy()
    out["year"] = year.to_numpy()
    for src, dst in KEEP_CODED.items():
        out[dst] = numeric(rec[src]).to_numpy()
    path = args.data / "supplement_n238.csv"
    out.to_csv(path, index=False, lineterminator="\n")
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
