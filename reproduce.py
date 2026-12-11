"""Reproduce the study.

  python reproduce.py verify
      Anyone can run this. Checks the SHA-256 of every published result and
      recounts the Monte Carlo p-values from the stored null distributions.

  python reproduce.py run --data PRIVATE_FOLDER [--jobs 4] [--quick] [--steps ...]
      Authorised researchers only. Verifies the private inputs against
      config/inputs_sha256.json, reruns the analyses and rewrites results/.

  python reproduce.py figures
      Redraws every figure from the published results (no private data needed).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from erprofiles.io import RESULTS, Context, environment, write_manifest  # noqa: E402

STEPS = ["partition", "nulls", "mixtures", "stability", "distress", "cv", "screening", "detectability", "surrogate"]
FILES = {"partition": "s01_partition", "nulls": "s02_null_models", "mixtures": "s03_mixtures",
         "stability": "s04_stability", "distress": "s05_distress", "cv": "s06_cross_validation",
         "screening": "s07_screening", "detectability": "s08_detectability", "figures": "s09_figures",
         "surrogate": "s10_surrogate"}


def load(step: str):
    return importlib.import_module(f"analysis.{FILES[step]}")


def run(args) -> None:
    from erprofiles.data import load_study
    study = load_study(args.data)
    ctx = Context(jobs=args.jobs, quick=args.quick, out=args.out)
    steps = args.steps or STEPS
    shared = load("partition").run(study, ctx)
    print("partition", shared["labels"][2].sum(), "in the higher-distress profile")
    for step in steps:
        if step == "partition":
            continue
        t = time.time()
        module = load(step)
        needs_labels = "labels" in module.run.__code__.co_varnames
        module.run(study, ctx, shared["labels"]) if needs_labels else module.run(study, ctx)
        print(f"{step:<14} done in {time.time() - t:6.1f} s")
    previous = ctx.out / "00_run.json"
    done = json.loads(previous.read_text(encoding="utf-8"))["steps"] if previous.is_file() else []
    meta = {"environment": environment(), "inputs_sha256": study.digests, "quick": args.quick,
            "steps": [s for s in STEPS if s in set(done) | {"partition"} | set(steps)]}
    ctx.write_json("00_run", meta)
    if not args.quick:
        load("figures").run(ctx)
        write_manifest(ctx.out)


def verify(_args) -> None:
    import numpy as np
    manifest = RESULTS / "MANIFEST.sha256"
    bad = []
    lines = manifest.read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = RESULTS / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(name)
    if bad:
        raise SystemExit("Modified or missing result files: " + ", ".join(bad))
    summary = json.loads((RESULTS / "02_null_models.json").read_text(encoding="utf-8"))
    for name, info in summary["scenarios"].items():
        for code, test in info["tests"].items():
            v = np.load(RESULTS / "null_distributions" / f"{name}__{code}.npy", allow_pickle=False)
            b = int((v >= info["observed"][code[-2:]]).sum())
            if b != test["exceedances"] or abs((b + 1) / (len(v) + 1) - test["p"]) > 1e-12:
                raise SystemExit(f"Recount mismatch in {name}/{code}")
    n_vectors = sum(len(i["tests"]) for i in summary["scenarios"].values())
    print(f"{len(lines)} result files match the manifest; {n_vectors} null distributions recounted.")


def figures(_args) -> None:
    load("figures").run(Context())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    sub.add_parser("figures")
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--quick", action="store_true", help="fewer replicates, for a smoke test")
    r.add_argument("--steps", nargs="+", choices=STEPS)
    r.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    {"verify": verify, "run": run, "figures": figures}[args.command](args)


if __name__ == "__main__":
    main()
