#!/usr/bin/env python3
"""Prove selected results from HOLTrace's hol_lib.50 and verify them independently."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="uncompressed hol_lib.50")
    parser.add_argument("--cuda", action="store_true", help="build the CUDA prover")
    parser.add_argument("--full", action="store_true", help="also check lists and sets")
    args = parser.parse_args()
    names = ["LEFT_OR_DISTRIB", "PAIR_EQ", "NOT_SUC"]
    if args.full:
        names += ["ADD_CLAUSES", "APPEND", "IMAGE_INTERS"]
    features = ["--features", "cuda"] if args.cuda else []
    run("cargo", "build", "--locked", "--release", "-p", "zkhol-cli", *features)
    run("cargo", "build", "--locked", "--release", "-p", "zkhol-verifier")
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")) / "release"
    prove = [target / "zkhol", "prove", args.library.resolve()]
    for name in names:
        prove.extend(["--theorem", name])
    with tempfile.TemporaryDirectory() as d:
        stmt = Path(d) / "statement.json"
        proof = Path(d) / "proof.zkhol"
        run(*prove, "--statement-only", "-o", stmt)
        data = json.loads(stmt.read_text())
        if [t["name"] for t in data["exported_theorems"]] != names:
            raise SystemExit("unexpected exports")
        if {a["label"] for a in data["axioms_used"]} != {"ETA_AX", "SELECT_AX", "INFINITY_AX"}:
            raise SystemExit("unexpected axiom dependencies")
        types = {t["name"] for t in data["theory"]["types"] if t["defined"]}
        required = {"hol_light.prod", "hol_light.num"}
        if args.full:
            required.add("hol_light.list")
        if not required <= types:
            raise SystemExit(f"missing type definitions {required - types}")
        run(*prove, "-o", proof)
        run(target / "zkhol-verify", proof, "--statement", stmt, "--hol-light-axioms")


if __name__ == "__main__":
    main()
