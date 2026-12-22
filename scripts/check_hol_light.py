#!/usr/bin/env python3
"""Run a live HOL Light export, replay and standalone verification."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hol-dir", type=Path, default=os.getenv("HOLLIGHT_DIR"),
                        required="HOLLIGHT_DIR" not in os.environ)
    parser.add_argument("--full", action="store_true", help="also load lists and sets")
    args = parser.parse_args()
    names = ["PAIR_EQ", "NOT_SUC", "LEFT_OR_DISTRIB"]
    if args.full:
        names += ["ADD_CLAUSES", "APPEND", "IMAGE_INTERS"]
    run("cargo", "build", "--locked", "--release", "-p", "zkhol-cli")
    run("cargo", "build", "--locked", "--release", "-p", "zkhol-verifier")
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")) / "release"
    cli = target / "zkhol"
    with tempfile.TemporaryDirectory() as d:
        trace = Path(d) / "library.trace"
        stmt = Path(d) / "statement.json"
        proof = Path(d) / "proof.zkhol"
        run(sys.executable, ROOT / "scripts/export_hol_light.py",
            "--hol-dir", args.hol_dir.resolve(), "--through", "define.ml" if args.full else "nums.ml",
            "-o", trace, *names)
        run(cli, "prove", trace, "--statement-only", "-o", stmt)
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
        run(cli, "prove", trace, "-o", proof)
        run(target / "zkhol-verify", proof, "--statement", stmt, "--hol-light-axioms")


if __name__ == "__main__":
    main()
