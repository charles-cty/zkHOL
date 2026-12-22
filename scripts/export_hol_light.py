#!/usr/bin/env python3
"""Record kernel steps in a fresh HOL Light session and export a zkHOL trace."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent / "hol_light"


def quote(value):
    return json.dumps(str(value), ensure_ascii=False)


def query(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hol-dir", type=Path, default=os.getenv("HOLLIGHT_DIR"),
                        required="HOLLIGHT_DIR" not in os.environ)
    parser.add_argument("--build-dir", type=Path, default=os.getenv("ZKHOL_HOL_BUILD"),
                        help="directory with pa_j.cmo, bignum.cmo and hol_loader.cmo")
    parser.add_argument("--through", default="define.ml", help="last hol_lib.ml module to load")
    parser.add_argument("--load", type=Path, action="append", default=[], help="trusted extra ML file")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("theorems", nargs="+", help="top-level HOL Light theorem names")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_']*", n) for n in args.theorems):
        parser.error("expected OCaml identifiers")
    if len(set(args.theorems)) != len(args.theorems):
        parser.error("duplicate theorem name")
    src = args.hol_dir.resolve()
    build = (args.build_dir or src).resolve()
    for tool in ["ocaml", "ocamlfind", "camlp5"]:
        if not shutil.which(tool):
            parser.error(f"missing {tool}. See docs/HOL_LIGHT.md")
    for obj in ["pa_j.cmo", "bignum.cmo", "hol_loader.cmo"]:
        if not (build / obj).is_file():
            parser.error(f"missing {build / obj}. See docs/HOL_LIGHT.md")
    modules = re.findall(r'^loads "([^"]+)";;', (src / "hol_lib.ml").read_text(), re.M)
    if args.through not in modules or modules.index(args.through) < modules.index("fusion.ml"):
        parser.error("--through must name fusion.ml or a later module in hol_lib.ml")
    modules = modules[:modules.index(args.through) + 1]
    cmd = ["ocaml", "-noinit", "-noprompt", "-I", "+compiler-libs", "-I", str(build), "-I", query("camlp5", "-where")]
    loads = []
    for pkg, lib in [("camlp-streams", "camlp_streams"), ("zarith", "zarith")]:
        cmd.extend(["-I", query("ocamlfind", "query", pkg)])
        loads.append(f'#load "{lib}.cma";;')
    instructions = ['#directory "+compiler-libs";;', *loads, '#load "camlp5o.cma";;',
                    '#load "pa_j.cmo";;', '#load "bignum.cmo";;', '#load "hol_loader.cmo";;',
                    'include Bignum;;', 'include Hol_loader;;',
                    'file_loader := (fun p -> Toploop.use_silently Format.std_formatter (Toploop.File p));;',
                    'use_file_raise_failure := true;;', 'let temp_path = ref (Filename.get_temp_dir_name ());;',
                    'let float_sqrt = sqrt;;', 'let float_fabs = abs_float;;']
    for module in modules:
        instructions.append(f'loads {quote(module)};;')
        if module == "fusion.ml":
            instructions.append(f'use_file {quote(HERE / "record.ml")};;')
    axioms = []
    if "class.ml" in modules:
        axioms.extend(["ETA_AX", "SELECT_AX"])
    if "nums.ml" in modules:
        axioms.append("INFINITY_AX")

    def named(names):
        return "[" + ";".join(f'({quote(n)},{n})' for n in names) + "]"

    # Save the official theorem identities before loading user code.
    instructions.append(f'use_file {quote(HERE / "export.ml")};;')
    with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as tmp:
        standard = Path(tmp) / "axioms.ml"
        standard.write_text(f'let zk_standard_axioms = {named(axioms)};;\n')
        instructions.append(f'use_file {quote(standard)};;')
        for path in args.load:
            instructions.append(f'loadt {quote(path.resolve())};;')
        trace = Path(tmp) / "out.trace"
        driver = Path(tmp) / "driver.ml"
        selection = Path(tmp) / "selection.ml"
        selection.write_text(f'zk_export {quote(trace)} zk_standard_axioms {named(args.theorems)};;\n')
        instructions.append(f'use_file {quote(selection)};;')
        driver.write_text("\n".join(instructions) + "\n")
        # A single use_file call stops at the first failed phrase, including nested loads.
        run = (f'if Toploop.use_file Format.std_formatter {quote(driver)} then exit 0 else exit 1;;\n'
               'exit 1;;\n')
        env = dict(os.environ, HOLLIGHT_DIR=str(src))
        with tempfile.TemporaryFile(mode="w+b") as log:
            proc = subprocess.run(cmd, input=run.encode(), cwd=src, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode or not trace.exists():
                log.seek(max(0, log.tell() - 3000))
                raise SystemExit(log.read().decode(errors="replace"))
        trace.replace(args.output)


if __name__ == "__main__":
    main()
