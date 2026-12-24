#!/usr/bin/env python3
"""Run paired release proofs and verify both against one HOLTrace statement."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from time import perf_counter

SIX = ["LEFT_OR_DISTRIB", "PAIR_EQ", "NOT_SUC", "ADD_CLAUSES", "APPEND", "IMAGE_INTERS"]


def digest(path):
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def library_prefix(source, dest, count):
    """Keep all derivations. Limit public exports to the axioms and last judgement."""
    labels = {b"/!ETA_AX\n", b"/!SELECT_AX\n", b"/!INFINITY_AX\n"}
    tags = Counter()
    with source.open("rb") as src, dest.open("xb") as dst:
        for line in src:
            if line.startswith(b"/") and line not in labels:
                continue
            tags[chr(line[0])] += 1
            dst.write(line)
            if tags["t"] == count:
                dst.write(b"/!PREFIX_END\n")
                return tags
    raise ValueError("The requested prefix exceeds the size of the library")


def sample_linux(pid, start, stream):
    """Capture cumulative process I/O and per-thread CPU ticks outside the prover."""
    proc = Path(f"/proc/{pid}")
    try:
        io = dict(re.findall(r"^(read_bytes|write_bytes): (\d+)", (proc / "io").read_text(), re.M))
        tasks = list((proc / "task").iterdir())
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return
    cpu = {}
    for task in tasks:
        try:
            fields = (task / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        cpu[task.name] = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    print(json.dumps(dict(elapsed_s=perf_counter() - start, thread_cpu_s=cpu,
                          **{k: int(v) for k, v in io.items()})), file=stream)


def timed(command, env, log, sample=False):
    with ExitStack() as stack:
        out = stack.enter_context(log.open("x"))
        if sample:
            trace = stack.enter_context(log.with_suffix(".threads.jsonl").open("x"))
            gpu = stack.enter_context(log.with_suffix(".gpu.csv").open("x"))
            fields = "timestamp,index,memory.used,utilization.gpu,utilization.memory"
            monitor = stack.enter_context(subprocess.Popen(
                ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,nounits", "-lms", "100"],
                stdout=gpu))
            stack.callback(monitor.terminate)
        start = perf_counter()
        with subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT) as child:
            if sample:
                while child.poll() is None:
                    sample_linux(child.pid, start, trace)
                    try:
                        child.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        pass
            status = child.wait()
        elapsed = perf_counter() - start
    if status:
        raise RuntimeError(f"Exit {status}. See {log}")
    return elapsed


def profile_data(text):
    """Keep timings for repeated chips separate. Concurrent timings can overlap."""
    data = {}
    for key in ("rules", "witness"):
        line = re.search(rf"^\[{key}\] (.*)", text, re.M)
        if line:
            data[key] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line[1])}
    data["tables"] = [
        dict(name=name, **{k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", fields)})
        for name, fields in re.findall(r"^\[table\] (\w+) (.*)", text, re.M)
    ]
    data["phases_ms"] = {
        name: float(t) for name, t in re.findall(
            r"(?:^\[(?:HOLTrace|zkHOL)\] |\| |^\S+ )(Verify|Select|Recheck|Name index|"
            r"Parse and replay|Setup and import|Runtime wait|Import|Compute witness|Lowering|Prove|Finalize|"
            r"Serialize and persist|Statement transcript|main commitments) ([\d.]+) ms", text, re.M)
    }
    cached = re.search(r"main commitments [\d.]+ ms, (\d+) cached, (\d+) device", text)
    if cached:
        data["main_cache"] = dict(host=int(cached[1]), device=int(cached[2]))
    data["chip_ms"] = [
        dict(chip=chip, phase=phase, ms=float(t))
        for chip, phase, t in re.findall(r"^\[stage\] (\w+) (\w+) ([\d.]+) ms", text, re.M)
    ]
    data["memory_mib"] = {
        name: float(value) for name, value in re.findall(
            r"(Peak RSS|Peak tables|Peak planned|SSD writes|SSD reads): ([\d.]+) MiB", text)
    }
    pool = re.search(r"VRAM pool: ([\d.]+) / ([\d.]+) MiB", text)
    if pool:
        data["vram_mib"] = dict(allocated=float(pool[1]), limit=float(pool[2]))
        data["cuda_jobs"] = {
            name: int(count) for name, count in re.findall(
                r"(CUDA batches|Fused commitments|CUDA errors|CUDA LogUp|AIR|Interpolation|"
                r"OOD|DEEP|FRI folds|Resident folds|Resident quotients|Resident DEEP): (\d+)", text)
        }
    return data


def prove(args, command, statement, run, mode, env):
    path = args.out / f"{run}-{mode}"
    log = path.with_suffix(".log")
    proof = path.with_suffix(".zkhol")
    if mode == "cpu":
        env["ZKHOL_CPU_ONLY"] = "1"
    wall = timed([*command, "-o", proof], env, log, args.sample)
    text = log.read_text()
    if mode == "cuda":
        if ("Tier0GpuCuda" not in text or "CUDA errors: 0" not in text
                or not re.search(r"Fused commitments: [1-9]", text)
                or re.search(r"resident (?:aux|commitment) lost", text)):
            raise RuntimeError(f"CUDA execution incomplete. See {log}")
    elif "Tier1CpuSimd" not in text:
        raise RuntimeError(f"Expected the CPU backend. See {log}")
    if f"Effective target {args.ram_budget_mb} MiB" not in text:
        raise RuntimeError(f"Effective RAM target differs from request. See {log}")
    result = re.search(r"Proved (\d+) HOL\+ steps .*? in ([\d.]+) ms", text)
    if not result:
        raise RuntimeError(f"Missing proof timing. See {log}")
    steps = int(result[1])
    if (args.prefix and steps != args.prefix) or (args.six and steps != 29932):
        raise RuntimeError(f"Unexpected HOL+ count. See {log}")
    prove_s = float(result[2]) / 1000
    check = timed([args.verifier, proof, "--statement", statement, "--hol-light-axioms"],
                  env, path.with_suffix(".verify.log"))
    return dict(run=run, mode=mode, steps=steps, prove_s=prove_s, process_s=wall,
                verify_s=check, prove_steps_s=steps / prove_s, process_steps_s=steps / wall,
                verified_steps_s=steps / (wall + check), proof_bytes=proof.stat().st_size,
                proof_sha256=digest(proof), profile=profile_data(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/zkhol"))
    parser.add_argument("--verifier", type=Path, default=Path("target/release/zkhol-verify"))
    parser.add_argument("--statement", type=Path, help="Independent reference JSON")
    parser.add_argument("--out", type=Path, required=True, help="New directory for logs and proofs")
    parser.add_argument("--sample", action="store_true", help="Collect Linux thread and device samples")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--ram-budget-mb", type=int, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--six", action="store_true", help="Select the six hol_lib.50 regression results")
    group.add_argument("--theorem", action="append", default=[])
    group.add_argument("--prefix", type=int, help="First N judgements of upstream hol_lib.50")
    args = parser.parse_args()
    if min(args.runs, args.ram_budget_mb, args.prefix if args.prefix is not None else 1) < 1:
        parser.error("Counts and RAM budget must be positive")
    args.out.mkdir(parents=True)
    source = args.trace
    tags = None
    if args.prefix:
        source = args.out / "prefix.50"
        tags = library_prefix(args.trace, source, args.prefix)
    args.verifier = args.verifier.resolve()
    cmd = [args.binary.resolve(), "prove", source, "--format", "holtrace",
           "--ram-budget-mb", str(args.ram_budget_mb)]
    for name in SIX if args.six else args.theorem:
        cmd.extend(["--theorem", name])
    env = dict(os.environ, ZKHOL_PROFILE="1")
    env.pop("ZKHOL_CPU_ONLY", None)
    statement = args.statement or args.out / "reference.json"
    if not args.statement:
        timed([*cmd, "--statement-only", "-o", statement], env, args.out / "reference.log")
    manifest = dict(sampling=args.sample, binary_sha256=digest(args.binary), verifier_sha256=digest(args.verifier),
                    input_sha256=digest(source), statement_sha256=digest(statement),
                    reference_from_input=not args.statement, prefix_tags=tags,
                    command=list(map(str, cmd)), samples=[])
    report = args.out / "report.json"
    for run in range(1, args.runs + 1):
        for mode in (["cpu", "cuda"] if run % 2 else ["cuda", "cpu"]):
            for path, key in [(args.binary, "binary"), (args.verifier, "verifier"),
                              (source, "input"), (statement, "statement")]:
                if digest(path) != manifest[key + "_sha256"]:
                    raise RuntimeError(f"{path} changed during measurement")
            sample = prove(args, cmd, statement, run, mode, env.copy())
            manifest["samples"].append(sample)
            report.write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps({k: v for k, v in sample.items() if k != "profile"}), flush=True)
            if sample["proof_sha256"] != manifest["samples"][0]["proof_sha256"]:
                raise RuntimeError("Proof bytes differ")
    manifest["medians"] = {
        mode: {key: median(s[key] for s in manifest["samples"] if s["mode"] == mode)
               for key in ["prove_s", "process_s", "verify_s", "prove_steps_s",
                           "process_steps_s", "verified_steps_s"]}
        for mode in ["cpu", "cuda"]
    }
    report.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
