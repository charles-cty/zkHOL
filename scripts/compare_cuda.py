"""Compare CUDA proving with CPU proving or a previous CUDA build."""

import argparse
import json
import os
import re
from statistics import median
import subprocess


def measure(binary, steps, gpu):
    env = os.environ.copy()
    if gpu:
        env.pop("ZKHOL_CPU_ONLY", None)
    else:
        env["ZKHOL_CPU_ONLY"] = "1"
    out = subprocess.check_output(
        [binary, "bench", "--steps", str(steps - 1), "--fib-n", "20",
         "--segment-rows", str(steps)], text=True, env=env,
    )
    if gpu:
        if ("Tier0GpuCuda" not in out or not re.search(r"CUDA errors: 0\b", out)
                or not re.search(r"Fused commitments: [1-9]", out)):
            raise RuntimeError(f"Need successful CUDA commitments. Output follows.\n{out}")
    elif "Tier1CpuSimd" not in out:
        raise RuntimeError(out)
    if f"HOL+ steps: {steps} |" not in out or "Segments: 1\n" not in out:
        raise RuntimeError(f"Unexpected proof layout. Output follows.\n{out}")
    return float(re.search(r"Prove: ([\d.]+) ms", out).group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", default="target/release/zkhol")
    parser.add_argument("--baseline", help="Compare against this CUDA binary instead of the CPU.")
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.steps < 256 or args.steps & (args.steps - 1) or args.runs < 1:
        parser.error("Use a power of two >= 256 and a positive run count.")
    reference = "baseline" if args.baseline else "cpu"
    times = {reference: [], "cuda": []}
    for run in range(args.runs + 1):
        for tier in (times if run % 2 else reversed(times)):
            binary = args.baseline if tier == "baseline" else args.binary
            elapsed = measure(binary, args.steps, tier != "cpu")
            if run:
                times[tier].append(elapsed)
    medians = {tier: median(values) for tier, values in times.items()}
    print(json.dumps({"steps": args.steps, "samples_ms": times, "median_ms": medians,
                      "speedup": medians[reference] / medians["cuda"]}))


if __name__ == "__main__":
    main()
