"""Compare two Linux zkHOL release binaries with the same proof settings."""

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import time


def measure(binary, steps, cap, budget):
    command = [
        binary, "bench", "--steps", str(steps - 1), "--fib-n", "20",
        "--segment-rows", str(cap), "--ram-budget-mb", str(budget),
    ]
    peak_kib = 0
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "RAYON_NUM_THREADS": "12"},
    ) as process:
        status = Path(f"/proc/{process.pid}/status")
        while process.poll() is None:
            try:
                match = re.search(r"VmHWM:\s+(\d+)", status.read_text())
                if match:
                    peak_kib = max(peak_kib, int(match[1]))
            except (FileNotFoundError, ProcessLookupError):
                break
            time.sleep(0.002)
        out, _ = process.communicate()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    if not peak_kib:
        raise RuntimeError("Cannot sample VmHWM. Run this check on Linux.")
    row = {"peak_mib": peak_kib / 1024}
    for key, label in [
        ("lower_ms", "IR Lower"), ("prove_ms", "Prove"), ("verify_ms", "Verify"),
        ("proof_kib", "Proof Size"), ("segments", "Segments"), ("steps", "HOL+ steps"),
    ]:
        match = re.search(re.escape(label) + r": ([\d.]+)", out)
        if not match:
            raise RuntimeError(f"Missing {label} in {out}")
        row[key] = float(match[1])
    if row["steps"] != steps or row["segments"] != (steps + cap - 1) // cap:
        raise RuntimeError(f"Unexpected segment layout in {out}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="Path to the original release binary")
    parser.add_argument("candidate", help="Path to the new release binary")
    args = parser.parse_args()
    binaries = {"reference": args.reference, "candidate": args.candidate}
    for steps, cap, budget in [
        (129, 32, 64), (4096, 4096, 512), (16384, 16384, 512), (16384, 2048, 64),
    ]:
        samples = {key: [] for key in binaries}
        for run in range(6):
            for key in (binaries if run % 2 else reversed(binaries)):
                row = measure(binaries[key], steps, cap, budget)
                if run:
                    samples[key].append(row)
        medians = {
            key: {k: median(row[k] for row in rows) for k in rows[0]}
            for key, rows in samples.items()
        }
        ratio = medians["reference"]["prove_ms"] / medians["candidate"]["prove_ms"]
        print(json.dumps({
            "steps": steps, "cap": cap, "target_mib": budget, "speedup": ratio,
            "medians": medians, "samples": samples,
        }), flush=True)


if __name__ == "__main__":
    main()
