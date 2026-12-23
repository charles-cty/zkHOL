#!/usr/bin/env python3
"""Summarize GPU activity from nvprof --print-api-trace --print-gpu-trace --csv."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

TIME_MS = {"s": 1000, "ms": 1, "us": 1e-3, "ns": 1e-6}
SIZE_MIB = {"GB": 1024, "MB": 1, "KB": 1 / 1024, "B": 1 / 2**20}


def kernel_group(name):
    # nvprof prefixes template instantiations with their return type.
    stem = name.removeprefix("void ").split("<", 1)[0]
    if stem.startswith(("ntt_", "kernel_ntt_")):
        return "ntt"
    if stem.startswith("reverse_"):
        return "reverse_and_coset"
    if stem.startswith("air_"):
        return "air"
    if stem.startswith("slots_") or stem in ("sum_slots", "scan_blocks", "add_offsets"):
        return "logup"
    if stem in ("kernel_merkle_layer", "merkle_top"):
        return "merkle"
    if stem in ("fold", "gather_fri"):
        return "fri_fold_and_gather"
    return stem


def summarize(path, *, include_kernels=False):
    kernels = Counter()
    kernel_times = Counter()
    kernel_counts = Counter()
    registers = {}
    copies = Counter()
    sizes = Counter()
    launches = 0
    sync = 0
    intervals = []
    devices = set()
    with path.open(newline="") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("=="))
        units = next(rows)
        start_scale = TIME_MS[units["Start"]]
        time_scale = TIME_MS[units["Duration"]]
        size_scale = SIZE_MIB[units["Size"]]
        for row in rows:
            duration = float(row["Duration"]) * time_scale
            name = row["Name"].split("(", 1)[0]
            if name == "cudaStreamSynchronize":
                sync += duration
            if not row["Device"]:
                continue
            devices.add(row["Device"])
            start = float(row["Start"]) * start_scale
            intervals.append((start, start + duration))
            if row["Grid X"]:
                launches += 1
                kernels[kernel_group(name)] += duration
                if include_kernels:
                    kernel_times[name] += duration
                    kernel_counts[name] += 1
                    count = row.get("Registers Per Thread", "")
                    if count and count.isdecimal():
                        registers[name] = max(registers.get(name, 0), int(count))
            elif name.startswith("[CUDA") and row["Size"]:
                copies[name] += duration
                sizes[name] += float(row["Size"]) * size_scale
    if len(devices) != 1 or not launches:
        raise ValueError(f"{path} must contain a single-device GPU trace with kernels")
    intervals.sort()
    first = end = intervals[0][0]
    gap = 0
    for start, stop in intervals:
        gap += max(0, start - end)
        end = max(stop, end)

    def rounded(values):
        return {k: round(v, 3) for k, v in sorted(values.items())}

    result = dict(device=devices.pop(), launches=launches,
                  kernel_total_ms=round(sum(kernels.values()), 3), kernel_ms=rounded(kernels),
                  copy_ms=rounded(copies), copy_mib=rounded(sizes),
                  span_ms=round(end - first, 3), gpu_gap_ms=round(gap, 3),
                  stream_sync_ms=round(sync, 3) if sync else None)
    if include_kernels:
        result["kernels"] = {
            name: dict(ms=round(duration, 3), launches=kernel_counts[name],
                       max_registers_per_thread=registers.get(name))
            for name, duration in kernel_times.most_common()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernels", action="store_true",
                        help="List kernel variants by total time with launch and register counts")
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(p): summarize(p, include_kernels=args.kernels) for p in args.traces}, indent=2))
