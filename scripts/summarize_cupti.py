#!/usr/bin/env python3
"""Summarize single-device CUDA 12.8 cupti_trace_injection sample output."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from summarize_nvprof import kernel_group

ACTIVITY = re.compile(
    r'^(CONCURRENT_KERNEL|MEMCPY "[^"]+"|MEMSET|RUNTIME) '
    r'\[ (\d+), (\d+) \] duration (\d+), (.*)')
DEVICE = re.compile(r'^\s*deviceId (\d+),')


def kernel_name(raw):
    # zkHOL kernels have global C++ names. The leading number gives the
    # identifier length even for templates and names that end in digits.
    match = re.match(r'_Z(\d+)', raw)
    if match:
        start = match.end()
        return raw[start:start + int(match[1])]
    return raw.split("(", 1)[0]


def summarize(path):
    kernels = Counter()
    copies = Counter()
    sizes = Counter()
    intervals = []
    devices = set()
    sync = launches = api_launches = 0
    with path.open() as lines:
        for line in lines:
            device = DEVICE.match(line)
            if device:
                devices.add(int(device[1]))
            record = ACTIVITY.match(line)
            if not record:
                continue
            kind, start, end, duration, fields = record.groups()
            ns = int(duration)
            if kind == "RUNTIME":
                if fields.startswith('"cudaStreamSynchronize_'):
                    sync += ns
                if fields.startswith('"cudaLaunchKernel_'):
                    api_launches += 1
                continue
            intervals.append((int(start), int(end)))
            if kind == "CONCURRENT_KERNEL":
                name = kernel_name(fields.split('"')[1])
                kernels[kernel_group(name)] += ns
                launches += 1
            elif kind.startswith("MEMCPY"):
                direction = kind.split('"')[1]
                copies[direction] += ns
                sizes[direction] += int(re.search(r'\bsize (\d+),', fields)[1])
    if len(devices) != 1 or not launches or launches != api_launches:
        raise ValueError(f"{path} requires one device and a complete trace "
                         f"({launches} kernels, {api_launches} runtime launches)")
    # Overlapping activity counts once when measuring the idle intervals.
    intervals.sort()
    first = end = intervals[0][0]
    gap = 0
    for start, stop in intervals:
        gap += max(0, start - end)
        end = max(stop, end)

    def scaled(values, unit=1e6):
        return {k: round(v / unit, 3) for k, v in sorted(values.items())}

    return dict(device=devices.pop(), launches=launches,
                kernel_total_ms=round(sum(kernels.values()) / 1e6, 3),
                kernel_ms=scaled(kernels), copy_ms=scaled(copies),
                copy_mib=scaled(sizes, 2**20), span_ms=round((end - first) / 1e6, 3),
                gpu_gap_ms=round(gap / 1e6, 3), stream_sync_ms=round(sync / 1e6, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(p): summarize(p) for p in args.traces}, indent=2))
