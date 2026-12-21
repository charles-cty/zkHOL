#!/usr/bin/env bash
# Linux cgroup v2 integration check. Run after building the release CLI.
set -euo pipefail
binary=${1:-target/release/zkhol}
export RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-12}
for mib in 128 64 48 32 24 16; do
    echo "Testing ${mib} MiB with swap disabled"
    systemd-run --user --scope --quiet -p "MemoryMax=${mib}M" -p MemorySwapMax=0 \
        bash -c '
            set -eu
            group=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
            test "$(cat "$group/memory.max")" = "$(($2 * 1048576))"
            test "$(cat "$group/memory.swap.max")" = 0
            rc=0
            output=$("$1" bench --steps 16383 --fib-n 20 2>&1) || rc=$?
            echo "$output"
            cat "$group/memory.peak" "$group/memory.events"
            grep -qx "oom 0" "$group/memory.events"
            grep -qx "oom_kill 0" "$group/memory.events"
            if ((rc != 0)); then
                test "$rc" = 1
                grep -q "insufficient memory" <<< "$output"
                test "$2" -lt 48
            fi
        ' check "$binary" "$mib"
done
