# Transparent v5 CPU baseline

## Historical measurements before CPU scheduling

Local release build, rustc 1.97.1, Ryzen 5 5600, 12 threads, AVX2, no GPU. Run one warm-up, then five independent executions:

```sh
cargo build --release --locked -p zkhol-cli
for i in 1 2 3 4 5 6; do
  target/release/zkhol bench --steps 128 --fib-n 20 --ram-budget-mb 64 --segment-rows 32
done
```

The workload had 129 HOL+ steps, 147 CV rows, 5 segments and 24 queries. The median times were 0.85 ms for lowering, 63.08 ms for proving (41.24–84.20 ms) and 59.63 ms for verification (53.69–66.32 ms). The v5 proof used 1139.32 KiB. There was no SSD spill. Verification ran in memory and excluded file decoding. The old budget counters only covered tracked table allocations.

## CPU scheduler and SIMD measurements

Paired local runs compare revision `2f202a2` with `26dfa74` on the same Ryzen 5 5600, WSL2, AVX2 and Rust 1.97.1. Both builds used the locked release profile. Each pair ran in alternating order with 12 Rayon workers. The table gives medians of five processes after one warm-up. The input used fib(20), blowup 4 and 24 queries. Peak RSS came from the prover process's VmHWM, sampled every 2 ms. A late increase just before exit can escape sampling.

| HOL steps | Segment cap | Target MiB | Original prove ms | New prove ms | Throughput ratio | Original RSS MiB | New RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 129 | 32 | 64 | 35.95 | 15.48 | 2.32× | 8.79 | 10.49 |
| 4,096 | 4,096 | 512 | 154.67 | 69.29 | 2.23× | 38.64 | 30.36 |
| 16,384 | 16,384 | 512 | 540.49 | 229.30 | 2.36× | 132.88 | 97.35 |
| 16,384 | 2,048 | 64 | 556.00 | 270.17 | 2.06× | 34.29 | 31.75 |

The small workload used 1.70 MiB more peak RSS with parallel chip batches. The throughput ratio covers proving only. For the large single segment the median verification time changed from 41.17 to 41.45 ms. Use one fewer chain step than the desired HOL count.

```sh
RAYON_NUM_THREADS=12 target/release/zkhol bench --steps 16383 --fib-n 20 --segment-rows 16384 --ram-budget-mb 512
```

To repeat all four comparisons on Linux, build both revisions with the same toolchain and release profile. Pass the two binary paths to the [comparison script](../scripts/compare_cpu.py). Each output line contains the samples, medians and proving speedup for one workload. The script checks the step and segment counts. Run it with enough free memory to keep the same layout.

```sh
python3 scripts/compare_cpu.py target/reference/zkhol target/release/zkhol > target/compare.jsonl
```

With automatic planning, the 16,384-step workload completed in cgroup v2 scopes of 128, 64, 48 and 32 MiB with swap disabled. At 24 and 16 MiB it returned an admission error. All six final scopes reported zero OOM events. The layout can vary with available headroom. In a separate 80 MiB scope a competing process allocated 24 MiB and the prover completed in eight segments.

A workload of 4,096 independent REFL steps on distinct variables produced a 16,384-row term table. With the same segment layout, a 512 MiB target used 63.15 MiB peak RSS and a 48 MiB target used 40.38 MiB. The latter wrote 25.28 MiB and read 122.78 MiB. Both artifacts matched the original bytes and passed the original standalone verifier with a separately generated statement. The [CPU guide](CPU.md) describes memory accounting and limits.
