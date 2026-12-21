# Transparent v5 CPU baseline

Local release build, rustc 1.97.1, Ryzen 5 5600, 12 threads, AVX2, no GPU. Run one warm-up, then five independent executions:

```sh
cargo build --release --locked -p zkhol-cli
for i in 1 2 3 4 5 6; do
  target/release/zkhol bench --steps 128 --fib-n 20 --ram-budget-mb 64 --segment-rows 32
done
```

Workload: 129 HOL+ steps, 147 CV rows, 5 segments, 24 queries. Median of the five measured runs: 0.85 ms lowering, 63.08 ms proving (41.24–84.20 ms), 59.63 ms verification (53.69–66.32 ms), 1139.32 KiB v5 artifact, no SSD spill. Verification here is the in-memory library operation, not file decoding or a separate process. The budget counters only cover tracked table allocations, not process RSS. This small sample is a reproducibility reference, not a throughput guarantee or a comparison between different protocols.
