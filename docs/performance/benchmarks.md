# Benchmarks

On an RTX PRO 4000 Blackwell, the 100,000-step HOLTrace workload reached **317,965 proving steps/s** and **73,056 steps/s through verification**. Selecting six theorems required a check of the entire library before pruning. That workload reached **15,715 steps/s through verification**.

## HOLTrace workloads

The two workloads use the same [HOL Light library](../guides/hol-light.md#prepare-the-hol-light-library).

- **Six theorems.** The importer checks the full library, selects six results and their dependencies, then checks the pruned trace. The proof contains 29,932 HOL+ steps.
- **Library prefix.** The input contains the first 100,000 judgements. It exports the three standard axioms and the last judgement.

The host used an AMD EPYC 7443, seven detected CPU threads, Ubuntu 24.04, CUDA 12.8 and an RTX PRO 4000 Blackwell with 24,467 MiB of reported VRAM. The container had a 24 GB memory limit. Each run used an 8,192 MiB prover RAM target. No run wrote tables to disk.

| HOL+ steps | Backend | Prove (ms) | Prover process (s) | Verify (s) | Proving steps/s | Verified steps/s | Peak RSS (MiB) | GPU pool (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29,932 | CPU | 2,599.68 | 4.040 | 0.234 | 11,514 | 6,999 | 660.0 | — |
| 29,932 | CUDA | 151.34 | 1.678 | 0.234 | 197,780 | 15,715 | 281.0 | 673.6 |
| 100,000 | CPU | 8,453.07 | 9.206 | 0.271 | 11,830 | 10,552 | 2,259.9 | — |
| 100,000 | CUDA | 314.50 | 1.091 | 0.273 | 317,965 | 73,056 | 452.9 | 2,219.6 |

Each column reports the median of three [individual measurements](measurements.csv). The script alternates CPU and CUDA runs of the same executable. The standalone verifier runs on the CPU in both cases.

- **Proving steps/s** divides the step count by time in the proving stage.
- **Verified steps/s** divides the step count by the combined prover and verifier process times for each run. This includes startup, input checks, import, lowering, proving, file output and verification. Prefix preparation and statement export occur outside the timed processes.

The script computes rates before it takes medians. The median times can therefore give a different rate if you combine them.

### Reproduce the comparison

[Prepare the library](../guides/hol-light.md#prepare-the-hol-light-library) and [configure CUDA](../guides/cuda.md). The commands below target the measured GPU. Use a new output directory for each invocation.

```sh
ZKHOL_CUDA_ARCH=120 cargo build --locked --release -p zkhol-cli --features cuda
cargo build --locked --release -p zkhol-verifier
python3 scripts/profile_holtrace.py hol_lib.50 --six --runs 3 --ram-budget-mb 8192 --out six
python3 scripts/profile_holtrace.py hol_lib.50 --prefix 100000 --runs 3 --ram-budget-mb 8192 --out prefix
```

The [profiling script](../../scripts/profile_holtrace.py) writes logs, proofs and `report.json`. It checks that the proof bytes match across runs for each input. It derives a reference statement from the input unless you supply an [approved statement](../design/trust-model.md#approve-a-statement) with `--statement FILE`.

## CPU workloads

These synthetic workloads ran on a Ryzen 5 5600 with AVX2, 12 Rayon workers and WSL2. Each run included a Fibonacci computation with input 20, a fourfold domain extension and 24 FRI queries. The table gives medians of five processes after one warm-up. Peak RSS uses samples of the prover process's `VmHWM` at 2 ms intervals.

| HOL+ steps | Segment cap | RAM target (MiB) | Prove (ms) | Peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 129 | 32 | 64 | 15.48 | 10.49 |
| 4,096 | 4,096 | 512 | 69.29 | 30.36 |
| 16,384 | 16,384 | 512 | 229.30 | 97.35 |
| 16,384 | 2,048 | 64 | 270.17 | 31.75 |

For 16,384 steps, the smaller segment cap and RAM target reduced peak RSS and increased proving time. See [CPU memory planning](../guides/cpu.md#plan-segments-and-storage) for the effect of the segment cap.

To reproduce a row, set `--steps` to one less than the HOL+ step count. The computation adds one step. This example uses the 16,384-step single segment.

```sh
cargo build --locked --release -p zkhol-cli
RAYON_NUM_THREADS=12 target/release/zkhol bench --steps 16383 --fib-n 20 --segment-rows 16384 --ram-budget-mb 512
```
