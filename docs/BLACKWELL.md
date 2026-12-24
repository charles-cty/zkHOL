# HOLTrace performance on the RTX PRO 4000 Blackwell

The release proved 100,000 HOL+ steps in 314.50 ms. It reached **73,056 steps/s through independent verification**. The six-theorem case reached **15,715 verified steps/s**. The full library check and selection dominated that case.

The 100,000-step prefix exceeded both targets of 50,000 proving steps/s and 30,000 verified steps/s. The six-theorem selection exceeded the proving target only. These results cover two HOL Light library inputs. They give no FLT timing or sustained throughput estimate.

## Paired measurements

The remote host used an AMD EPYC 7443, Ubuntu 24.04, CUDA 12.8, driver 595.112.13 and an RTX PRO 4000 Blackwell with 24,467 MiB reported by `nvidia-smi`. The container allowed 765,000 µs of CPU time per 100,000 µs and 24,000,000,000 bytes of RAM. The runtime detected seven CPU threads. All runs used an 8,192 MiB prover RAM target. No run spilled tables to SSD.

Each pair used the same release executable with automatic CUDA selection and with `ZKHOL_CPU_ONLY=1`. The script alternated their order. Each metric is the median of three runs. The verified rate divides the step count by the sum of the prover and verifier process times for each run. It includes startup, input checks, import, lowering, proving, file output and a separate CPU verification. The medians of the intervals need not add to the median total.

| Steps | Backend | Prove ms | Process s | Verify s | Proving steps/s | Verified steps/s | Peak RSS MiB | GPU pool MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29,932 | CPU | 2,599.68 | 4.040 | 0.234 | 11,514 | 6,999 | 660.0 | — |
| 29,932 | CUDA | 151.34 | 1.678 | 0.234 | 197,780 | 15,715 | 281.0 | 673.6 |
| 100,000 | CPU | 8,453.07 | 9.206 | 0.271 | 11,830 | 10,552 | 2,259.9 | — |
| 100,000 | CUDA | 314.50 | 1.091 | 0.273 | 317,965 | 73,056 | 452.9 | 2,219.6 |

The 100,000-step CUDA run was 26.88× as fast as CPU for proving and 6.92× as fast through verification. It included 25,995 INST, 771 INST_TYPE, 4,772 ABS and 3,073 BETA steps.

### Comparison with the previous release

[Individual measurements](blackwell_runs.csv) cover three series. The baseline used revision `9abda20`. The second series used the new prover with the baseline verifier. The release series used both updated programs from `1e3250d`. The two new series used identical prover binaries. Each series has its own timing samples.

| Steps | Series | CUDA prove ms | CUDA verified steps/s | SubstTable stages ms |
| ---: | --- | ---: | ---: | ---: |
| 29,932 | baseline | 268.97 | 13,073 | 37.72 |
| 29,932 | fixed_verifier | 154.49 | 15,219 | 16.91 |
| 29,932 | release | 151.34 | 15,715 | 16.93 |
| 100,000 | baseline | 536.30 | 53,022 | 101.62 |
| 100,000 | fixed_verifier | 320.63 | 70,965 | 61.04 |
| 100,000 | release | 314.50 | 73,056 | 60.38 |

With the same verifier, CUDA proving time fell by 42.6% for the six theorems and 40.2% for the prefix. Verified throughput rose by 16.4% and 33.8%. SubstTable stage times exclude the initial main commitment pass. Table layouts and multiplicities stayed the same. The six-theorem SubstTable had 130,827 active and 131,072 padded rows. The prefix had 425,070 active and 524,288 padded rows.

### Where the time went

| CUDA release interval in ms | Six theorems | 100,000 steps |
| --- | ---: | ---: |
| Full input C check | 881.4 | 60.3 |
| Selection including name checks | 294.6 | 0 |
| C recheck | 18.9 | 0 |
| Parse and replay | 67.0 | 175.2 |
| Setup and import together | 1,320.9 | 293.0 |
| IR lowering | 90.0 | 350.6 |
| Statement transcript | 52.6 | 53.0 |
| Main commitments | 25.6 | 79.6 |
| Serialization and persistence | 11.7 | 12.8 |

Device startup overlaps import. Statement absorption overlaps main commitments after validation. The transcript still receives all active roots in canonical order before challenge sampling. Host workers generate geometric sequences in independent blocks. The lookup planner uses base field arithmetic and fixed-size, zero-padded tuple keys. A bounded per-thread cache reuses fingerprints of identical short symbol names.

DEEP writes directly into FRI layer zero. Lowering the residency threshold from 16,384 to 8,192 extended rows kept 12 of 13 GPU DEEP jobs resident on the prefix. A sweep on this GPU tested CPU handoff lengths of 64, 128, 256, 512 and 2,048. Median combined FRI and fused DEEP/FRI intervals were 43.55, 43.64, 46.81, 50.13 and 49.89 ms. We selected 128 to avoid the extra round at 64. The 32-SM threshold is a heuristic. Smaller GPUs use 512.

## CUPTI activity

These are separate three-run medians for the 100,000-step prefix. Gaps are intervals with no recorded kernel, copy or memset between the first and last device activities. Kernel time rose by 3.6% as the GPU took more work. Shorter gaps and fewer transfers more than offset that cost.

| Metric | Baseline | Updated |
| --- | ---: | ---: |
| Device span ms | 406.78 | 298.64 |
| Device gaps ms | 243.24 | 141.51 |
| Kernel launches | 1,759 | 1,980 |
| Total kernel ms | 133.94 | 138.82 |
| Poseidon2 row hashes ms | 57.05 | 57.71 |
| Merkle ms | 31.93 | 36.03 |
| NTT butterflies ms | 25.02 | 25.05 |
| AIR kernels ms | 5.47 | 5.48 |
| LogUp kernels ms | 1.42 | 1.43 |
| DEEP kernel ms | 3.98 | 3.98 |
| H2D MiB | 441.71 | 345.95 |
| D2H MiB | 102.13 | 3.46 |
| H2D ms | 23.76 | 17.55 |
| D2H ms | 5.81 | 0.22 |
| Host stream synchronization ms | 4.22 | 3.18 |

Row hashes and Merkle kernels accounted for 67.5% of updated kernel time. The FRI kernels share these groups. The prefix still spent more time in lowering than in proving. A separate 100 ms device sample saw up to 2,456 MiB in use including the driver. Its utilization readings did not capture this short workload. Nsight Compute reported `ERR_NVGPUCTRPERM`. The container had no Nsight Systems CLI. SM throughput, occupancy and bandwidth remain unmeasured. `cuobjdump` reported 40 registers for each of `hash_rows`, `merkle_top` and `deep_rows`, and 207 for `air_6`, with zero stack and local memory for each.

## Reproduction and correctness

Use the [pinned library](HOL_LIGHT.md#library-regression). The six-theorem run checks the entire input before selection and checks the result again. The prefix retains the first 100,000 source judgements and exports the three standard axioms and final judgement. Prefix preparation and reference export occur outside the timed processes.

```sh
export ZKHOL_CUDA_ARCH=120
cargo build --locked --release -p zkhol-cli --features cuda
cargo build --locked --release -p zkhol-verifier
python3 scripts/profile_holtrace.py hol_lib.50 --six --runs 3 --ram-budget-mb 8192 --out six
python3 scripts/profile_holtrace.py hol_lib.50 --prefix 100000 --runs 3 --ram-budget-mb 8192 --out prefix
```

For cross-revision tests, save the baseline programs and pass `--binary`, `--verifier` and `--statement` explicitly. Use each baseline output directory's `reference.json` for later runs. The references came from the source for this regression test. Both matched the SHA-256 digests of the earlier GT 1030 reference files.

All 36 CPU and CUDA runs produced identical bytes for each input. The standalone verifier checked the pinned statements with `--hol-light-axioms`. Compute Sanitizer memcheck reported zero errors for the full prefix proof. Racecheck reported zero hazards for the fused LogUp and quotient test, which also compares the two DEEP paths and rejects stale commitments.

| Artifact | SHA-256 |
| --- | --- |
| Baseline prover | `11b618910ab4e681bb4fd9575b2f0d3cd5382a359982d602f6f454b42c1e45ee` |
| Updated prover | `e0db7771ad9b6c83857290def2afc1f963d4b1ba21a90dd148e4fa5b5832deee` |
| Baseline verifier | `5392fd0e6159c1d5271741359dbb81fd08f53b9cea55158d3a71f84994710cce` |
| Updated verifier | `06a3b93cf41c6e490d7c0db5622d4764550f6e4d96e80ed200fa1bdbb987e6e7` |
| Six-theorem proof | `1f7722dcf45add00188e536cf8e3d07b7691c15289d874563f7bca80df2b63ec` |
| Prefix proof | `0d86016edec6734703fb4e2ee8ae7c767e0aa16b4e5f94a931b49d426b4a9813` |

To collect activity data with the CUDA 12.8 sample, keep prover diagnostics separate from the CUPTI output.

```sh
samples=/usr/local/cuda/extras/CUPTI/samples
nvcc -Xcompiler -fPIC -I"$samples/common" -shared \
  "$samples/cupti_trace_injection/cupti_trace_injection.cpp" -lcuda -lcupti -o trace.so
CUDA_INJECTION64_PATH="$PWD/trace.so" ZKHOL_PROFILE=1 \
  target/release/zkhol prove prefix/prefix.50 --format holtrace --ram-budget-mb 8192 \
  -o profiled.zkhol >prefix.cupti 2>prefix.log
cmp profiled.zkhol prefix/1-cuda.zkhol
python3 scripts/summarize_cupti.py prefix.cupti
```
