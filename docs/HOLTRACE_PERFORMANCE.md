# HOLTrace performance on the GT 1030

The six-theorem CUDA proof took 6.056 s, down from 14.039 s. For 100,000 steps the time fell from 93.000 s to 14.714 s. The new witness fits in memory for both workloads. The Ryzen 5 5600 still completes both proofs faster than the GT 1030.

These measurements cover HOL Light library proofs. There is no FLT certificate, Blackwell measurement or sustained throughput result for a 24 GiB system in this report.

## Reproduce the comparison

Use the [pinned HOL Light library](HOL_LIGHT.md#library-regression). The SHA-256 of the uncompressed file was `96c2a80e050b34d34357cb69d5010d521e0c1f8f58067c73ea46082cd733e93e`. The test host ran Ubuntu 24.04 in WSL2 with 12 logical CPUs, 15,938 MiB RAM, a 4 GiB GT 1030, NVIDIA driver 581.57 and CUDA 12.9.

```sh
export ZKHOL_CUDA_ARCH=61 ZKHOL_CUDA_DEVICE=0
cargo build --locked --release -p zkhol-cli --features cuda
cargo build --locked --release -p zkhol-verifier
python3 scripts/profile_holtrace.py hol_lib.50 --six --runs 3 --ram-budget-mb 8192 --out six
python3 scripts/profile_holtrace.py hol_lib.50 --prefix 100000 --ram-budget-mb 8192 --out prefix100
```

Use a new output directory per measurement. For a comparison across revisions, pass the same reference with `--statement FILE` and select each release binary with `--binary FILE`. For other GPUs, set the architecture and device as described in the [CUDA guide](GPU.md). For a recorded trace use `--theorem NAME` and an independently reviewed statement. A reference generated from the input only tests regression and interoperability.

Each pair uses one executable, one input and the same 8,192 MiB effective prover RAM target. The script sets `ZKHOL_CPU_ONLY=1` for CPU runs and removes it for CUDA runs. It checks the selected tier, CUDA activity, errors, step count for fixed workloads, proof bytes and independent verification with `--hol-light-axioms`. It alternates the order of the two modes. All completed pairs passed. The witness layout changes commitments across revisions.

The six-theorem case includes full C verification, selection and a second C check. The prefixes retain all derivations through the requested number of source judgements. They retain the three standard axiom labels and export the final judgement. Each prefix is a separate input file. No pruning runs on it. The prefixes do not establish a chain of verified dependencies between files.

## Throughput

The reference was Git revision `1540ced`. Each six-theorem column is the median of three runs. The prefixes have one run per mode. Profiling logs were enabled. Setup of the fixture and reference file ran separately. No run was dropped as warm-up.

| HOL+ steps | Input | Old CPU s | New CPU s | Old CUDA s | New CUDA s | CUDA speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | Prefix | 2.572 | 1.263 | 6.592 | 2.034 | 3.24× |
| 29,932 | Six theorems | 5.790 | 3.449 | 14.039 | 6.056 | 2.32× |
| 100,000 | Prefix | 72.694 | 8.754 | 93.000 | 14.714 | 6.32× |

Proving includes all host and device work in the prover call. Process time runs from launch to exit, including input, checks, initialization, replay, lowering, proving, assembly and file output. Verified throughput divides HOL+ steps by the sum of process time and a separate verifier process time. The script takes the median of each metric independently.

| Steps | Mode | Prove steps/s | Process s | Process steps/s | Verify s | Verified steps/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | CPU | 12,971 | 1.363 | 12,017 | 0.130 | 10,971 |
| 16,384 | CUDA | 8,055 | 2.322 | 7,055 | 0.137 | 6,662 |
| 29,932 | CPU | 8,680 | 4.724 | 6,337 | 0.232 | 6,040 |
| 29,932 | CUDA | 4,942 | 7.540 | 3,970 | 0.241 | 3,847 |
| 100,000 | CPU | 11,423 | 9.422 | 10,614 | 0.266 | 10,322 |
| 100,000 | CUDA | 6,796 | 15.587 | 6,416 | 0.281 | 6,302 |

The 100,000-step input contains 25,995 INST, 771 INST_TYPE, 4,772 ABS and 3,073 BETA records. The six-theorem selection contains 7,422, 308, 1,444 and 1,013 respectively. The selected proof and the prefixes have different inference mixes. Avoid fitting a single linear growth model to these points.

## Witness and memory

The reference already indexed substitution and hypothesis scans. The new importer shares full typed maps across judgements and evaluates each distinct substitution node once per operation and relevant binder depth. Source lambdas create terms without ABS inference rows. Lowering counts all root consumers and each edge from each live provider once. Two equal children still require two lookups. The proof rules, AIR, FRI configuration and verifier checks stay in force.

| Steps | Old active SubstTable | New active | Old padded | New padded | Old → new main table MiB | Old → new CUDA peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 145,834 | 56,343 | 262,144 | 65,536 | 38 → 9.5 | 995 → 306 |
| 29,932 | 407,139 | 131,523 | 524,288 | 262,144 | 76 → 38 | 1,893 → 743 |
| 100,000 | 1,471,241 | 427,217 | 2,097,152 | 524,288 | 304 → 76 | 4,627 → 1,588 |
| 1,000,000 | 24,683,088 | 4,780,176 | 33,554,432 | 8,388,608 | 4,864 → 1,216 | Incomplete |

[All table counts](holtrace_tables.csv) include the 38 main SubstTable columns. The sizes use padded rows × columns × 4 bytes. They exclude LDE, auxiliary data, trees and scratch. The old active counts came from a separate build with a counter before padding. Each table rounds up to a power of two with a minimum of eight rows. The six-theorem substitution table still exceeds 131,072 rows by 451.

At 100,000 steps, both old backends wrote 2,521 MiB and read 6,899 MiB through the prover's SSD store. Both new runs recorded zero spill I/O. The large speedup includes the change in memory mode. The six-theorem and 100,000-step CUDA pools used 668 and 1,336 MiB respectively. The process RSS excludes the C tools. The prover budget does not bound the complete process tree.

## Time by stage

These host intervals in milliseconds come from the second six-theorem CUDA run and the 100,000-step CUDA run. The importer parses records as it replays them. HOL witness construction occurs inside replay and lowering. The separate compute witness counter concerns the CV engine. A cached main commitment is charged in the global pass.

| Stage | Six theorems | Prefix 100,000 |
| --- | ---: | ---: |
| C verification | 747.87 | 51.11 |
| Selection including original name checks | 274.71 | 0 |
| C recheck | 16.35 | 0 |
| Name index | 1.88 | 5.93 |
| Rust parse and HOL+ replay | 48.72 | 157.95 |
| Compute witnesses | 0.03 | 0.01 |
| IR lowering and kernel release | 107.93 | 376.33 |
| All main commitments | 1,418.45 | 3,487.61 |
| SubstTable LogUp | 91.76 | 176.20 |
| SubstTable auxiliary commitment | 1,116.44 | 2,350.55 |
| SubstTable AIR | 358.08 | 700.41 |
| SubstTable quotient | 372.21 | 746.66 |
| SubstTable OOD | 160.59 | 310.78 |
| SubstTable DEEP | 76.43 | 151.83 |
| SubstTable FRI | 205.00 | 403.73 |
| SubstTable opening | 0.22 | 0.23 |
| Serialize and persist | 8.82 | 9.73 |

The full SubstTable job after the main pass took 2.39 s and 4.86 s respectively. The report JSON records the other chips. Host intervals can overlap. A separate six-theorem device trace used `nvprof --print-api-trace --print-gpu-trace --csv --log-file trace.csv` before the prover command. The following device intervals come from that run and the reference GPU trace.

| Metric | Reference | Updated |
| --- | ---: | ---: |
| Kernel launches | 1,967 | 1,711 |
| All kernels ms | 10,771.9 | 4,652.6 |
| Bit reversal ms | 2,223.4 | 176.7 |
| NTT butterflies ms | 3,824.2 | 1,319.2 |
| Scaling ms | 144.6 | 92.7 |
| Poseidon2 row hashing ms | 2,379.5 | 1,588.0 |
| Merkle layers ms | 790.7 | 563.0 |
| LogUp slots and scan ms | 65.3 | 41.6 |
| AIR kernels ms | 795.0 | 507.6 |
| OOD kernels ms | 405.6 | 270.1 |
| DEEP kernels ms | 121.5 | 78.7 |
| FRI fold and gather ms | 12.4 | 8.6 |
| H2D MiB / ms | 2,354.1 / 850.7 | 875.1 / 289.3 |
| D2H MiB / ms | 2,566.2 / 853.0 | 896.3 / 289.6 |
| Gaps between captured device operations ms | 2,675.4 | 735.0 |

NTT, scaling and hash kernels serve several stages, including LDE and FRI. LDE has no exclusive timer. The updated trace also recorded 132 MiB of device copies in 21.7 ms and 456.3 ms inside host stream synchronization calls. Synchronization overlaps GPU work. Gaps measure the union of idle intervals between the first and last captured operations.

The intermediate DAG build used 6,602 ms of GPU kernels. After tiling bit reversal and combining NTT stages, kernels took 4,592 ms. Auxiliary LDE and tree residency then cut H2D/D2H to 1,007/1,028 MiB. Keeping auxiliary coefficients through OOD removed another 132 MiB in each direction. These separate traces show where the savings occurred. Small timing differences also include run variance.

Use `--sample` separately to record CPU time per thread, Linux process I/O and device counters every 100 ms. In a six-theorem CUDA sample the device averaged 69.5% GPU activity and reached 1,065 MiB total memory use. The two busiest prover threads used about 50% and 35% of a core over the sampled window. CPU mode had twelve workers at 52–54% each. Sampling can miss short-lived threads and final writes.

Nsight Systems 2025.1 failed at timestamp conversion and 2025.6 returned no CUDA events. Nsight Compute could not initialize the counter library. Hardware counters were unavailable in nvprof. The host lacked perf. SM occupancy and achieved DRAM bandwidth remain unknown. Device utilization cannot establish either metric. The next target measurements should focus on Poseidon2 row hashes, NTT memory traffic and AIR register pressure.

The release prover SHA-256 was `97742142dd4ce4b608f081a853460872e309c7bd9b2b434867f52901a6ccab57`. Both backends produced the same 4,260,850-byte six-theorem proof and 4,806,584-byte prefix proof at 100,000 steps. Compute Sanitizer memcheck passed all 13 backend tests. Racecheck reported zero hazards for the resident auxiliary test.

CUDA 12.9 compiled the kernels for sm_61, sm_89 and sm_120 with `-O3 -Xptxas=-v`. All 309 compiler reports had zero spill loads and stores. One generated AIR kernel used 231 registers per thread on sm_61 and 210 on sm_89 and sm_120. The paired NTT kernel used 28, 26 and 24 respectively. Only sm_61 ran on hardware.

## Limits and next validation

Both modes rejected the million-step prefix at the workspace check. The smallest planned SubstTable workspace was 14,162,886,656 bytes against 8,589,934,592 available. The CUDA run had 2,359,346 terms, 208,026 maps and 514,193 hypothesis operations. It reached about 3.18 GiB RSS before stopping. A separate export of this input also failed the JSON nesting check. Compact JSON would fit in 16 MiB, but deep definitions exceed the reader's depth budget. Neither run produced a certificate.

The v5 limits remain below 2²⁶ proof steps, at most 2²⁵ rows per table, 256 MiB per file and 16 MiB per statement. Only ProofRuleTable can appear outside segment zero. A smaller proof segment cannot split the global substitution table. The runtime still constructs the full DAG and witness. Its one-chip lookahead overlaps preparation of digest columns with proving. It has no cross-file checkpoint protocol.

A future composition verifier must bind each imported judgement to a previously verified export, including its types, hypothesis set and theory. It must check ordered dependencies and reject missing segments, cycles and conflicting declarations. For FLT, pin the full FERMAT_LAST_THEOREM proposition with empty hypotheses and restrict axiom dependencies to ETA_AX, SELECT_AX and INFINITY_AX. An end-to-end result requires every segment and independent verification of the entire derivation.
