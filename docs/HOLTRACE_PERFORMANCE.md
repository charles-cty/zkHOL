# HOLTrace performance on the GT 1030

The GT 1030 proved the 100,000-step prefix in 7.239 s. It reached 13,814 proving steps/s and 12,012 steps/s through independent verification. These rates exceeded the Ryzen 5 5600 by 23.4% and 18.6%. The six-theorem proof took 3.037 s. Both workloads remain below the targets of 50,000 proving and 30,000 verified steps/s.

These measurements cover HOL Light library proofs. There is no FLT certificate, Blackwell measurement or sustained throughput result for a 24 GiB system in this report.

## Reproduce the comparison

Use the [pinned HOL Light library](HOL_LIGHT.md#library-regression). The SHA-256 of the uncompressed file was `96c2a80e050b34d34357cb69d5010d521e0c1f8f58067c73ea46082cd733e93e`. The test host ran Ubuntu 24.04 in WSL2 with 12 logical CPUs, 15,938 MiB RAM, a 4 GiB GT 1030, NVIDIA driver 581.57 and CUDA 12.9.

```sh
export ZKHOL_CUDA_ARCH=61 ZKHOL_CUDA_DEVICE=0
cargo build --locked --release -p zkhol-cli --features cuda
cargo build --locked --release -p zkhol-verifier
python3 scripts/profile_holtrace.py hol_lib.50 --six --runs 3 --ram-budget-mb 8192 --out six
python3 scripts/profile_holtrace.py hol_lib.50 --prefix 100000 --runs 3 --ram-budget-mb 8192 --out prefix100
```

Use a new output directory per measurement. For a comparison across revisions, pass the same reference with `--statement FILE` and select each release binary with `--binary FILE`. For other GPUs, set the architecture and device as described in the [CUDA guide](GPU.md). For a recorded trace use `--theorem NAME` and an independently reviewed statement. A reference generated from the input only tests regression and interoperability.

Each pair uses one executable, one input and the same 8,192 MiB effective prover RAM target. The script sets `ZKHOL_CPU_ONLY=1` for CPU runs and removes it for CUDA runs. It checks the selected tier, CUDA activity, errors, step count for fixed workloads, proof bytes and independent verification with `--hol-light-axioms`. It alternates the order of the two modes. All completed pairs passed. The first pass changed the witness layout. The CUDA follow-up kept it unchanged.

The six-theorem case includes full C verification, selection and a second C check. The prefixes retain all derivations through the requested number of source judgements. They retain the three standard axiom labels and export the final judgement. Each prefix is a separate input file. No pruning runs on it. The prefixes do not establish a chain of verified dependencies between files.

## NTT, Poseidon2 and AIR kernels

Revision `129f288` reduced median CUDA proving time by 19.5% for the six theorems and 21.4% for the 100,000-step prefix relative to `ec22f8d`. Verified throughput rose by 15.9% and 24.2%. The [arithmetic kernels](GPU.md#arithmetic-kernels) combine more NTT stages, reduce the number of field reductions in Poseidon2 and Ext4, and share inversions across AIR denominators.

The two larger inputs had three runs per mode. The 16,384-step input had one pair. Each metric has its own median. Verified throughput divides steps by the sum of process and independent verification times in each run. The process time includes input checks, proof generation and file output. Sampling and profiling ran separately.

| Steps | CPU prove s | CUDA prove s at `ec22f8d` | New CUDA prove s | CUDA prove steps/s | CUDA process s | Verify s | CPU verified steps/s | CUDA verified steps/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 1.234 | 1.294 | 1.063 | 15,411 | 1.332 | 0.133 | 11,140 | 11,182 |
| 29,932 | 3.480 | 3.774 | 3.037 | 9,857 | 4.570 | 0.236 | 5,996 | 6,228 |
| 100,000 | 8.933 | 9.209 | 7.239 | 13,814 | 8.062 | 0.263 | 10,130 | 12,012 |

The six-theorem advantage over CPU fell from 14.6% for proving to 3.9% through verification. The C checks and selection alone took about 1.1 s. The 100,000-step prefix needed a single C check and no selection.

| Host interval in ms | Six at `ec22f8d` | New six | 100k at `ec22f8d` | New 100k |
| --- | ---: | ---: | ---: | ---: |
| Main commitments | 830.0 | 656.8 | 1,957.5 | 1,546.2 |
| SubstTable LogUp and auxiliary commitment | 679.5 | 522.3 | 1,472.7 | 1,052.0 |
| SubstTable AIR through quotient commitment | 486.1 | 381.6 | 1,014.8 | 773.8 |
| SubstTable OOD | 86.1 | 70.2 | 166.3 | 138.5 |
| SubstTable FRI | 157.7 | 138.1 | 314.4 | 271.4 |

The six-theorem and 100,000-step process RSS peaks had medians of 230 and 412 MiB. The device pools held 1,062 and 2,267 MiB. Both kept nine main tables on the device and five on the host. Neither used the SSD spill store. A separate six-theorem run sampled the whole GPU every 100 ms. GPU activity averaged 60.9% and total GPU memory use peaked at 1,461 MiB. The two busiest prover threads averaged 47% and 29% of one CPU core. In CPU mode the twelve busiest threads used 53–55% each.

### Device profile

Each column comes from one nvprof trace. Run `python3 scripts/summarize_nvprof.py --kernels before.csv after.csv` to include launch counts, total time and peak registers per thread for each kernel variant. The default report groups variants by operation.

| Device metric | Six at `ec22f8d` | New six | 100k at `ec22f8d` | New 100k |
| --- | ---: | ---: | ---: | ---: |
| Launches | 1,582 | 1,520 | 1,906 | 1,832 |
| Total kernel time ms | 3,346.9 | 2,628.0 | 8,363.3 | 6,405.7 |
| NTT butterflies ms | 805.6 | 507.9 | 2,266.0 | 1,303.2 |
| Poseidon2 row hashes ms | 1,205.1 | 1,012.3 | 2,848.1 | 2,411.2 |
| Merkle layers ms | 424.4 | 363.8 | 939.1 | 807.0 |
| LogUp slots and scan ms | 44.1 | 40.6 | 116.3 | 107.0 |
| AIR ms | 506.8 | 372.5 | 1,300.0 | 953.3 |
| OOD evaluation ms | 140.0 | 113.0 | 342.2 | 278.5 |
| DEEP ms | 76.4 | 74.0 | 187.6 | 181.8 |
| FRI fold and gather ms | 8.6 | 8.6 | 20.3 | 20.2 |
| H2D MiB / ms | 235.7 / 77.8 | 235.7 / 78.0 | 564.8 / 186.2 | 564.8 / 185.4 |
| D2H MiB / ms | 74.0 / 24.7 | 74.0 / 23.9 | 172.2 / 55.4 | 172.2 / 55.6 |
| Gaps between GPU operations ms | 248.4 | 268.9 | 483.9 | 488.1 |
| Host stream synchronization ms | 270.5 | 236.3 | 261.5 | 259.8 |

NTT accounted for 963 ms of the 1,958 ms reduction in kernel time at 100,000 steps. Row hashing and Merkle layers still used 50.2% of kernel time. Transfer volumes stayed constant. GPU gaps grew slightly. SM occupancy and achieved DRAM bandwidth remain unavailable on this host.

The GT 1030 trace recorded 40 registers per thread for row hashes, down from 48. Radix 32 used 125 registers against 64 for radix 16. The release binary used 238 registers for `air_6`. Its stack and local memory sizes were zero in `cuobjdump --dump-resource-usage`. In separate CUDA 12.9 builds with `-O3 -Xptxas=-v`, all 387 reports across sm_61, sm_89 and sm_120 showed zero spill loads and stores. Only sm_61 ran on hardware.

### Correctness and scale

The release prover SHA-256 was `a914a5ee7ef0a22799a229c8b5e1bd713a15da56ede570b721ba7215dd6b3f66`. All completed CPU and CUDA proofs matched the previous revision byte for byte. The standalone verifier accepted them with the same pinned statements and HOL Light axiom policy. Witness counts and every table shape matched. The FRI settings, proof format and verifier checks stayed unchanged.

The workspace passed 65 tests. CUDA release tests passed for the backend (18), STARK prover (3) and CLI (1). They cover extreme field values, zero denominators, and 4× LDEs of up to 524,288 coefficients per column. Compute Sanitizer reported zero memcheck errors across all 18 backend tests and zero racecheck hazards on five selected tests.

Both modes stopped at the million-step SubstTable workspace check. Its 4,780,176 active rows rounded up to 8,388,608 rows. The minimum workspace was 13.19 GiB against an 8 GiB budget. This input produced no certificate. The [scale limits](#limits-and-next-validation) still apply.

## Main commitments in VRAM

Revision `ec22f8d` keeps the original main columns, LDE, coefficients and Merkle tree on the GPU when they fit. The device also passes AIR output directly into interpolation. Warp shuffles replace block barriers in OOD evaluation. The release prover SHA-256 was `d5c50a5e45c1636c2af78161e2e90bae3e139ca993bcf01be08958d05d272ff3`.

The table shows three-run medians per mode for the two larger inputs and one pair for 16,384 steps. All new CPU and CUDA runs used the same binary and RAM budget. Verified throughput includes process startup, input checks, proof generation, file output and the standalone verifier. Each metric has its own median. A separate sampled run is excluded from the timings.

| Steps | CPU prove s | CUDA prove s at `affe8dc` | CUDA prove s at `ec22f8d` | CUDA prove steps/s | Process s | Verify s | Verified steps/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 1.158 | 1.528 | 1.294 | 12,661 | 1.579 | 0.134 | 9,562 |
| 29,932 | 3.700 | 4.514 | 3.774 | 7,932 | 5.326 | 0.244 | 5,374 |
| 100,000 | 9.158 | 11.003 | 9.209 | 10,859 | 10.073 | 0.265 | 9,673 |

The six-theorem and 100,000-step verified throughputs rose by 11.5% and 17.4%. CPU verified throughput was 5,708 and 9,902 steps/s. The CUDA proofs matched the CPU and previous revision byte for byte. All passed independent verification against the same pinned statements with the HOL Light axiom policy. Three runs give limited evidence about the small gap between CPU and CUDA.

| Median or pool size | Six before | Six after | 100k before | 100k after |
| --- | ---: | ---: | ---: | ---: |
| Main commitments ms | 1,157.6 | 830.0 | 2,789.0 | 1,957.5 |
| SubstTable AIR through quotient commitment ms | 560.3 | 486.1 | 1,150.0 | 1,014.8 |
| Peak process RSS MiB | 654 | 230 | 1,432 | 416 |
| Device pool MiB | 831 | 1,062 | 1,660 | 2,267 |

The pool limit was 2,529 MiB for the new paired runs. No run needed SSD spill storage. Peak process RSS excludes device allocations.

The following measurements come from separate nvprof runs with the same inputs. Each column covers one full proof. The two revisions used the same query count, witness layout and table sizes.

| Device metric | Six at `affe8dc` | Six at `ec22f8d` | 100k at `affe8dc` | 100k at `ec22f8d` |
| --- | ---: | ---: | ---: | ---: |
| H2D MiB / ms | 644.1 / 212.1 | 235.7 / 77.8 | 1,550.8 / 510.2 | 564.8 / 186.2 |
| D2H MiB / ms | 551.7 / 177.1 | 74.0 / 24.7 | 1,327.1 / 425.8 | 172.2 / 55.4 |
| Device copies MiB / ms | 0 / 0 | 62.6 / 9.9 | 0 / 0 | 151.0 / 24.4 |
| GPU gaps ms | 707.4 | 248.4 | 1,620.2 | 483.9 |
| Host stream synchronization ms | 311.8 | 270.5 | 405.0 | 261.5 |
| Kernel launches | 1,573 | 1,582 | 1,897 | 1,906 |
| Total kernel time ms | 3,468.9 | 3,346.9 | 8,641.8 | 8,363.3 |
| OOD evaluation kernels ms | 268.8 | 140.0 | 650.3 | 342.2 |
| Poseidon2 row hashes ms | 1,201.7 | 1,205.1 | 2,834.4 | 2,848.1 |
| Merkle layers ms | 419.7 | 424.4 | 929.8 | 939.1 |
| NTT butterflies ms | 803.2 | 805.6 | 2,269.8 | 2,266.0 |
| AIR kernels ms | 512.8 | 506.8 | 1,291.0 | 1,300.0 |

Each large workload kept nine main tables in VRAM and five on the host. A device copy preserves the original trace for LogUp. Each cached main table adds one query gathering launch. The GPU transfers only the root and selected rows and paths for these commitments. The host still checks every high quotient coefficient. The remaining transfers include transform plans, coset powers, AST digests, quotient coefficients and DEEP evaluations.

At 100,000 steps, row hashing, Merkle layers, NTT butterflies and AIR accounted for 88% of device kernel time. The profile gives no SM occupancy or memory bandwidth counters on this system. The [pool layout](GPU.md#scheduling-and-memory) describes slot reuse. Counting the full `air_interpolate` and `quotient` intervals together allows comparison with the previous `air` and `quotient` intervals.

The workspace passed 65 tests. The release CUDA runs passed 16 backend tests, three STARK tests and one CLI test. The new tests cover replacement of one slot while another stays live, a one-word capacity shortfall, duplicate queries, CPU retry on generation loss and rejection of a non-Boolean active flag. Compute Sanitizer reported zero errors for the backend test suite and zero hazards on the three selected backend tests. The STARK retry and invalid trace test also passed memcheck and racecheck. All 321 ptxas reports for sm_61, sm_89 and sm_120 showed zero spills. The OOD kernels used 31 to 46 registers per thread and zero block barriers.

The million-step prefix still stopped at the SubstTable workspace check in both modes. The runs recorded 4,780,176 substitutions and 8,388,608 padded rows. The minimum workspace was 14,162,886,656 bytes. The host must have room to retry a failed device job. See the size limits below.

## CUDA follow-up through revision `affe8dc`

Revision `affe8dc` reduced the six-theorem proving median from 6.056 s to 4.514 s. The 100,000-step proof took 11.003 s. The CPU remains faster on this test host. The new release prover SHA-256 is `7b3851b080f2212d4f188f8b93199e95d1a7781e99cca06548fe944a0743235a`.

Both revisions used the same inputs, pinned statements, standalone verifier and 8,192 MiB RAM target. The script alternated CPU and CUDA runs within each revision. For the six theorems and the 100,000-step prefix, the table shows three-run medians per mode. The 16,384-step prefix has one pair per revision. The 100,000-step reference was rerun three times for this comparison. The original single run appears in the first-pass results below.

| Steps | CPU prove s | CUDA prove s at `67603c6` | New CUDA prove s | New CUDA steps/s | Process s | Verify s | Verified steps/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 1.202 | 2.034 | 1.528 | 10,723 | 1.813 | 0.132 | 8,422 |
| 29,932 | 3.499 | 6.056 | 4.514 | 6,631 | 5.953 | 0.233 | 4,820 |
| 100,000 | 9.034 | 14.883 | 11.003 | 9,089 | 11.873 | 0.265 | 8,239 |

The previous 100,000-step CPU median was 9.221 s. The CPU column uses the new executable with `ZKHOL_CPU_ONLY=1`. The final three columns cover the CUDA process and independent CPU verification. All pairs matched byte for byte, including across revisions. Table sizes and witness counts were unchanged. The six-theorem CUDA process used 654 MiB peak RSS, down from 743 MiB. The device pool grew from 668 to 831 MiB. At 100,000 steps peak RSS fell from 1,589 to 1,432 MiB and the pool grew from 1,336 to 1,660 MiB. Neither workload spilled data to the SSD.

### Where time changed

| Host interval in ms | Six at `67603c6` | New six | New prefix 100,000 |
| --- | ---: | ---: | ---: |
| All main commitments | 1,418.5 | 1,157.6 | 2,789.0 |
| SubstTable LogUp plus auxiliary commitment | 1,205.9 | 774.5 | 1,657.1 |
| SubstTable AIR | 358.8 | 360.6 | 720.3 |
| SubstTable quotient | 372.2 | 197.8 | 429.6 |
| SubstTable DEEP | 76.2 | 50.6 | 120.9 |
| SubstTable FRI | 204.7 | 154.7 | 313.1 |

A separate nvprof run measured the following six-theorem device activity. Use `python3 scripts/summarize_nvprof.py before.csv after.csv` on single-device CSV traces collected with both `--print-api-trace` and `--print-gpu-trace`. The script groups templated kernel names and merges overlapping GPU intervals to measure gaps. Host synchronization can overlap the device intervals.

| Metric | `67603c6` | New CUDA |
| --- | ---: | ---: |
| Kernel launches | 1,711 | 1,573 |
| Total kernel time ms | 4,652.6 | 3,468.9 |
| Poseidon2 row hashing ms | 1,588.0 | 1,201.7 |
| Merkle layers ms | 563.0 | 419.7 |
| NTT butterflies ms | 1,319.2 | 803.2 |
| Bit reversal including fused coset scaling ms | 176.7 | 83.3 |
| Separate scaling ms | 92.7 | 45.1 |
| H2D MiB / ms | 875.1 / 289.3 | 644.1 / 212.1 |
| D2H MiB / ms | 896.3 / 289.6 | 551.7 / 177.1 |
| Device copies MiB | 132.0 | 0 |
| Device memset MiB | 879.4 | 0.1 |
| Gaps between GPU operations ms | 735.0 | 707.4 |
| Stream synchronization on host ms | 456.3 | 311.8 |

The 100,000-step device trace showed the same pattern. Total kernel time fell from 11.559 to 8.642 s. Uploads fell from 2,119 to 1,551 MiB and downloads fell from 2,174 to 1,327 MiB. Stream synchronization took 405 ms, down from 661 ms. The largest remaining device costs were row hashing (2.834 s), NTT butterflies (2.270 s) and AIR (1.291 s). The AIR time was unchanged. The gaps between captured operations still totaled 1.620 s. Both profiled proofs matched the CPU file and passed standalone verification.

Montgomery reduction uses the high words of two products whose low words match. This reduced the cost of Poseidon2. The 4× extension now reverses only the coefficients, and the late NTT stages process up to four stages per launch. A fused LogUp and auxiliary commitment cut transfers to 743.1 MiB up and 782.6 MiB down in an intermediate trace. Keeping the quotient LDE and Merkle tree through query extraction removed another 99 MiB up and 231 MiB down. The host still checks the degree bound. See the [pool layout](GPU.md#scheduling-and-memory).

Compute Sanitizer memcheck passed 15 backend tests. Racecheck reported zero hazards for the two new tests. The tests cover compact LDEs from 1,024 through 65,536 input coefficients, LogUp totals, roots, duplicate openings, generation replacement and DEEP equivalence. All 321 ptxas reports for sm_61, sm_89 and sm_120 showed zero spills. The 16-element NTT kernel used 64 registers per thread on each target. One AIR kernel used 235, 216 and 211 respectively. These compiler results give no measurement of occupancy. Only the GT 1030 ran these proofs.

## First pass through revision `67603c6`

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

### Witness and memory

The reference already indexed substitution and hypothesis scans. The new importer shares full typed maps across judgements and evaluates each distinct substitution node once per operation and relevant binder depth. Source lambdas create terms without ABS inference rows. Lowering counts all root consumers and each edge from each live provider once. Two equal children still require two lookups. The proof rules, AIR, FRI configuration and verifier checks stay in force.

| Steps | Old active SubstTable | New active | Old padded | New padded | Old → new main table MiB | Old → new CUDA peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 145,834 | 56,343 | 262,144 | 65,536 | 38 → 9.5 | 995 → 306 |
| 29,932 | 407,139 | 131,523 | 524,288 | 262,144 | 76 → 38 | 1,893 → 743 |
| 100,000 | 1,471,241 | 427,217 | 2,097,152 | 524,288 | 304 → 76 | 4,627 → 1,588 |
| 1,000,000 | 24,683,088 | 4,780,176 | 33,554,432 | 8,388,608 | 4,864 → 1,216 | Incomplete |

[All table counts](holtrace_tables.csv) include the 38 main SubstTable columns. The sizes use padded rows × columns × 4 bytes. They exclude LDE, auxiliary data, trees and scratch. The old active counts came from a separate build with a counter before padding. Each table rounds up to a power of two with a minimum of eight rows. The six-theorem substitution table still exceeds 131,072 rows by 451.

At 100,000 steps, both old backends wrote 2,521 MiB and read 6,899 MiB through the prover's SSD store. Both new runs recorded zero spill I/O. The large speedup includes the change in memory mode. The six-theorem and 100,000-step CUDA pools used 668 and 1,336 MiB respectively. The process RSS excludes the C tools. The prover budget does not bound the complete process tree.

### Time by stage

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
