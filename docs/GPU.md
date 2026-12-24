# CUDA proving

Enable the `cuda` feature on `zkhol-cli` or `zkhol-zk` to run the main STARK computations on one NVIDIA GPU. The default build uses the CPU. Both builds write the same transparent v5 proof format. The standalone verifier uses only the CPU.

## Build and select a device

Install the NVIDIA driver, a CUDA toolkit with `nvcc` and a compatible C++ compiler. Put `nvcc` on PATH or set `NVCC` to its path. The build uses the static CUDA runtime. The default target includes sm_75 and PTX for newer cards. The driver can compile PTX when it first loads the program.

```sh
cargo build --locked --release -p zkhol-cli --features cuda
target/release/zkhol hardware-info
target/release/zkhol bench --steps 4095 --fib-n 20
ZKHOL_CPU_ONLY=1 target/release/zkhol bench --steps 4095 --fib-n 20
```

Set `ZKHOL_CUDA_ARCH` at build time to a single compute capability or a comma-separated list. The following build includes native code for sm_75, sm_89 (including the RTX 4090) and sm_120 (including the RTX 5090). It also includes PTX for the lowest target. Other compatible GPUs can use that PTX. Use CUDA 12.8 or later for sm_120. Check the targets that your toolkit supports with `nvcc --list-gpu-code`.

```sh
ZKHOL_CUDA_ARCH=75,89,120 cargo build --locked --release -p zkhol-cli --features cuda
cuobjdump -lelf target/release/zkhol
cuobjdump -all -lptx target/release/zkhol
```

The runtime uses `nvidia-smi` for the hardware report when available. It checks CUDA-visible devices in CUDA order. Set `CUDA_VISIBLE_DEVICES` to restrict or reorder them. Automatic selection requires compute capability 7.5 or later, at least 6 GiB of reported VRAM, and a device outside the denylist. The runtime selects the first eligible device that loads the kernels.

Set `ZKHOL_CUDA_DEVICE` to a CUDA-visible ordinal to select a specific device. This overrides the automatic performance thresholds and denylist. The device must support the compiled kernels. A missing or incompatible selection gives a diagnostic and CPU fallback. The CPU takes precedence when `ZKHOL_CPU_ONLY` is set or when the effective RAM target is below 128 MiB.

For example, use CUDA 12.9 to test a GT 1030 on device 0. The default target cannot run on this card.

```sh
ZKHOL_CUDA_ARCH=61 cargo build --locked --release -p zkhol-cli --features cuda
ZKHOL_CUDA_DEVICE=0 target/release/zkhol hardware-info
ZKHOL_CUDA_DEVICE=0 target/release/zkhol bench --steps 4095 --fib-n 20
```

Check `active_cuda_device` in the hardware report. The `eligible` flag describes automatic selection. The final proving report lists successful CUDA batches, fused commitments, errors, allocated VRAM and successful jobs for each arithmetic stage. A zero count can occur for a small proof or when a different task is using the stream. `Resident folds` counts FRI rounds that kept their trees in VRAM. `Reused trace bytes` counts the bytes that DEEP did not need to upload again. Set `ZKHOL_PROFILE=1` for host elapsed time per job, including transfers, synchronization and the CPU tail of resident FRI jobs.

## Work distribution

| Stage | Device work | Host work |
| --- | --- | --- |
| Commitments | Inverse NTT, coset scaling, padding, forward NTT, Poseidon2 row hashes and Merkle layers | Absorb one root per commitment. Main, auxiliary and quotient matrices can stay in VRAM until query extraction. |
| LogUp | Evaluate slots, invert denominators, sum rows and compute the exclusive prefix with a hierarchical scan | Gather AST digests from the DAG. Read the total. The fused path also returns the auxiliary root. |
| AIR and quotient | Evaluate constraints, interpolate, check the degree and split the coefficients when the quotient fits. | Reject any degree violation before absorbing the root. Check downloaded coefficients on the fallback path. |
| OOD and DEEP | Evaluate both points in one pass over the coefficients. Reuse resident main, auxiliary and quotient coefficients. Evaluate both DEEP fractions per row. | Derive challenges and compute the common weights and weighted opening sums. |
| FRI | Commit and fold large layers. Gather values and authentication paths in query order. | Absorb roots, sample challenges, finish small layers and assemble openings. |

Cargo generates kernels for all 17 chip types from the Rust `AirField` formulas in `zkhol-ir`. It also generates Poseidon2 constants from the Rust parameters. The two backends share NTT plans and use canonical BabyBear and Ext4 coordinates.

## Arithmetic kernels

The GPU keeps the Poseidon2 sponge in Montgomery form. Each S-box centers the sum of a state word and its round constant in the signed interval from `-P` to `P-2`. For a signed Montgomery product, the absolute value of the result is at most `P² / 2³² + P/2 < P`. This lets the four products in the seventh power use signed intermediates. The kernel restores the canonical range before the linear layer. The build checks the internal diagonal against the Rust constants. The kernel uses addition for the small factors and Shoup multiplication for the other powers of two.

The extension field uses the relation `X⁴ = 11`. The GPU scales the wrapped coefficients first. Each output coordinate then uses a dot product of four canonical word pairs. The sum fits in 64 bits because `4(P-1)² < 2⁶⁴`. A single reciprocal reduction gives the canonical result. The tests include the maximum sum.

The AIR generator collects terms with the common factor `1/(x^n-1)` and applies it once after the weighted sum. Each numerator retains its own challenge power. The generated code evaluates these terms before the boundary terms to shorten the lifetime of LogUp columns in registers. A single inversion gives all three inverse denominators at each coset point. The standalone kernel keeps its original zero handling for points outside the prover coset.

For an NTT of at least 256 elements, the first pass uses a shared memory tile of 256, 512, 1,024 or 2,048 elements. The tile covers eight to eleven stages. The scheduler selects its size so the remaining stages form groups of five with an optional final group of four. Each thread processes 32 or 16 elements per group. Consecutive threads read consecutive words in each leg. The second grid dimension partitions the twiddles into bands of at least 256 values. Blocks can reuse each band across columns and butterfly groups. Smaller transforms use individual radix-2 stages.

For a 4× LDE with at least 1,024 coefficients per column and available scratch space, the GPU applies the coset shift during bit reversal. It reverses only the input coefficients. The first two stages of the padded transform map each group of four values `[x, 0, 0, 0]` to `[x, x, x, x]`. The tile starts at the third stage. Other sizes and tight workspaces use explicit padding.

## Scheduling and memory

A single block builds the last Merkle levels once the parent count reaches 128. For independent AIR, LogUp, DEEP and hash rows, the backend chooses blocks of 32, 64 or 128 threads according to the number of rows per streaming multiprocessor (SM).

The scheduler tries LogUp and OOD jobs from 256 rows, transforms and coset jobs from 1024 extended rows, and FRI folds from 1024 input values. Standalone vector operations start at 262144 elements. Each runtime owns one nonblocking stream and one reusable allocation. The pool grows up to 75% of free VRAM at initialization. The counter excludes driver memory. The backend can reserve up to 1/128 of the host RAM target, capped at 4 MiB, for pinned transfers. It packs short columns into batches. If the reservation or allocation fails, it copies columns separately. All jobs drain pending transfers before returning.

The CLI reserves RAM for the input before it reads the file. When the host has at least 256 MiB of additional headroom and GPU selection is enabled, a scoped thread initializes the device during import. The input and pinned buffers share the same RAM budget. CPU mode and tight budgets use serial initialization.

The prover validates the statement before committing tables. With an active GPU, multiple workers and normal memory pressure, it can absorb the statement while it computes main roots. The planner reserves 64 MiB for serialization and field elements if the plans, host retry workspace, reloads, digests and proof outputs still fit. The prover waits for both tasks. It then absorbs active roots in segment and table order before it samples the global challenges.

Before the first commitment, the scheduler plans storage for large main tables in canonical order. Each selected table has at least 8,192 extended rows and a 4× extension. The plan leaves room for the initial transforms, the active chip and its query buffers. It also reserves space for all later cached main tables. After query extraction, a later chip can overwrite earlier slots with scratch data. The first upload allocates the planned region in the existing pool. The runtime tracks up to 64 main slots. Remaining tables use the host cache or streaming path.

Each selected main table needs `(width + 16) × extended_rows + 2 × width × input_rows` field elements. A single upload supplies the original evaluations. The inverse NTT runs on a device copy. Only the root returns to the host before global challenge sampling. LogUp reads the original evaluations. AIR and DEEP read the extended columns at their original address. OOD reads the coefficients. The GPU gathers the requested rows and sibling paths in query order.

Each cached region has a generation ID. Writes invalidate overlapping generations. A pool replacement invalidates all of them. Host inputs and the RAM allowance for a full retry remain available. If a chip needs an SSD mode, it uses that mode's normal memory limit and rebuilds the main commitment. The prover checks the main root against the root used in the global transcript.

At 8192 or more input values, FRI tries to keep its large layers and trees in VRAM. The pool must fit 160 bytes per input value plus the query indices and packed openings. The GPU sends one root per round, then a small layer to the CPU. Its length is 128 values on devices with at least 32 SMs and 512 values on smaller devices. The CPU finishes the remaining folds and samples indices over the original domain. The GPU sends only the requested pairs and paths. The prover commits the trial transcript after a successful transfer. If the pool is too small, the prover can still use individual GPU commitments and folds.

In SSD mode the host writes bounded batches of extended columns and updates the incremental row hashes. The GPU can transform each batch, build the tree and process AIR and DEEP windows. AIR windows include the next transition rows. The final window wraps to the first rows.

For at least 8,192 extended rows, an in-memory chip can fuse LogUp with the auxiliary commitment. The scan writes slots and prefix columns directly into the buffer for the inverse NTT. This avoids downloading them and uploading the same data again. The `logup_commit` interval includes both stages. On the separate path, add the `logup` and `aux_commit` intervals for comparison.

For a resident auxiliary commitment, AIR writes four packed coordinates per row into the upper half of an eight-column buffer. Interpolation unpacks into the lower half, then uses the upper half for scratch.

When a 4× extension and its quotient fit, a CUDA kernel scales all four coordinates and checks every coefficient in the range `[3N, 4N)`. It uses an unsigned atomic minimum to report the first nonzero coefficient in coordinate-major order. The host accepts only the all-ones success value after stream synchronization. Any violation aborts the proof before the transcript absorbs the quotient root.

The same kernel writes the first three chunks as 12 columns of length `N` at the high end of the future FRI scratch area. The GPU uses them for the forward transform, commitment and evaluation at `z`. Only the degree check result and root return before sampling `z`. The columns expire when FRI reuses their storage. The quotient LDE and tree remain available for DEEP and openings. This saves a download of `16N` words and two uploads of `12N` words. It requires no larger allocation.

The `air_interpolate_commit` interval covers AIR through commitment. The `Resident quotients` counter records the number of such jobs. For comparison, add `air_interpolate` and `quotient` on the path with a host degree check. On the separate path, add `air` and `quotient`.

When the auxiliary and quotient commitments are resident, the prover can keep DEEP and FRI under one device lock. DEEP writes its output to the first four words per row in shared scratch. The point and weight buffers follow that output. The first FRI tree reuses these buffers on the same stream. This saves one download and one upload of 16 bytes per extended row. The GPU checks the generations and the space below the quotient before writing. A failed trial leaves the transcript unchanged.

The CLI counts these jobs as `Resident DEEP`. The `deep_fri` interval covers both stages. Compare it with the sum of `deep` and `fri` on the separate path.

For OOD evaluation, each warp reads 128 coefficients in four contiguous groups of 32. Each lane combines four values with powers of the evaluation point. Five shuffle steps combine the partial sums. The reduction repeats on the group outputs until one value remains per column and point.

The following regions share the device pool. Offsets count field elements.

| Region in address order | Lifetime |
| --- | --- |
| Shared scratch | Interpolation, OOD reductions, DEEP output and FRI use it in sequence. |
| Quotient LDE and Merkle tree | The GPU commits the 12 chunk columns. DEEP reads the LDE. Query extraction reads the rows and paths. |
| Optional main LDE | For a host commitment, AIR uploads the columns and DEEP reuses them. |
| Auxiliary LDE and Merkle tree | AIR, DEEP and query extraction share this commitment. |
| Auxiliary coefficients | LogUp writes the evaluations. The inverse NTT overwrites them. OOD reads the coefficients. |
| Current and later main slots | Each slot contains the LDE, tree, coefficients and original trace. |

If the quotient region does not fit, the scheduler can still retain the auxiliary commitment and use host storage for the quotient. Separate generation IDs protect both regions. An overlapping write invalidates the affected generation. Replacement of an auxiliary commitment also invalidates its quotient. If a required generation is lost, the prover retries that chip on the CPU from the immutable source columns. With host storage, Rust checks the full high-degree range before encoding the chunks.

Under normal memory pressure, one Rayon task can prepare the next resident chip's AST digest columns with a separate RAM reservation.

Jobs with at least 16,384 rows wait for a busy stream. Smaller jobs can select the CPU. Jobs above the pool limit use the host path. On device failure the prover discards partial output, recomputes from the original inputs and disables further submissions for this runtime.

## Validation

Run these checks with a compatible device. For a manual selection, export the same `ZKHOL_CUDA_ARCH` and `ZKHOL_CUDA_DEVICE` values before running Cargo and the benchmark.

```sh
cargo test --locked --release -p zkhol-backend --features cuda -- --include-ignored
cargo test --locked --release -p zkhol-zk --features cuda --lib cuda_ -- --ignored
cargo test --locked --release -p zkhol-cli --features cuda --test cuda -- --ignored --nocapture
python3 scripts/compare_cuda.py target/release/zkhol --steps 4096 --runs 5
```

The backend diagnostics open CUDA device 0 directly. They check all chip types against scalar formulas, including transition windows, inactive slots and partial scan blocks. They also check field boundary values, two-point evaluation, transforms, commitments, trace invalidation, duplicate queries, CPU retry and pool accounting. The FRI test compares all rounds and the final transcript with the CPU for 1, 24 and 256 queries. The main cache tests cover slot replacement, pool pressure, duplicate queries, CPU retry and rejection of invalid AIR input on the fused path. The quotient tests compare the device result with host splitting, check the first invalid coefficient, fill the coefficient area while the tree stays live and test a pool that fits only the auxiliary commitment and FRI. The SSD test compares both streaming modes with a resident CPU proof and checks rejection of an invalid trace. The CLI test uses one Rayon worker to exercise each CUDA stage, compares complete proof files byte for byte and verifies both against a separately exported statement.

The benchmark alternates CPU and CUDA runs of the same binary. To compare two CUDA builds on one device, add `--baseline /path/to/previous/zkhol`. Use the same environment for both binaries. The script discards one warm-up per mode and reports the median proving time and the ratio of the reference time to the new CUDA time. It rejects missing commitments, CUDA errors and changes to the segment count. Proving time excludes initialization and verification.

## Local results

See the [RTX PRO 4000 Blackwell report](BLACKWELL.md) and the [GT 1030 report](HOLTRACE_PERFORMANCE.md) for real proofs, paired timings and device profiles. The results below use the separate Fibonacci benchmark.

The test system used WSL, CUDA 12.9, a GT 1030 (sm_61, 4 GiB) and a Ryzen 5 5600 with 12 CPU threads. Automatic selection skips this GPU. The tests used `ZKHOL_CUDA_ARCH=61` and `ZKHOL_CUDA_DEVICE=0`.

Each row shows median proving times over five measured runs after warm-up. Each proof used one segment and the Fibonacci workload with `--fib-n 20`. The reference was the CUDA prover with all arithmetic stages enabled before the kernel, transfer and residency changes.

| HOL+ steps | Previous CUDA | Updated CUDA | Speedup over previous CUDA |
| ---: | ---: | ---: | ---: |
| 4096 | 348.12 ms | 141.80 ms | 2.46× |
| 16384 | 1126.68 ms | 480.79 ms | 2.34× |

In a separate CPU comparison, the CPU was faster on this system. At 4096 steps the median was 58.20 ms on the CPU and 132.71 ms on the GPU. At 16384 steps it was 189.81 ms on the CPU and 485.49 ms on the GPU.

The multi-architecture build contained native sm_75, sm_89 and sm_120 images and compute_75 PTX. The sm_61 build also passed a forced PTX JIT run. Performance on the RTX 4090 and RTX 5090 remains unmeasured.

The 512-step two-segment proof, the 4096-step single-segment proof and a 4097-step proof with a Fibonacci computation produced identical bytes on CPU and CUDA. The standalone CPU verifier accepted the largest proof against a separately exported statement. Compute Sanitizer reported no memory errors or shared-memory hazards in the backend, resident FRI and SSD tests.
