# CUDA proving

Enable the `cuda` feature to run the main STARK computations on one NVIDIA GPU. Check `active_cuda_device` before you measure performance. The CPU manages the transcript and runs the standalone verifier.

## Build the prover

Install the [CLI prerequisites](../../README.md#quick-start), an NVIDIA driver, the CUDA toolkit and a C++ compiler that the toolkit supports. Put `nvcc` on `PATH` or set `NVCC` to its path. The build links the static CUDA runtime.

```sh
cargo build --locked --release -p zkhol-cli --features cuda
target/release/zkhol hardware-info
target/release/zkhol bench --steps 4095 --fib-n 20
```

The default target is `sm_75`. Set `ZKHOL_CUDA_ARCH` at build time to one compute capability or a comma-separated list. The build includes native code for each target and PTX for the lowest target. Use CUDA 12.8 or later for `sm_120`.

```sh
nvcc --list-gpu-code
ZKHOL_CUDA_ARCH=75,89,120 cargo build --locked --release -p zkhol-cli --features cuda
cuobjdump -lelf target/release/zkhol
cuobjdump -all -lptx target/release/zkhol
```

## Select a device

The runtime selects the first eligible device in CUDA order that can load the kernels. Automatic selection requires compute capability 7.5 or later, at least 6 GiB of reported VRAM and a device outside the denylist. CUDA also requires an effective host RAM target of at least 128 MiB.

| Variable | Effect |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Restricts or reorders the devices that CUDA can see. |
| `ZKHOL_CUDA_DEVICE` | Selects a visible device by its zero-based CUDA ordinal. This overrides the automatic device thresholds and denylist. The device must support the compiled kernels. |
| `ZKHOL_CPU_ONLY` | Selects CPU execution when set. Unset it to enable device selection. |

The `eligible` field in `hardware-info` reports the automatic selection policy. The `active_cuda_device` field identifies the initialized device. Use the same environment for inspection and proving.

```sh
ZKHOL_CUDA_DEVICE=0 target/release/zkhol hardware-info
ZKHOL_CUDA_DEVICE=0 ZKHOL_PROFILE=1 target/release/zkhol bench --steps 4095 --fib-n 20
```

## Work distribution

The [build script](../../crates/zkhol-backend/build.rs) generates AIR and LogUp kernels from the shared Rust formulas. It also generates the Poseidon2 constants. The CPU and GPU share transform plans and field coordinates.

| Stage | GPU | CPU |
| --- | --- | --- |
| Commitments | Interpolate columns, extend the domain, hash rows and build Merkle trees. | Add each root to the transcript in canonical order. |
| LogUp | Evaluate lookup slots, invert denominators and compute prefix sums. | Gather syntax tree digests and read the total. |
| AIR and quotient | Evaluate constraints, interpolate, check the degree and split coefficients into chunks. | Reject degree violations before accepting the root. |
| Out-of-domain openings and DEEP | Evaluate both points and combine the opening claims. | Derive challenges, weights and weighted opening sums. |
| FRI | Commit and fold large layers, then gather requested values and paths. | Absorb roots, finish small layers, sample queries and assemble openings. |

## Arithmetic kernels

The [CUDA kernels](../../crates/zkhol-cuda/src/zkhol_cuda.cu) keep the Poseidon2 state in Montgomery form. Each S-box uses signed intermediates for the seventh power and restores the canonical range before the linear layer. Extension field multiplication uses $X^4 = 11$. Each output coordinate sums four products before reduction. The sum fits in 64 bits because $4(p-1)^2 < 2^{64}$ for the [BabyBear prime](../design/architecture.md#proving-and-verification).

For transforms with at least 256 elements, the GPU uses a shared memory tile for the first eight to eleven stages. It groups the remaining stages so adjacent threads can read consecutive words. For commitments with at least 1,024 input rows, the GPU normalizes the inverse transform during bit reversal. It reads resident main tables directly from the original trace.

For a fourfold extension with at least 1,024 coefficients per column and enough scratch space, the GPU applies the coset shift during bit reversal. The first two padded stages map `[x, 0, 0, 0]` to `[x, x, x, x]`. The kernel starts the tile at the third stage.

For out-of-domain evaluation, a warp processes 128 coefficients at a time. When a batch has at least 128 such groups, the GPU computes the first 128 powers of each evaluation point once. Each lane uses four coefficients and the corresponding powers to compute a partial sum. The warp adds these sums before the next reduction.

The [AIR generator](../../crates/zkhol-backend/generate_air.rs) groups constraint terms that share the factor $1/(x^n-1)$. It applies this factor once to the weighted sum. The kernel adds each LogUp slot to the row sum when it loads the slot. This lets the compiler release the slot registers after it checks the two constraints.

For a slot $q$ with denominator $d$, multiplicity $m$ and gate $g$, the generator combines the two terms only when their challenge powers are consecutive. This saves one extension field multiplication per pair.

$$
\lambda^k(qd-m) + \lambda^{k+1}(1-g)q
= \lambda^k\big(q(d+\lambda(1-g))-m\big).
$$

## Memory and scheduling

Each runtime owns one nonblocking stream and a reusable pool. The pool can grow to 75% of the free VRAM measured at initialization. The pool counter excludes driver memory. Pinned transfers can use up to 1/128 of the [host RAM target](cpu.md#set-resource-limits), with a maximum of 4 MiB.

The scheduler considers LogUp and out-of-domain evaluation from 256 rows, transforms from 1,024 extended rows and FRI folds from 1,024 input values. Small proofs can have zero jobs for some stages. Device initialization can overlap source import when the host has at least 256 MiB of additional headroom.

### Main tables

The scheduler plans space for up to 64 main tables in commitment order. Each selected table has at least 8,192 extended rows and a fourfold domain extension. It needs `(width + 16) × extended_rows + width × (input_rows + coefficient_count)` field elements. Each column has `input_rows` coefficients by default and `5 × input_rows / 4` with the [ZK profile](../design/zero-knowledge.md).

For masked resident commitments, the host generates the random coefficients. The GPU applies the mask after the inverse transform and retains the masked coefficients for both openings. The original rows remain available for LogUp.

For a table with `n` input rows, the GPU can apply bit reversal separately to the first `n` coefficients and the `n/4` mask coefficients. This requires at least 4,096 input rows and enough temporary space in the tree buffer. The first two stages map `[a, 0, b, 0]` to `[a+b, a+wb, a-b, a-wb]`, where `w` is the fourth root of unity from the transform plan. Other masked batches use the full padded array.

The GPU retains the trace for LogUp, extended columns for AIR and DEEP, coefficients for openings and the Merkle tree for query extraction. A generation ID identifies each cached region. An overlapping write invalidates that generation. A new pool invalidates all generations.

The fused main and auxiliary path requires a contiguous input table of the domain height. For a rule domain that spans multiple input segments, the host reads columns into transform buffers and schedules separate LogUp tiles. CUDA can process eligible tiles and column batches. The host combines tile totals in step order. The AIR, DEEP and FRI stages use the same logical domain for both layouts.

With [recursive proving](../design/aggregation.md), each rule leaf has a contiguous table. Its boundary quotients require the main coefficients on the host. CUDA can still process the transforms, LogUp, AIR, DEEP and FRI. The scheduler uses the same generated kernels for the three parent tables. The public instruction columns have no trace masks. The private columns use the selected profile.

For tables stored on disk, the host supplies batches of columns and windows of rows. The GPU can transform the batches and evaluate AIR and DEEP on each window. The last AIR window includes the first transition rows.

### Quotient and FRI

For the public profile with a fourfold extension of a table with `N` rows, the fused GPU kernel checks every quotient coefficient in `[3N, 4N)`. Any nonzero coefficient stops proving before the quotient root enters the transcript. The GPU stores the three lower chunks as 12 base-field columns. It can reuse their storage for FRI after evaluation.

For the ZK profile, the GPU can evaluate AIR and interpolate the quotient. The host checks the high coefficients, applies the lookup correction and randomizes the three chunks. The GPU can commit to these longer chunks and keep the extended columns in VRAM. The host supplies the additive hiding polynomial values. The DEEP kernel adds them before it commits the first FRI layer.

For at least 8,192 input values, the GPU can retain large FRI layers and their trees. This needs 160 bytes per input value plus query indices and packed openings. The CPU finishes the folds at 128 values on devices with at least 32 streaming multiprocessors and 512 values on smaller devices.

## Read the profile

Set `ZKHOL_PROFILE=1` for elapsed job times, including transfers and synchronization. The proving report gives successful batches, CUDA errors, pool allocation and stage counts.

| Report field | Meaning |
| --- | --- |
| `logup_commit` | Combined time for LogUp and the auxiliary commitment |
| `air_interpolate_commit` | Time from AIR evaluation through quotient commitment |
| `deep_fri` | Combined time for DEEP and FRI |
| `Resident folds` | FRI rounds that retained their trees in VRAM |
| `Resident quotients` | Jobs that retained the quotient on the GPU |
| `Resident DEEP` | Jobs that passed DEEP output directly to FRI in GPU memory |
| `Reused trace bytes` | Trace data that DEEP reused without another upload |

## Compare CPU and CUDA

The [comparison script](../../scripts/compare_cuda.py) alternates CPU and CUDA runs of the same executable. It discards one warm-up per mode and reports median proving time. This excludes initialization and verification.

```sh
python3 scripts/compare_cuda.py target/release/zkhol --steps 4096 --runs 5
```

For HOL Light workloads with independent verification, see the [HOLTrace benchmarks](../performance/benchmarks.md#holtrace-workloads).
