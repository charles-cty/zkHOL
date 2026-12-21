# CUDA proving

The optional CUDA backend runs batched BabyBear transforms and Poseidon2 commitments. The default build uses the CPU. Both builds produce the same transparent v5 format. The standalone verifier has no CUDA dependency.

## Build and select a device

Install an NVIDIA driver, the CUDA toolkit with `nvcc`, and a compatible C++ compiler. Put `nvcc` and `nvidia-smi` on PATH. The build uses the static CUDA runtime. Set `NVCC` to select a specific toolkit. The default target includes sm_75 and PTX for newer cards. For a local build, set `ZKHOL_CUDA_ARCH` to the numeric target, for example `89` for sm_89.

```sh
cargo build --locked --release -p zkhol-cli --features cuda
target/release/zkhol hardware-info
target/release/zkhol bench --steps 4095 --fib-n 20
ZKHOL_CPU_ONLY=1 target/release/zkhol bench --steps 4095 --fib-n 20
```

The runtime first checks the devices reported by `nvidia-smi`. It then checks the CUDA-visible devices in CUDA order. Set `CUDA_VISIBLE_DEVICES` to restrict or reorder them. The first device that passes policy and loads the kernels gets the work. It must have compute capability 7.5 or later and at least 6 GiB of reported VRAM. The denylist excludes the GT 1030. The runtime stays on the CPU when the effective RAM target is below 128 MiB to leave room for driver allocations. Set `ZKHOL_CPU_ONLY` to any value to skip CUDA initialization.

`hardware-info` reports the initialized tier. Check the final `CUDA batches`, `Fused commitments` and `CUDA errors` counters to see how much work reached the device. Small proofs can use only the CPU even when CUDA initialization succeeds.

## Work distribution

- For a resident matrix with at least 1024 extended rows, the backend tries to run inverse NTT, coset scaling, zero padding, forward NTT, row hashing and all Merkle layers on the device. Quotient chunks already contain coefficients and skip the inverse transform. The host retains the coefficients, extended columns and tree for openings.
- Cargo generates the CUDA constants from the Rust Poseidon2 parameters. Both paths use the same NTT plans, row length encoding, digest order and tree indices. FRI uses the same device code for extension-field commitments.
- A runtime owns one nonblocking stream and one reusable allocation. The allocation grows on demand up to 75% of free VRAM at device initialization. The pool counter excludes driver memory. Transfers use `cudaMemcpyAsync`. The host waits for the stream before it reuses buffers. Pageable host memory can limit overlap.
- Other Rayon tasks use the CPU when the stream is busy. Small matrices, vectors below 262144 elements and jobs that exceed the pool limit also use the CPU. The CPU handles AIR evaluation, LogUp, quotient interpolation, OOD evaluation, DEEP and FRI folding. In SSD mode the CPU transforms one column at a time. CUDA can still hash row tiles and build the tree.
- The runtime reserves additional RAM for interpolation output. It keeps the original input until a complete batch succeeds. A CUDA error triggers CPU recomputation and disables further device submissions for that runtime.

These thresholds are initial scheduling choices. Measure them on the target system.

## Validation

Run these checks on a machine with an eligible device.

```sh
cargo test --locked --release -p zkhol-backend --features cuda -- --include-ignored
cargo test --locked --release -p zkhol-cli --features cuda --test cuda -- --ignored --nocapture
python3 scripts/compare_cuda.py target/release/zkhol --steps 4096 --runs 5
```

The backend diagnostics explicitly open CUDA device 0 and require a compatible compilation target. They check vector operations, transforms, partial hash blocks, complete trees, CPU fallback and pool accounting. The CLI test uses normal selection. It requires successful fused commitments, compares the complete proof files byte for byte and verifies both against a separately exported statement.

The benchmark alternates CPU and CUDA runs of the same binary. It discards one warm-up per mode and reports the median proving time and CPU time divided by CUDA time. It rejects missing GPU work, CUDA errors and changes to the segment count. Proving time excludes initialization and verification.

## Local diagnostic result

A separate test build selected a GT 1030 (sm_61, 4096 MiB) with CUDA 12.9 on WSL. It used a temporary device selection override. The normal build rejected that card. The test compared CPU and GPU proof files for a 512-step chain with two segments and a 4096-step chain with one segment. Both pairs were identical. The standalone verifier accepted the 4096-step GPU proof against its pinned statement.

With the 4096-step benchmark, a Ryzen 5 5600 and 12 CPU threads, the median of five proving times was 63.37 ms on the CPU and 241.86 ms with the GT 1030. This result supports the exclusion of that card. Performance on eligible hardware remains unmeasured.
