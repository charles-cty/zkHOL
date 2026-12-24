# zkHOL

**zkHOL** is an experimental transparent STARK prover and verifier for Higher-Order Logic proofs. **The current protocol is not zero-knowledge.** Do not supply secrets. See the [trust model](docs/TRUST_MODEL.md), [HOL profile](docs/HOL_SEMANTICS.md) and [AIR contracts](docs/AIR_SPECIFICATION.md). For CPU performance, see the [tuning guide](docs/CPU.md) and [measurements](docs/BASELINE.md). See the [CUDA guide](docs/GPU.md) for GPU setup and validation. See the [Blackwell](docs/BLACKWELL.md) and [GT 1030](docs/HOLTRACE_PERFORMANCE.md) reports for paired CPU and CUDA measurements on HOLTrace.

Instead of mimicking a von Neumann stack or register CPU, zkHOL compiles **HOL+** proofs directly into a **Typed Relational SSA Proof IR**—a content-addressed, DAG-structured, embarrassingly parallel multi-table relational machine verified via **BabyBear STARKs + Haböck LogUp + FRI + binary-tree commitments**.

## Core Pillars

1. **HOL+ Logical Core (`crates/zkhol-hol`)**
   - Shares one logical kernel across the supported HOL rules. See the [ITP compatibility review](docs/ITP_COMPATIBILITY.md) for HOL Light, HOL4 and Isabelle/HOL coverage.
   - Implemented rules include `REFL`, `TRANS`, `MK_COMB`, `ABS`, `BETA`, `ASSUME`, `EQ_MP`, `DEDUCT_ANTISYM`, `INST_TYPE`, `INST`, `DefineConst`, `DefineType`, `Axiom`, and `ComputeEval`.
   - **Isabelle/HOL Typeclasses & Ad-hoc Overloading** following Kunčar & Popescu (*arXiv:2002.10212*):
     - Minimized canonical sorts, class hierarchy DAG, type-constructor arities, and explicit `SortWitness` recording on every `INST_TYPE`.
     - **Orthogonality** check (Robinson unification across definitions of the same overloaded constant) + **Substitutive Dependency Acyclicity** check (rejecting direct, mutual, and cross-type Kunčar–Popescu paradoxes while allowing structurally descending type recursion).
   - **Locally-Nameless Hash-Consing**: bound variables use de Bruijn indices so $\alpha$-equivalence reduces to $O(1)$ `TermId` integer equality in the IR.
   - Reads native `.holp` scripts and [HOL Light proofs in HOLTrace 1 format](docs/HOL_LIGHT.md). Both CPU and CUDA builds include the HOLTrace C checker and pruner.

2. **Verified Computation Coprocessor (`crates/zkhol-compute`)**
   - Inspired by *"Fast, Verified Computation for HOL ITPs"* (`cv_compute`).
   - Universal binary-tree / natural-number value domain `CvVal` (`Num` / hash-consed `Pair`), deterministic call-by-value evaluator (`Add`, HOL monus `Sub`, `Mul`, `Div`, `Mod`, `Lt`, `Eq`, `Pair`/`Fst`/`Snd`/`IsPair`, `If`, `Let`, recursive `Call`), and HOL+ bridge (`COMPUTE_EVAL`).
   - Emits low-degree ($\le 3$) arithmetic witness rows directly to `ComputeTable` in the zkVM.

3. **Typed Relational SSA Proof IR (`crates/zkhol-ir`)**
   - Lowers proof DAGs and coprocessor traces into 17 relational SSA chips. The semantic chips check shared instantiation maps, typeclass derivations, CV dataflow and bounded natural arithmetic.
   - Uses [35 typed lookup buses](docs/ARCHITECTURE.md) for cross-table references and public boundaries.
   - Topological **DAG Segment Partitioner** uses the memory budget to select proof-step segments with conserved boundary buses.

4. **Lookup-Centric Multi-Table Small-Field zkVM (`crates/zkhol-field`, `crates/zkhol-zk`)**
   - **BabyBear** prime field ($p = 2^{31} - 2^{27} + 1$) + quartic extension $\mathbb{F}_{p^4} = \mathbb{F}_p[X]/(X^4 - 11)$.
   - **Poseidon2** width-16 ($d=7$) sponge & 2-to-1 Merkle compression.
   - **DEEP-ALI STARK + Haböck LogUp + FRI** prover & verifier across all 17 chips, with exact out-of-domain polynomial openings, Merkle authentication paths, and global LogUp conservation $\sum_{\text{segments, chips}} S + S_{\text{public}} = 0$.
   - **Binary-tree aggregation** commits segment proofs and cross-segment LogUp accumulators to one root. Verification still visits all leaves.

5. **Hash-Consed DAG + Hybrid AoS/SoA + 3-Tier Heterogeneous Compute (`crates/zkhol-store`, `crates/zkhol-backend`, `crates/zkhol-cuda`)**
   - **Core Storage**: Content-addressed `HashConsDag` (AoS construction) transposed into 64-byte cache-line aligned `SoaTable` columnar matrices.
   - **Adaptive `MemoryBudget` & 3-Tier Hierarchy**:
     - **Tier 0 (GPU + VRAM)** runs NTT, coset LDE, Poseidon2 commitments, LogUp, AIR, quotient interpolation, OOD, DEEP, FRI folding and query extraction on NVIDIA GPUs with the optional `cuda` feature. Automatic selection requires compute capability 7.5 or later and at least 6 GiB of VRAM. It skips low-end devices such as the GT 1030. See the [CUDA guide](docs/GPU.md) for device selection and multi-architecture builds.
     - **Tier 1 (CPU + RAM + SIMD)**: Runtime dispatch to AVX-512F (16 lanes), AVX2 (8 lanes), or portable scalar kernels. Rayon distributes chips, NTT/LDE columns, LogUp blocks, Poseidon2/Merkle hashes, AIR, OOD and DEEP batches.
     - **Tier 2 (SSD Streaming, Non-Compute)**: CRC32-verified disk-backed `SsdStreamStore` that spills cold tables and streams oversized LDE matrices in checked tiles.

## Quick Start

The **transparent v5** statement publishes the theory, definition equations, constant specializations and CV programs, inputs, outputs and branch decisions. Regenerate earlier artifacts. `--require-zk` refuses transparent proving and verification. Use an independently reviewed statement, not one shipped by an untrusted prover. `--embedded` checks internal consistency only. The CLI lists the axioms for each proof. Verification uses the exact list in the approved statement and requires at least 24 FRI queries by default. Use `--deny-axioms` to require an empty list.

```bash
# Run full workspace test suite (field, store, HOL+, overloading paradoxes, compute, IR, STARK + tamper tests)
cargo test --workspace

# Inspect detected 3-tier hardware profile & GPU eligibility policy
cargo run --release -p zkhol-cli -- hardware-info

# Optional NVIDIA build with the CUDA toolkit
cargo run --release -p zkhol-cli --features cuda -- hardware-info
cargo run --release -p zkhol-cli --features cuda -- bench --steps 4095 --fib-n 20

# Optional native targets for Turing, Ada and Blackwell, plus PTX (CUDA 12.8+)
ZKHOL_CUDA_ARCH=75,89,120 cargo build --locked --release -p zkhol-cli --features cuda

# Run end-to-end showcase (Isabelle/HOL typeclasses + overloading + fib(20) coprocessor + segmented STARK)
cargo run --release -p zkhol-cli -- demo

# From trusted local source, derive and review the exact statement first.
cargo run --release -p zkhol-cli -- prove examples/typeclass_monoid.holp --statement-only -o expected.json --compute fib:15
cargo run --release -p zkhol-cli -- prove examples/typeclass_monoid.holp -o monoid.zkhol --compute fib:15
cargo run --release -p zkhol-verifier -- monoid.zkhol --statement expected.json

# Explicitly check consistency only (does not approve the theory)
cargo run --release -p zkhol-cli -- prove examples/hol_light_abs_simp.50 --theorem TRUTH -o trace.zkhol
cargo run --release -p zkhol-cli -- verify trace.zkhol --embedded

# Compare scalar and dispatched Poseidon2 leaves and Merkle parent pairs
RAYON_NUM_THREADS=1 cargo run -p zkhol-field --release --example bench_packed

# Run the end-to-end throughput and memory benchmark
cargo run --release -p zkhol-cli -- bench --steps 128 --fib-n 25 --ram-budget-mb 64 --segment-rows 32
```

### HOL Light

Import an existing [HOLTrace 1 file](docs/HOL_LIGHT.md) directly. The build needs a C17 compiler. The prover checks the trace with `holtrace-verify` without starting HOL Light or OCaml. Repeat `--theorem` to select several results from a library.

```bash
cargo run --locked --release -p zkhol-cli -- prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP --statement-only -o expected.json
# Review the statement before you approve it.
cargo run --locked --release -p zkhol-cli -- prove examples/hol_light_abs_simp.50 --theorem ABS_SIMP -o abs.zkhol
cargo run --locked --release -p zkhol-verifier -- abs.zkhol --statement expected.json --deny-axioms
```

For an optional restriction to HOL Light's standard axioms of extensionality, choice and infinity, add `--hol-light-axioms` to verification with `--statement`.

## Workspace Structure

| Crate | Role |
|---|---|
| `crates/zkhol-field` | BabyBear $\mathbb{F}_p$, $\mathbb{F}_{p^4}$, x86_64 AVX2/AVX-512F Montgomery kernels, Radix-2 NTT/LDE, Poseidon2 |
| `crates/zkhol-store` | `HashConsDag`, 64-byte aligned `SoaTable`, adaptive `MemoryBudget`, `SsdStreamStore` |
| `crates/zkhol-hol` | HOL+ kernel, Isabelle/HOL sorts/typeclasses/arities, arXiv:2002.10212 overloading checker, `.holp` & HOLTrace importers |
| `crates/zkhol-compute` | Verified `cv_compute` coprocessor (`CvVal`, CBV evaluator, arithmetic witnesses, HOL+ bridge) |
| `crates/zkhol-ir` | Typed relational SSA proof IR, shared AIR constraints, lookup buses and DAG segmentation |
| `crates/zkhol-backend` | 3-tier hardware prober, GT1030 rejection policy, `CpuSimdBackend`, `CudaBackend`, `HeterogeneousRuntime` |
| `crates/zkhol-cuda` | CUDA C++ BabyBear, Ext4, transform, commitment and prover kernels with a C ABI |
| `crates/zkhol-zk` | Multi-chip AIR, LogUp auxiliary traces, FRI PCS, DEEP-ALI STARK prover/verifier, binary aggregation tree |
| `crates/zkhol-verifier` | Standalone v5 wire codec and policy verifier (`zkhol-verify`) |
| `crates/zkhol-cli` | `zkhol` CLI (`hardware-info`, `prove`, `verify`, `demo`, `bench`) |
