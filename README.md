# zkHOL

**zkHOL** is a lookup-centric, small-field, recursively aggregated **Zero-Knowledge Virtual Machine (zkVM)** for **Zero-Knowledge Formal Verification** of Higher-Order Logic proofs.

Instead of mimicking a von Neumann stack or register CPU, zkHOL compiles **HOL+** proofs directly into a **Typed Relational SSA Proof IR**—a content-addressed, DAG-structured, embarrassingly parallel multi-table relational machine verified via **BabyBear STARKs + Haböck LogUp + FRI + recursive binary-tree aggregation**.

## Core Pillars

1. **HOL+ Logical Core (`crates/zkhol-hol`)**
   - Unifies the core logic of **HOL4**, **HOL Light**, and **Isabelle/HOL**.
   - Full primitive rule set: `REFL`, `TRANS`, `MK_COMB`, `ABS`, `BETA`, `ASSUME`, `EQ_MP`, `DEDUCT_ANTISYM`, `INST_TYPE`, `INST`, `DefineConst`, `DefineType`, `Axiom`, and `ComputeEval`.
   - **Isabelle/HOL Typeclasses & Ad-hoc Overloading** following Kunčar & Popescu (*arXiv:2002.10212*):
     - Minimized canonical sorts, class hierarchy DAG, type-constructor arities, and explicit `SortWitness` recording on every `INST_TYPE`.
     - **Orthogonality** check (Robinson unification across definitions of the same overloaded constant) + **Substitutive Dependency Acyclicity** check (rejecting direct, mutual, and cross-type Kunčar–Popescu paradoxes while allowing structurally descending type recursion).
   - **Locally-Nameless Hash-Consing**: bound variables use de Bruijn indices so $\alpha$-equivalence reduces to $O(1)$ `TermId` integer equality in ZK.
   - Frontends: native `.holp` S-expression proof scripts and **HOLTrace / HOL Light** SSA trace importer.

2. **Verified Computation Coprocessor (`crates/zkhol-compute`)**
   - Inspired by *"Fast, Verified Computation for HOL ITPs"* (`cv_compute`).
   - Universal binary-tree / natural-number value domain `CvVal` (`Num` / hash-consed `Pair`), deterministic call-by-value evaluator (`Add`, HOL monus `Sub`, `Mul`, `Div`, `Mod`, `Lt`, `Eq`, `Pair`/`Fst`/`Snd`/`IsPair`, `If`, `Let`, recursive `Call`), and HOL+ bridge (`COMPUTE_EVAL`).
   - Emits low-degree ($\le 3$) arithmetic witness rows directly to `ComputeTable` in the zkVM.

3. **Typed Relational SSA Proof IR (`crates/zkhol-ir`)**
   - Lowers verified HOL+ proof DAGs and coprocessor traces into 9 relational SSA tables (`TypeTable`, `TermTable`, `EqTable`, `HypSetTable`, `SortClassTable`, `SubstTable`, `ProofRuleTable`, `ComputeTable`, `ByteTable`).
   - Uses [16 typed lookup buses](docs/ARCHITECTURE.md) for cross-table references, including recursive hypothesis operations, structural substitutions, byte ranges, and call/return matching.
   - Topological **DAG Segment Partitioner** slices large proofs into memory-bounded segments with conserved boundary buses.

4. **Lookup-Centric Multi-Table Small-Field zkVM (`crates/zkhol-field`, `crates/zkhol-zk`)**
   - **BabyBear** prime field ($p = 2^{31} - 2^{27} + 1$) + quartic extension $\mathbb{F}_{p^4} = \mathbb{F}_p[X]/(X^4 - 11)$ (~124-bit soundness).
   - **Poseidon2** width-16 ($d=7$) sponge & 2-to-1 Merkle compression.
   - **DEEP-ALI STARK + Haböck LogUp + FRI** prover & verifier across all 9 chips, with exact out-of-domain polynomial openings, Merkle authentication paths, and global LogUp conservation $\sum_{\text{segments, chips}} S + S_{\text{public}} = 0$.
   - **Binary-Tree Recursive Aggregation** folds segment proofs and cross-segment LogUp accumulators into a single root commitment.

5. **Hash-Consed DAG + Hybrid AoS/SoA + 3-Tier Heterogeneous Compute (`crates/zkhol-store`, `crates/zkhol-backend`, `crates/zkhol-cuda`)**
   - **Core Storage**: Content-addressed `HashConsDag` (AoS construction) transposed into 64-byte cache-line aligned `SoaTable` columnar matrices.
   - **Adaptive `MemoryBudget` & 3-Tier Hierarchy**:
     - **Tier 0 (GPU + VRAM)**: CUDA C++ kernels in `crates/zkhol-cuda` (`babybear.cuh`, NTT butterfly, Poseidon2 Merkle layer), strictly gated by `GpuEligibilityPolicy` ($\text{cc} \ge 7.5$ & $\text{VRAM} \ge 6\text{ GiB}$; entry-level GPUs like **GT 1030** are automatically skipped).
     - **Tier 1 (CPU + RAM + SIMD)**: Runtime dispatch to AVX-512F (16 lanes), AVX2 (8 lanes), or portable scalar kernels. Rayon distributes independent NTT/LDE, Poseidon2/Merkle, AIR, and DEEP batches.
     - **Tier 2 (SSD Streaming, Non-Compute)**: CRC32-verified disk-backed `SsdStreamStore` that transparently spills cold `SoaTable` columns & segments under RAM pressure and streams them back in bounded tiles.

## Quick Start

The nine-table AIR uses v3 Fiat–Shamir domains. Regenerate `.zkhol` proofs produced with v2 before verifying them with this version.

```bash
# Run full workspace test suite (field, store, HOL+, overloading paradoxes, compute, IR, STARK + tamper tests)
cargo test --workspace

# Inspect detected 3-tier hardware profile & GPU eligibility policy
cargo run --release -p zkhol-cli -- hardware-info

# Run end-to-end showcase (Isabelle/HOL typeclasses + overloading + fib(20) coprocessor + recursive STARK)
cargo run --release -p zkhol-cli -- demo

# Prove and verify an example HOL+ or HOLTrace file
cargo run --release -p zkhol-cli -- prove examples/typeclass_monoid.holp -o monoid.zkhol --compute fib:15
cargo run --release -p zkhol-cli -- verify monoid.zkhol

cargo run --release -p zkhol-cli -- prove examples/holtrace_sample.trace -o trace.zkhol
cargo run --release -p zkhol-cli -- verify trace.zkhol

# Compare scalar and dispatched Poseidon2 leaves and Merkle parent pairs
RAYON_NUM_THREADS=1 cargo run -p zkhol-field --release --example bench_packed

# Run the end-to-end throughput and memory benchmark
cargo run --release -p zkhol-cli -- bench --steps 128 --fib-n 25 --ram-budget-mb 64 --segment-rows 32
```

## Workspace Structure

| Crate | Role |
|---|---|
| `crates/zkhol-field` | BabyBear $\mathbb{F}_p$, $\mathbb{F}_{p^4}$, x86_64 AVX2/AVX-512F Montgomery kernels, Radix-2 NTT/LDE, Poseidon2 |
| `crates/zkhol-store` | `HashConsDag`, 64-byte aligned `SoaTable`, adaptive `MemoryBudget`, `SsdStreamStore` |
| `crates/zkhol-hol` | HOL+ kernel, Isabelle/HOL sorts/typeclasses/arities, arXiv:2002.10212 overloading checker, `.holp` & HOLTrace importers |
| `crates/zkhol-compute` | Verified `cv_compute` coprocessor (`CvVal`, CBV evaluator, arithmetic witnesses, HOL+ bridge) |
| `crates/zkhol-ir` | Typed Relational SSA Proof IR lowering, Lookup Bus planner, topological DAG segmenter |
| `crates/zkhol-backend` | 3-tier hardware prober, GT1030 rejection policy, `CpuSimdBackend`, `HeterogeneousRuntime` |
| `crates/zkhol-cuda` | Optional CUDA C++ BabyBear / NTT / Poseidon2 Merkle kernels + C ABI header |
| `crates/zkhol-zk` | Multi-chip AIR, LogUp auxiliary traces, FRI PCS, DEEP-ALI STARK prover/verifier, binary aggregation tree |
| `crates/zkhol-cli` | `zkhol` CLI (`hardware-info`, `prove`, `verify`, `demo`, `bench`) |
