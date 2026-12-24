# zkHOL

The zkHOL prover checks formal proofs in higher-order logic (HOL) and produces transparent STARK proofs that a separate, small verifier can easily check. It accepts native HOL+ scripts (`.holp`) and HOL Light proofs in HOLTrace format (`.50`). We plan to support more HOL family theorem provers in the future, including HOL4 and Isabelle/HOL. The prover runs on the CPU and supports GPU acceleration through CUDA. The standalone verifier runs on a CPU.

Instead of mimicking a von Neumann stack or register CPU, zkHOL compiles HOL+ proofs directly into a Typed Relational SSA Proof IR—a content-addressed, DAG-structured, embarrassingly parallel multi-table relational machine verified via BabyBear STARKs + Haböck LogUp + FRI + binary-tree commitments.

**zkHOL is still work-in-progress and does not guarantee zero-knowledge or succinctness currently.** Before you accept a proof, review the [trust model](docs/design/trust-model.md).

## Quick start

Run these commands from the repository root. Use a Rust toolchain that supports the 2024 edition and a C17 compiler for the bundled HOLTrace tools. Build the verifier separately to keep its dependencies independent of the prover.

```sh
cargo build --locked --release -p zkhol-cli
cargo build --locked --release -p zkhol-verifier
```

Generate a statement from the [typeclass example](examples/typeclass_monoid.holp). The example defines an overloaded constant and instantiates a type variable with a list type. The command also attaches a Fibonacci computation.

```sh
target/release/zkhol prove examples/typeclass_monoid.holp --compute fib:15 --statement-only -o expected.json
```

Review the theory, exported theorems, axioms and computation in `expected.json`. Keep the approved file separate from the proof. Use the same input and computation to produce the proof.

```sh
target/release/zkhol prove examples/typeclass_monoid.holp --compute fib:15 -o monoid.zkhol
target/release/zkhol-verify monoid.zkhol --statement expected.json --deny-axioms
```

The verifier checks the proof against the entire approved statement. With `--deny-axioms`, the verifier rejects any proof that uses axioms.

## Documentation

| Task | Read |
| --- | --- |
| Import a HOL Light library and select theorems | [HOL Light](docs/guides/hol-light.md) |
| Set the thread count, memory target and segment size | [CPU and memory](docs/guides/cpu.md) |
| Build with CUDA and select a device | [CUDA](docs/guides/cuda.md) |
| Compare CPU and CUDA measurements | [Benchmarks](docs/performance/benchmarks.md) |
| Trace a proof from the kernel to verification | [Architecture](docs/design/architecture.md) |
| Check inference rules, sorts and definitions | [HOL+ semantics](docs/design/hol-semantics.md) |
| Inspect table constraints and public inputs | [Algebraic intermediate representation](docs/design/air.md) |
| Review assumptions, disclosures and verifier options | [Trust model](docs/design/trust-model.md) |

## Workspace

| Component | Responsibility |
| --- | --- |
| [zkhol-cli](crates/zkhol-cli/) | Commands for proving, verification, hardware inspection, demos and benchmarks |
| [zkhol-hol](crates/zkhol-hol/) | HOL+ kernel, types, terms, definitions and proof import |
| [zkhol-compute](crates/zkhol-compute/) | Computation evaluator, arithmetic witnesses and HOL+ equations |
| [zkhol-ir](crates/zkhol-ir/) | Proof tables, lookup relations, constraints and segmentation |
| [zkhol-zk](crates/zkhol-zk/) | STARK prover, verifier and segment commitments |
| [zkhol-verifier](crates/zkhol-verifier/) | Proof file format, verification policy and standalone executable |
| [zkhol-field](crates/zkhol-field/) | Field arithmetic, transforms and Poseidon2 hashing |
| [zkhol-store](crates/zkhol-store/) | Shared nodes, column storage, memory accounting and disk access |
| [zkhol-backend](crates/zkhol-backend/) | Hardware detection and job scheduling for CPUs and GPUs |
| [zkhol-cuda](crates/zkhol-cuda/) | CUDA C++ kernels and C interface |
