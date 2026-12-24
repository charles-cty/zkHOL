# zkHOL

The zkHOL prover checks formal proofs in higher-order logic (HOL) and produces transparent STARK proofs that a separate, small verifier can easily check. It accepts native HOL+ scripts (`.holp`) and HOL Light proofs in HOLTrace format (`.50`). We plan to support more HOL family theorem provers in the future, including HOL4 and Isabelle/HOL. The prover runs on the CPU and supports GPU acceleration through CUDA. The standalone verifier runs on a CPU.

zkHOL compiles derivations into typed relational tables. Its native STARK uses BabyBear arithmetic, LogUp and FRI. Use [recursive proving](docs/design/aggregation.md) to prove rule segments independently under the [memory budget](docs/guides/cpu.md#plan-segments-and-storage). The verifier checks three STARKs at the root. Direct proving uses up to 18 program table proofs.

Use `--require-zk` for both proving and verification to select the [zero-knowledge profile](docs/design/zero-knowledge.md). The default public profile can reveal witness data. The ZK profile keeps the statement, step counts, table bounds and CV paths public. The protocol needs independent security review.

Read the [trust model](docs/design/trust-model.md) before you accept a proof.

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
target/release/zkhol prove examples/typeclass_monoid.holp --compute fib:15 --require-zk -o monoid.zkhol
target/release/zkhol-verify monoid.zkhol --statement expected.json --require-zk --deny-axioms
```

The verifier checks the proof against the entire approved statement. With `--deny-axioms`, the verifier rejects any proof that uses axioms.

### Independent rule segments

Add `--recursive` to the proof command and `--require-recursive` to the verification command. Keep `--require-zk` on both commands for private proofs. The [recursive proof guide](docs/design/aggregation.md#commands) explains how to set the segment cap and reuse a verification key. Key generation and parent proofs can require substantial memory even for small inputs.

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
| Check the hiding protocol and proof size bounds | [Zero knowledge and proof size](docs/design/zero-knowledge.md) |
| Prove independent segments and verify a recursive root | [Segment aggregation](docs/design/aggregation.md) |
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
