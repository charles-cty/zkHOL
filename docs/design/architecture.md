# Architecture

zkHOL converts a proof into a set of related tables. Each table describes one part of the proof, such as term structure or rule applications. The prover commits to the tables, and the verifier checks their relations against an [approved public statement](trust-model.md).

## Proof construction

1. **Read the source.** The frontend executes a HOL+ script or imports a checked [HOLTrace file](../guides/hol-light.md). The kernel applies the [HOL+ rules](hol-semantics.md) and records the resulting judgements.
2. **Share immutable nodes.** The kernel stores types, terms, hypothesis sets and theorems in a directed acyclic graph (DAG). Hash-consing gives identical structures a shared identifier. Each proof step can refer to earlier steps.
3. **Build the tables.** The prover converts the DAG into a typed intermediate representation (IR) in static single assignment form. A row can refer to a value by its identifier. The prover counts reads and stores the data in aligned columns for parallel evaluation.
4. **Plan segments.** The scheduler partitions proof steps in dependency order. The first segment also holds global tables. References can cross segment boundaries. The [AIR constraints](air.md) check the references across the whole proof.

The IR defines [17 table types](../../crates/zkhol-ir/src/tables.rs) and [35 typed lookup buses](../../crates/zkhol-ir/src/bus.rs). Each bus connects the rows that supply a tuple to the rows that consume it. This lets workers evaluate rows in parallel while the proof preserves dependencies.

## Computation

The optional computation evaluator (CV) represents values as natural numbers and pairs. It evaluates function arguments before each call and records arithmetic operations, function calls and branch choices. The top-level return supplies a HOL+ equality for `ComputeEval`.

The verifier [compiles the public program and branch choices](../../crates/zkhol-ir/src/semantics/vm.rs) into gates and wires. A `Let` binding or function parameter refers to the wire that supplies its value. The program determines pair structure and projections. The [computation constraints](air.md#computation) check numeric values, selected branches and the result.

The compiler accepts at most 256 root inputs, a nesting depth of 256 and one million expression visits per public call. Verification work grows with the length of the selected execution path.

## Proving and verification

The base field is BabyBear, with prime $p = 2^{31} - 2^{27} + 1$. The extension field is $\mathbb{F}_p[X]/(X^4 - 11)$. Poseidon2 uses a state width of 16 and an S-box exponent of 7.

1. The prover evaluates each main table on an extended domain and commits to the rows with a Merkle tree. The transcript binds the public statement, FRI configuration and main roots in segment and table order.
2. The prover and verifier derive shared challenges for syntax tree digests and LogUp lookups. The prover builds the auxiliary columns and commits to them.
3. For each active table, the prover evaluates the constraints, commits to the quotient chunks and opens polynomials at points outside the evaluation domain. DEEP composition combines the opening claims. FRI checks the degree bound through folding and sampled openings.
4. A binary tree combines segment digests with Poseidon2 and adds their LogUp sums. The verifier checks every segment and table proof, reconstructs the tree and checks the root sum against the public inputs.

The tree gives one root commitment. Proof size and verification work still include all leaves.

## Execution and storage

The CPU controls the transcript, schedules work and assembles the proof. The [CPU guide](../guides/cpu.md) describes vector arithmetic, memory planning and disk storage. The [CUDA guide](../guides/cuda.md) describes device jobs and data reuse in GPU memory. Both backends use the same field representation, constraints and proof format.
