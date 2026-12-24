# Architecture

zkHOL converts a proof into a set of related tables. Each table describes one part of the proof, such as term structure or rule applications. The prover commits to the tables, and the verifier checks their relations against an [approved public statement](trust-model.md).

## Proof construction

1. **Read the source.** The frontend executes a HOL+ script or imports a checked [HOLTrace file](../guides/hol-light.md). The kernel applies the [HOL+ rules](hol-semantics.md) and records the resulting judgements.
2. **Share immutable nodes.** The kernel stores types, terms, hypothesis sets and theorems in a directed acyclic graph (DAG). Hash-consing gives identical structures a shared identifier. Each proof step can refer to earlier steps.
3. **Build the tables.** The prover converts the DAG into a typed intermediate representation (IR) in static single assignment form. A row can refer to a value by its identifier. The prover counts reads and stores the data in aligned columns for parallel evaluation.
4. **Plan segments.** The scheduler partitions proof steps in dependency order during lowering. The first segment also holds global tables. References can cross segment boundaries. The [AIR constraints](air.md) check the references across the whole proof.

The HOL program uses [17 table types](../../crates/zkhol-ir/src/tables.rs) and [35 typed lookup buses](../../crates/zkhol-ir/src/bus.rs). Each bus connects the rows that supply a tuple to the rows that consume it. This lets workers evaluate rows in parallel while the proof preserves dependencies.

## Computation

The optional computation evaluator (CV) represents values as natural numbers and pairs. It evaluates function arguments before each call and records arithmetic operations, function calls and branch choices. The top-level return supplies a HOL+ equality for `ComputeEval`.

The verifier [compiles the public program and branch choices](../../crates/zkhol-ir/src/semantics/vm.rs) into gates and wires. A `Let` binding or function parameter refers to the wire that supplies its value. The program determines pair structure and projections. The [computation constraints](air.md#computation) check numeric values, selected branches and the result.

The compiler accepts at most 256 root inputs, a nesting depth of 256 and one million expression visits per public call. Verification work grows with the length of the selected execution path.

## Proving and verification

The base field is BabyBear, with prime $p = 2^{31} - 2^{27} + 1$. The extension field is $\mathbb{F}_p[X]/(X^4 - 11)$. Poseidon2 uses a state width of 16 and an S-box exponent of 7.

### Direct proofs

1. The prover reads each rule column in step order from the original segments. It checks and skips intermediate padding. It evaluates each main table on an extended domain and commits to the rows with a Merkle tree. The transcript binds the public statement, FRI configuration, main roots and any hiding roots in segment and table order.
2. The prover and verifier derive shared challenges for syntax tree digests and LogUp lookups. Workers scan rule segments in parallel. The prover combines their local LogUp sums in step order and commits to the auxiliary columns.
3. For each active table, the prover evaluates the constraints, commits to the quotient chunks and opens polynomials at points outside the evaluation domain. DEEP composition combines the opening claims. FRI checks the degree bound through folding and sampled openings.
4. For two logical domains, the prover combines their digests with Poseidon2 and adds their LogUp sums. The verifier checks each table proof, reconstructs the root and checks the total against the public inputs.

Each Merkle tree has one multiproof for all sampled rows. The prover sorts the distinct indices and sends one digest per missing subtree, in left-to-right order. The verifier derives the same indices from the transcript and rejects missing or extra digests. Each FRI layer stores one pair of values per distinct fold position. The query count includes repeated samples.

The verifier checks at most two [proof domains](zero-knowledge.md#proof-domains). The first holds the global tables and up to $2^{25}$ rule rows. A second can hold only the remaining rule rows. A proof has at most 18 FRI instances. For fixed query count the proof body grows at most quadratically in the logarithm of the largest padded table height. Public input processing includes the CV compiler and definition checks.

### Recursive proofs

With `--recursive`, the prover commits to an ordered descriptor tree and derives common program challenges. Each rule segment has an independent STARK. The [binary reduction](aggregation.md#commitments-and-coverage) combines neighboring rule ranges and joins the result with the global tables. A parent constrains the complete child verifier, including the AIR at the opening point, transcript, DEEP, FRI, Merkle paths and lookup balance.

The [root circuit](aggregation.md#dedicated-recursive-verifier) uses three verifier tables. A deterministic instruction commitment binds each child circuit to the expected layout. The proof file omits all child proofs. The verifier derives the program challenges and public lookup contribution from the approved statement and root. In Rust, cache the key for proofs with the same layout and settings.

## Zero knowledge

Use `--require-zk` on the prover and verifier. The prover masks the main and auxiliary polynomials, the per-table LogUp totals, the quotient chunks and the DEEP composition. The verifier checks the hiding commitments, lookup balance and degree bound. Both transcripts bind the selected profile. See [zero knowledge and proof size](zero-knowledge.md) for the algebra, public inputs and assumptions.

## Execution and storage

The CPU controls the transcript, schedules work and assembles the proof. The [CPU guide](../guides/cpu.md) describes vector arithmetic, memory planning and disk storage. The [CUDA guide](../guides/cuda.md) describes device jobs and data reuse in GPU memory. Both backends use the same field representation, constraints and proof format.
