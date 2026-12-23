# AIR and public boundaries — v5

The scalar OOD verifier and packed prover use `AirField`. Chip-specific constraints are in `zkhol-ir/src/air.rs`, `zkhol-ir/src/air/relations.rs` and `zkhol-ir/src/semantics/{logic,vm}.rs` under `crates/`. Slot evaluation is shared with witness construction via `slot_specs.rs` and `semantics/mod.rs`.

## Contracts

* `TypeTable` and `TermTable` supply numbered structural nodes and bottom-up typed AST digests. The theory ROM ties constructor numbers to symbols, effective arity and function status. The first type is bool. `ConstantInstance` links each constant row to the public signature index, symbol fingerprint and instantiated type digest. The verifier checks the declared scheme and required sorts.
* `EqTable` decomposes equality applications. `HypSetTable` handles empty/cons and operations. `ProofRuleTable` checks selectors, premise references and the rule relations in [HOL_SEMANTICS.md](HOL_SEMANTICS.md).
* `ProofIndex`: for each active step i, provide i and consume i+1. The public boundary consumes 1 and provides N+1. The statement requires N < 2^26. For each used premise, `i − premise − 1` is reconstructed from four bytes; both the high byte and 64 times the high byte must be bytes. The segment ranges are also checked for contiguity.
* `Definition`: each active definition provides `(step, symbol, is_type, conclusion_digest, premise_digest)`. The public theory consumes those same records. Constant definitions use zero for the last field. Type definitions read the actual premise conclusion from `TermDigest` at bool and require an empty premise context. Native replay checks the public equations and dependencies; no unification oracle is assumed inside AIR.
* `Binding`, `Resolve`, `TypeImage`, `HypImage`, `SubstTable`, `SortClassTable`, `SortPart` and `Rom` implement the instantiation and sort relations. Sort ROM facts are reconstructed from the approved theory, including synthetic suffix sorts for n-ary constructors.
* `ComputeTable`, `Execution`, `NatEquation` and `ByteTable` match program gates, SSA wires, events, branch conditions and bounded natural equations. [ARCHITECTURE.md](ARCHITECTURE.md) lists the current resource and disclosure limits.

For a slot with compressed denominator d, gate g and signed multiplicity m, the constraints are `q·d=m` and `(1−g)·q=0`. The per-chip running sum begins at zero and ends at the claim. The sum of claims over all segments plus the independently reconstructed public boundary must vanish. Both proving and verification reject nonzero global residuals.

The transparent v5 transcript includes the public theory, program semantics, statements, FRI configuration and ordered segment/chip commitments. The file format and approval policy are documented in [TRUST_MODEL.md](TRUST_MODEL.md). This is a contract summary, not a security audit or a proof of completeness of the constraint set.
