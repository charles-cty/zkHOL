# Trust model — transparent v5

## What is approved?

The verification target is an exact `PublicStatement`, not a string rendered by a prover. Obtain it from a trusted source and keep it separate from the proof. `zkhol prove --statement-only` executes the local HOL script and optional CV evaluation without producing a STARK. This is a convenience for deriving a review document, **not** independent endorsement. Review and distribute those bytes via a trusted channel. A prover handing the verifier both files is not a trust anchor.

`zkhol-verify proof.zkhol --statement expected.json` compares the entire decoded statement and verifies the STARK. By default, the verifier accepts the exact axiom list in the pinned statement. A changed label, changed proposition or missing entry causes a mismatch. The default minimum is 24 FRI queries.

## Review the axioms

The statement field `axioms_used` lists the axiom steps in the proof DAG in order. It can include steps outside the dependencies of a particular exported theorem. Each entry contains a label, a typed proposition (`prop_ast`) and a display string. Review the proposition and the definitions of its symbols. A proof establishes its results relative to these axioms.

The CLI prints the list when it writes a statement or proof and after successful verification. It prints `Axioms (0)` for an empty list. It renders the typed proposition directly. For exact HOL Light matches it uses the corresponding source notation. The verifier ignores the prover's display string when rendering the proposition.

- `--deny-axioms` requires an empty list.
- `--hol-light-axioms` requires `--statement` and restricts the list to the three [standard HOL Light axioms](HOL_LIGHT.md). The verifier checks both the labels and the typed propositions.
- Older scripts can still pass `--allow-axioms` for the default behavior.
- `--embedded` checks consistency with the embedded theory only. The caller still needs to approve the statement independently.
- `--deny-compute` excludes CV. `--min-queries` controls the local query floor.

The lower-level `verify_zkhol_proof` checks the embedded statement. `verify_zkhol_proof_against` checks equality with a caller-provided statement. The CLI adds the optional policy checks.

The trusted computing base includes the HOL type and definition checker, static theory ROM and CV wiring compiler, field/hash implementations, and the verification code. Native replay of definitions is part of verification, not a claim that dependency unification is itself proved in AIR. Class closure and effective arities are public theory assumptions. CV semantics are relative to approved function bodies, not an independently proved equivalence to a separate library definition.

## Privacy and aggregation

**This is not a zero-knowledge protocol.** The artifact discloses the type/constant signatures, constant instances, definition equations, typedef premises, classes, sorts, effective arities, exported judgements, axioms, CV programs, inputs, outputs and branch paths, including non-exported computations. Trace commitments and openings have no established witness privacy guarantee. Do not process secrets with this mode. `--require-zk` is a refusal policy, not a privacy switch: proving aborts before reading the source and verification rejects transparent files. A future private mode requires a separate reviewed protocol and explicit disclosure specification. No security level or formal soundness/zero-knowledge proof is asserted here.

A commitment tree folds segment digests and LogUp sums. It is not a recursive proof of verification; every segment and chip proof is still transmitted and checked. CV gate compilation scales with the specialized execution path.

## Distribution

Build `cargo build --locked --release -p zkhol-verifier` separately. The binary is `target/release/zkhol-verify`. The verifier build retains the DAG and native HOL definition checker, but does not select the STARK prover, hardware backend, IR lowering, SSD storage, script frontend or CV interpreter. A workspace-wide build may unify Cargo features; use the separate build for distribution.

The v5 file starts with `zkHOL`, byte 5, `TRANSPARENT` and a zero byte. A little-endian u32 length precedes the JSON statement. The fixed-width bincode tail contains FRI settings, the root digest and a flat vector of segment proofs. The verifier reconstructs the canonical tree. File and JSON limits are 256 MiB and 16 MiB, respectively, with serde_json's nesting limit. These are file limits, not a bound on verification resources. Old raw bincode proofs must be regenerated. Do not deserialize an arbitrary file directly as `ZkHolProof`.
