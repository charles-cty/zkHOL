# Trust model — transparent v5

## What is approved?

The verification target is an exact `PublicStatement`, not a string rendered by a prover. Obtain it from a trusted source and keep it separate from the proof. `zkhol prove --statement-only` executes the local HOL script and optional CV evaluation without producing a STARK. This is a convenience for deriving a review document, **not** independent endorsement. Review and distribute those bytes via a trusted channel. A prover handing the verifier both files is not a trust anchor.

`zkhol-verify proof.zkhol --statement expected.json` compares the entire decoded statement and verifies the STARK. The CLI defaults to no axioms and a minimum of 24 FRI queries. `--allow-axioms` admits the pinned list; `--deny-compute` excludes CV; `--min-queries` controls the local query floor. `--embedded` requests consistency only and is not evidence that the local user approved the proposition, definitions, functions or axioms. The CLI prints typed ASTs instead of interpreting the untrusted `pretty` strings as theorems. The lower-level `verify_zkhol_proof` is also relative to the embedded statement. `verify_zkhol_proof_against` checks equality with a caller-provided statement but does not enforce the CLI's extra policy.

The trusted computing base includes the HOL type and definition checker, static theory ROM and CV wiring compiler, field/hash implementations, and the verification code. Native replay of definitions is part of verification, not a claim that dependency unification is itself proved in AIR. Class closure and effective arities are public theory assumptions. CV semantics are relative to approved function bodies, not an independently proved equivalence to a separate library definition.

## Privacy and aggregation

**This is not a zero-knowledge protocol.** The artifact discloses the type/constant signatures, constant instances, definition equations, typedef premises, classes, sorts, effective arities, exported judgements, axioms, CV programs, inputs, outputs and branch paths, including non-exported computations. Trace commitments and openings have no established witness privacy guarantee. Do not process secrets with this mode. `--require-zk` is a refusal policy, not a privacy switch: proving aborts before reading the source and verification rejects transparent files. A future private mode requires a separate reviewed protocol and explicit disclosure specification. No security level or formal soundness/zero-knowledge proof is asserted here.

A commitment tree folds segment digests and LogUp sums. It is not a recursive proof of verification; every segment and chip proof is still transmitted and checked. CV gate compilation scales with the specialized execution path.

## Distribution

Build `cargo build --locked --release -p zkhol-verifier` separately. The binary is `target/release/zkhol-verify`. The verifier build retains the DAG and native HOL definition checker, but does not select the STARK prover, hardware backend, IR lowering, SSD storage, script frontend or CV interpreter. A workspace-wide build may unify Cargo features; use the separate build for distribution.

The v5 file starts with `zkHOL`, byte 5, `TRANSPARENT` and a zero byte. A little-endian u32 length precedes the JSON statement. The fixed-width bincode tail contains FRI settings, the root digest and a flat vector of segment proofs. The verifier reconstructs the canonical tree. File and JSON limits are 256 MiB and 16 MiB, respectively, with serde_json's nesting limit. These are file limits, not a bound on verification resources. Old raw bincode proofs must be regenerated. Do not deserialize an arbitrary file directly as `ZkHolProof`.
