# Trust model

Accept a proof only after you approve its public statement independently. The statement identifies the theory, assumptions, computations and judgements that the proof establishes. The ZK profile targets the private derivation. The protocol needs independent review before use with sensitive data.

## Approve a statement

1. Obtain the expected `PublicStatement` from a trusted source. To derive it locally, run [`zkhol prove --statement-only`](../../README.md#quick-start) on trusted input. This command executes the script and any requested computation, then builds the tables to derive their public dimensions.
2. Review the declarations, definitions, type classes, axioms, exported judgements and computation definitions. Check the typed syntax trees. Display strings alone cannot establish the meaning of a proposition.
3. Keep the approved JSON file separate from the proof. Distribute it through a trusted channel. A statement supplied by an untrusted prover needs independent review.
4. Run the standalone verifier with the approved file.

```sh
target/release/zkhol-verify proof.zkhol --statement expected.json --require-zk
```

The verifier compares the entire decoded statement and checks the STARK. Any change to the expected statement causes a mismatch. In Rust, use `verify_zkhol_proof_against` for a direct proof or [`RecursiveKey::verify`](aggregation.md#rust-api) for a recursive proof. The CLI adds the policy checks below.

For diagnostics, `--embedded` and the Rust function `verify_zkhol_proof` check internal consistency only. The embedded theory and theorem remain unapproved.

## Verification policy

The `axioms_used` field lists axiom steps in DAG order. It can include steps outside the dependencies of a single exported theorem. Each entry includes a label, a typed proposition (`prop_ast`) and a display string. The CLI renders the proposition from the typed data. Review the definitions of the symbols in each proposition.

By default, verification with `--statement` requires the exact approved axiom list and at least 24 FRI queries.

| Option | Requirement |
| --- | --- |
| `--deny-axioms` | The axiom list must be empty. |
| `--hol-light-axioms` | Use `--statement`. Each axiom must match a [standard HOL Light axiom](../guides/hol-light.md#symbols-and-axioms) by label and typed proposition. |
| `--deny-compute` | The statement must contain no CV calls. |
| `--min-queries N` | Require at least `N` FRI queries. The permitted range for this option is 1 to 256. |
| `--require-recursive` | Require one recursive root and check its fixed instruction commitment. |
| `--key-memory-mb N` | Limit estimated recursive key generation workspace to `N` MiB. |
| `--require-zk` | Select the ZK profile when proving. Require its commitments, openings and checks when verifying. |

## Disclosure and assumptions

The default public profile opens unmasked table rows on the extended domain. It can reveal witness information. The [ZK profile](zero-knowledge.md) randomizes the private trace, lookup totals, quotient splits and FRI composition. The verifier checks the protocol equations. Fresh, secret randomness is a prover responsibility. The proof cannot certify how the prover obtained its seeds.

Both profiles disclose the type and constant signatures, constant instances, definition equations, type definition premises, classes, sorts, effective arities, exports and axioms. The statement also discloses HOL and CV step counts, CV programs, inputs, outputs and branch choices. This includes computations outside the exported results.

The `table_domains` array gives power-of-two heights before profile padding in [table order](../../crates/zkhol-ir/src/tables.rs). Zero means that a table is absent. The rule entry gives the first logical domain height. For a direct proof, the verifier derives any second rule domain from the step count. For a recursive proof, the file discloses the segment cap. The verifier derives every range and child circuit from that cap and the approved parameters. These dimensions can reveal information about the derivation. The statement and the proof settings determine all proof table heights.

Verification relies on the HOL type and definition checker, the theory tables, the CV compiler, field and hash implementations, and the verification code. The verifier checks definition dependencies in native code. It accepts the approved class closure and effective arities as assumptions. A computation establishes a result relative to the approved function body. Equivalence to a separate library definition requires its own proof.

The project makes no formal soundness claim or quantitative security guarantee. The recursive path also depends on the verifier compiler, the fixed instruction commitment, the cross-table connections and the composition of the proof checks across all levels.

## Standalone verifier and file format

Build the verifier separately to isolate its Cargo features. The build includes the DAG and native definition checker. It excludes the prover, hardware backend, IR lowering, disk store, script frontend and CV interpreter.

```sh
cargo build --locked --release -p zkhol-verifier
```

The [file decoder](../../crates/zkhol-verifier/src/lib.rs) reads the following fields in order.

| Field | Encoding |
| --- | --- |
| Header | `zkHOL\x07STARK\x00` for a direct proof or `zkHOL\x00RECURSIVE\x00` for a recursive proof |
| Statement length | Little-endian `u32` in bytes |
| Public statement | JSON with the specified length |
| Direct body | Fixed-width bincode for FRI settings, root digest and one or two logical domain proofs |
| Recursive body | Fixed-width bincode for FRI settings, segment cap, descriptor root and three verifier STARKs |

The decoder rejects unknown headers and trailing bytes. The direct verifier reconstructs the logical domain tree. The recursive verifier derives its own key and checks the [root proof](aggregation.md). Use the file decoder for untrusted files. The proof file limit is 256 MiB. The statement limit is 16 MiB. JSON decoding also enforces the nesting limit in `serde_json`. Verification can require more memory than the file size.
