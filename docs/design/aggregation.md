# Recursive segment proofs

Use `prove --recursive --require-zk` to prove independent rule segments and publish one zero-knowledge root. Use `zkhol-verify --require-recursive --require-zk` to require both properties. The proof body contains **three STARKs** for any supported number of segments. The file also contains the public statement, proof settings, segment cap and descriptor root.

The recursive path uses the native BabyBear field, Poseidon2, LogUp and FRI. It runs the HOL rules in the existing program tables. The parent proves a fixed circuit for the child verifier. This adds work at each merge. A recursive proof can exceed the size of a direct proof for a small program.

## Commands

Use an [independently approved statement](trust-model.md#approve-a-statement). These commands use the same input and computation as the [quick start](../../README.md#quick-start).

```sh
target/release/zkhol prove examples/typeclass_monoid.holp --compute fib:15 \
  --recursive --require-zk --max-segment-rows 16384 -o root.zkhol
target/release/zkhol-verify root.zkhol --statement expected.json \
  --require-recursive --require-zk --deny-axioms
```

The cap is a maximum. The prover selects a cap within its memory budget before lowering. The file records the selected cap. Changing it leaves the approved statement unchanged. The verifier derives the exact partition and circuit from the cap, profile and statement. Use `--key-memory-mb` on the verifier to limit the estimated workspace for key generation.

## Rust API

The prover consumes the IR. Use the same cap for lowering and key generation. Both applications can cache a key for repeated proofs with the same table dimensions, step count, cap and FRI settings.

```rust
use zkhol_zk::RecursiveKey;

let proving_key = RecursiveKey::for_prover(&ir.statement, &cfg, cap, &runtime)?;
let proof = proving_key.prove(ir, &runtime)?;

let key = RecursiveKey::new(&expected, &cfg, cap)?;
key.verify(&proof, &expected)?;
```

Generate the verifier key locally from the accepted parameters. The standalone build needs no prover, GPU or lowering code. The [file codec](../../crates/zkhol-verifier/src/lib.rs) has separate functions for the recursive format, `encode_recursive_into` and `decode_recursive`.

## Commitments and coverage

The [prover](../../crates/zkhol-zk/src/recursion/recursive/prover.rs) groups the global tables in one leaf. Each rule segment has its own leaf, transform plans, main and auxiliary commitments, quotient and FRI proof. All leaves use the same three program challenges.

1. Commit to the main and hiding columns of every active table. Hash the start, length, table kinds, padded heights and roots of each leaf in order. Reduce the rule digests in a binary tree. Combine the global digest on the left with the rule digest on the right. With zero rules, use only the global digest.
2. Bind the approved statement, FRI settings, cap, root instruction commitment and descriptor root in the program transcript. Sample the AST and lookup challenges. Compute the shared AST digests once.
3. Rebuild the leaf commitments from the same inputs and seeds. Prove the leaves in bounded parallel batches. The ordered reduction must reproduce the descriptor root from the first pass.
4. Prove each pair of children. The parent constrains the descriptor digest, sum of masked lookup totals and four shared mask evaluations. The root verifier independently derives the challenges, requires the negative public lookup sum and checks four zero edge sums.

A segment starting at step offset $s$ with $l$ active rows must start with theorem ID $s+1$. Adjacent active IDs increase by one. Activity is a prefix. Row $l-1$ must be active. If $l<n$, row $l$ must be inactive. The [boundary quotients](../../crates/zkhol-zk/src/stark.rs) use synthetic division of the masked main polynomials. The parent adds the same terms at the child opening point. The remaining HOL lookups include cross-segment references.

The key fixes subtree lengths and parent offsets. The right child starts after the left rule interval. Equal complete subtrees merge immediately. The prover joins the remaining subtrees from right to left. The final partial segment can split once to save padding, according to the [lowering rule](../../crates/zkhol-ir/src/tables.rs). The verifier derives the same split. There are no prover-supplied empty siblings.

## Dedicated recursive verifier

The [key compiler](../../crates/zkhol-zk/src/recursion/recursive.rs) emits instructions for each distinct subtree shape. It reuses a shape across complete subtrees at the same depth. Each higher circuit contains the expected instruction commitment of each recursive child. The verifier pins the last instruction commitment before checking its three proofs.

| Table | Main columns | Purpose |
| --- | ---: | --- |
| `VerifierCode` | 8 | Public instructions, operands, result IDs and read counts |
| `VerifierGate` | 34 | Quartic arithmetic, equality, inverses, coordinate extraction, public inputs and permutation ports |
| `VerifierHash` | 300 | One complete Poseidon2 permutation per active row |

The [circuit AIR](../../crates/zkhol-ir/src/semantics/circuit.rs) uses four typed buses. Each arithmetic row consumes its instruction. Operand reads must balance result uses by ID and value. Each permutation has four input ports and four output ports. The public bus binds eleven quartic inputs per node. These are three program challenges, the starting offset, two packed digest halves, the masked sum and four edge evaluations. Child inputs remain inside the parent witness.

The [child circuit](../../crates/zkhol-zk/src/recursion/recursive/child.rs) performs the following checks.

- Replay the chip transcript with the exact absorb order, integer encoding, padding and squeeze positions. Derive the constraint challenge, opening point, DEEP weights, hiding challenges, FRI challenges and ordered query words.
- Evaluate the [same AIR](../../crates/zkhol-ir/src/air.rs) as the scalar and SIMD implementations. Pack the auxiliary coordinates, apply the hiding correction and check the three quotient chunks at the opening point.
- Constrain a canonical 31-bit representative of each query word. The low bits determine the coset point, the path directions and the side of each fold. The top four bits can all be one only when the low 27 bits are zero.
- Hash the private openings, check the Merkle paths and compute the DEEP value from the same row words. Authenticate both FRI values at each layer, check the fold and evaluate the final polynomial. The public profile uses one coefficient. The ZK profile uses five.
- For a recursive child, check its instruction commitment, derive its node challenges and balance all three table sums against its eleven public inputs. Check cancellation of its four mask evaluations.

Each draw has a fixed number of instructions. The prover expands shared Merkle paths from the child multiproof. Equal draws use the same row values. The number of distinct positions cannot change the public circuit layout.

## Cost and limits

Let $s$ be the number of rule segments, $q$ the query count and $H$ the largest of the three root table heights. The verifier builds at most $O(1+\log s)$ distinct keys for a nonempty rule tree. Preprocessing includes a fourfold low-degree extension and Merkle commitment of each fixed instruction table. The CLI regenerates the key for each invocation. The Rust API can reuse it.

With a prepared key, the verifier checks three STARKs and eleven public input tuples. The proof body has an $O(q\log^2 H)$ authentication bound for fixed widths. The verifier also reads and validates the approved statement, definition certificates and public CV paths. These costs depend on the public input. The root height depends on the child domains and profile. The proof has no list of segments.

The scheduler holds a bounded batch of leaf outputs, one pending sibling per tree height and the global leaf. It releases child proofs after building their parent's witness. The segment cap bounds each rule transform. Global tables, the AST digest array and the parent workspaces have separate bounds. Each padded table must fit the field limit of $2^{25}$ rows. A smaller rule cap alone cannot ensure that a parent fits. See [CPU and memory](../guides/cpu.md#plan-segments-and-storage).

The [ZK profile](zero-knowledge.md) masks private columns and lookup totals at every level. The fixed instruction columns are public. The segment cap, statement dimensions, root and profile remain public. The recursive protocol needs independent security review.

## Component APIs

### Program aggregation

The [FRI batch API](../../crates/zkhol-zk/src/recursion/fri_verifier/program.rs) can consume an existing direct program proof. It proves the opened rows, Merkle paths, DEEP accumulation and FRI checks in two tables. Its caller still checks the program AIR, out-of-domain evaluations, challenge words and query schedule. Use `RecursiveKey` to prove the full verifier and publish only the root.

### Hash component

The [hash trace](../../crates/zkhol-zk/src/recursion/hash_trace.rs) records chip transcripts, row hashing and Merkle compressions. Its standalone component accepts direct permutation calls and tree openings. The [operation count example](../../crates/zkhol-zk/examples/aggregation_cost.rs) models the hash component in isolation. Use the complete reduction layout for memory admission.
