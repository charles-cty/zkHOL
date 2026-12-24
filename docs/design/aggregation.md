# Segment aggregation

Evaluate a dedicated recursive STARK verifier first if each worker must finish a segment and release its trace. The main cost to check is the size of the parent proof job. A sumcheck over the segment index needs a new opening protocol and repeated access to witness data. Both designs can use the native prover. Both are proposals.

## Requirements

- Keep the public statement independent of machine memory and the lowering cap.
- Reserve the worker, transfer and reduction buffers before dispatch. Bound the number of live workers by the available RAM, VRAM and worker count.
- Derive common lookup challenges after all main commitments. Keep the input order fixed when workers finish out of order.
- Keep individual lookup totals, witness openings and reduction messages private. Require one root proof with a verifier cost independent of the number of leaves, apart from public inputs and tree depth.
- Use the same field, AIR, LogUp, Poseidon2, FRI and hardware backends as the program prover.

## Dedicated recursive verifier

Each leaf covers a contiguous step range. Commit to an ordered tree of leaf descriptors, main roots and hiding roots. Bind the tree root, statement digest, layout parameters and query policy before sampling the global challenges. A leaf proves the local AIR under these challenges. Cross-segment theorem references use the existing buses.

The parent AIR must verify both child proofs, including Fiat-Shamir replay, degree bounds, DEEP composition and Merkle multiproofs. It must check the same statement, parameters and challenges for both children. Constrain contiguous ranges and the child indices. Recompute the descriptor subtree root. Add the masked lookup totals and the four shared edge evaluations. Bind the verifier circuit and the tree level. The root checks coverage, the original descriptor root, global challenge derivation, edge cancellation and the public lookup balance. Only the root proof is published. The recursive prover must hide its child inputs.

The leaf must bind the global step identifiers and the number of active rows to its descriptor. Check the first and last active identifiers and the consecutive order inside the range. Check the same ordered partition in the parent. The global tables occur once. Give each of them a unique position in the descriptor tree. The parent must also constrain any missing child at the last level of an incomplete subtree.

A worker can release the trace after producing the leaf. A streaming reduction in index order retains one pending sibling per level. Limit the number of outstanding leaves so out-of-order completion cannot accumulate unbounded proofs. First size the Poseidon2 verification trace for two children. Its workspace can exceed the leaf workspace. The verification circuit must also fit its own next level.

## Sumcheck over segments

Let the segment height be $h$, the padded segment count $s$ and the padded row count $N=sh$. Use a common height within a group. Include the last partial segment and enforce the padding policy. At each Boolean segment index and local row, use the main columns, packed auxiliary columns, next active flag and next LogUp prefix. For the rule AIR these are the only two successor values. Other tables require their own transition sets.

Commit to the main data before the lookup challenges and to the auxiliary data before the constraint and equality weights. Form the residual from the actual row constraints with random constraint weights. Apply the first, last and transition selectors at the logical table boundaries. Weight each row by a random multilinear equality polynomial. A valid witness gives a zero sum. For a multilinear extension of the columns, the cubic row constraints and quadratic boundary constraints with one selector give degree at most three per variable before the equality weight. The weighted residual has degree at most four.

Each round pairs the two halves along one segment bit. Evaluate the residual on the interpolated rows at five grid points and reduce each grid value over the pairs. Check the two Boolean endpoints against the preceding claim. Bind the round message before deriving the next challenge. Fold every column at that challenge. Continue over the local row variables, or prove the remaining row sum separately.

The final claim requires succinct authenticated multilinear openings against the original commitments. This includes the shift across segment boundaries. The existing per-table FRI openings authenticate univariate values. Merkle roots alone cannot authenticate a linear combination of independent traces. A complete design needs a reduction to the commitment scheme, a binding argument for the shifted values and a hiding protocol for every sumcheck message. Trace masks that vanish on the trace domain give no privacy for these row sums. The current verifier must not accept these messages.

## Operation counts

Run the model with a step count, a query count and one or more power-of-two segment caps.

```sh
cargo run --locked -p zkhol-zk --example aggregation_cost -- 1000000 24 1024 4096 16384 65536
```

The two columns of AIR counts below refer to different arithmetic. The folding grid uses extension values for the interpolated main columns. The STARK leaf uses base field main columns on the coset. These counts give no wall-clock prediction.

| Cap | Leaves | Segment rounds | Folding AIR evaluations | Leaf AIR evaluations | Poseidon2 permutations for all leaf paths, upper bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 977 | 10 | 5,237,760 | 4,001,792 | 3,333,524 |
| 4,096 | 245 | 8 | 5,222,400 | 4,014,080 | 1,113,770 |
| 16,384 | 62 | 6 | 5,160,960 | 4,063,232 | 364,064 |
| 65,536 | 16 | 4 | 4,915,200 | 4,194,304 | 118,240 |

- Folding uses $5h(s-1)$ residual evaluations for the segment variables. The output volume counts one extension element per folded column per pair. With a cap of 16,384 it is 1,668,022,272 bytes across all rounds. Peak memory depends on tile size and the number of workers. The estimate excludes the local row reduction, authentication, input reads and masking.
- The leaf count uses one proof per real segment, with padding to the common height. The model counts fourfold coset evaluations. It bounds the parent work to authenticate leaf openings from the current ZK profile. At tree depth $d$, at most $\min(2^d,q)$ nodes need compression. FRI opens both halves with a shared root. Each Poseidon2 permutation uses 141 S-boxes. The model excludes transcript permutations, field checks, all higher levels and the cost to prove the parent AIR.
- Both estimates exclude the global tables. Type, term, hypothesis and binding tables have order or boundary constraints. Splitting them requires verified boundary transitions. A local reset at each segment would change those constraints.

### Parent memory

Assume a dedicated hash table with one Poseidon2 round per row. With a cap of 16,384, one child needs at most 5,872 permutations for its paths. Two children then need up to $2 \times 5{,}872 \times 21 = 246{,}624$ round rows. A fixed table for this bound has 262,144 rows after padding. Its 16 state columns alone occupy 16 MiB on the trace domain and 64 MiB on a fourfold extension. This excludes intermediate powers, routing, auxiliary columns, coefficients, trees and all checks outside path authentication. A different round layout trades width for height.

Before selecting the recursive format, size the full two-child verifier AIR, then repeat the calculation using the resulting parent proof as a child. Each level must fit the same worker budget. The parent must also fit when only one worker can run. Reducing the leaf cap alone cannot guarantee this. If the parent dominates the budget, evaluate a wider hash row or a tiled opening reduction for the sumcheck design.

## Implementation boundary

The current prover uses [logical domains](zero-knowledge.md#proof-domains). It reads the original rule columns directly, schedules local LogUp scans under the [memory budget](../guides/cpu.md#plan-segments-and-storage) and combines the prefixes in order. The NTT, commitment trees and FRI still use the logical domain height. The verifier checks each logical table proof. Independent end-to-end segment proofs require a complete aggregation protocol.
