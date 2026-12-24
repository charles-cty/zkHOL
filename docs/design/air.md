# Algebraic intermediate representation

The algebraic intermediate representation (AIR) constrains table rows, transitions and public inputs. The verifier checks local polynomial constraints and a global balance of lookup contributions. The [HOL+ rules](hol-semantics.md) define the judgements that these constraints encode.

## Types, terms and judgements

| Table | Required relation |
| --- | --- |
| `TypeTable` | Each type has a structural description and a digest. The first type is `bool`. The theory identifies constructors, arities and function types. |
| `TermTable` | Each term has a type, a structure and a digest. `ConstantInstance` links a constant to its public signature index, symbol fingerprint and instantiated type digest. |
| `EqTable` | An equality term decomposes into the equality operator and its two arguments. |
| `HypSetTable` | Each set is empty or has a head and a tail. Set operations check singleton construction, union, removal and free-variable conditions. |
| `ProofRuleTable` | Each active step selects a rule and supplies its premises, hypotheses and conclusion. |

The prover computes syntax tree digests from the leaves up with the shared challenge $\zeta$. The verifier evaluates the same digest on the public syntax trees for exported judgements and axioms. Internal node identifiers are local to the prover.

## Proof order and definitions

For a proof with $N < 2^{26}$ steps, each active step $i$ supplies $i$ and consumes $i+1$ on the `ProofIndex` bus. The public boundary consumes $1$ and supplies $N+1$. The verifier checks the exact step ranges for the [proof domains](zero-knowledge.md#proof-domains).

For each premise $j$, the row reconstructs $i-j-1$ from four bytes. The high byte and its product with 64 must each fit in a byte. This bounds the difference and enforces $j < i$.

Each definition supplies `(step, symbol, is_type, conclusion_digest, premise_digest)`. The public theory consumes the same tuple. A constant definition uses zero for the premise digest. A type definition reads the premise conclusion at type `bool` from `TermDigest` and requires an empty hypothesis set. The verifier replays the [definition certificates](hol-semantics.md#definition-certificates) in native code.

## Instantiation and sorts

- `SubstTable` follows application children and abstraction bodies. Opening and closing increase the binder depth under an abstraction.
- `Binding` supplies one sorted sequence with a terminator for each substitution map. `Resolve` checks that skipped keys differ from the requested key and decrements the remaining length. It returns the matching value or the identity at the terminator.
- `TypeImage` follows type constructors and binder types. `HypImage` applies the same map to each hypothesis and reconstructs the set by singleton and union operations.
- `Rom` supplies facts that the verifier reconstructs from the approved theory. These include sort fingerprints, entailments, conjunction members and arities.
- `SortClassTable` checks the top sort, variable entailment, constructor arguments and conjunctions. `SortPart` counts down the parts of a conjunction. For constructors with more than two arguments, the table uses right-associated pairs and synthetic suffix sorts. The public syntax tree keeps the original arguments.

## Computation

`Execution` matches the [compiled gates](architecture.md#computation) and their input wires. Zero and inverse equations check the branch choices. Instruction events bind the trace, step, frame, function, opcode, bridge flag, operands and result to `ComputeTable`.

`ComputeCall` matches call sites to returns by trace, call, function, arguments and result. `ComputeBridge` links the top-level return to the HOL application and result terms. The public computation binds the digest of the result equation.

`ByteTable` starts with an active zero. Each active successor increments the value by one. The active prefix ends at 255. All later rows have zero value and multiplicity and must stay inactive. A 30-bit range check uses four bytes and checks that four times the high byte also fits in a byte. `NatEquation` checks $ab+c=d$ with two 15-bit limbs per number, a bounded carry and a zero product of the high limbs. These equations constrain arithmetic, comparison and division. For division by zero, the quotient is zero and the remainder is the dividend.

## Lookup balance

For each lookup slot, let $d$ be the compressed denominator, $g$ the gate, $m$ the signed multiplicity and $q$ the quotient. The row must satisfy both equations.

$$
q d = m, \qquad (1-g)q = 0.
$$

Each table starts its running sum at zero, adds the slot quotients for each row and ends at its sum $S$. The verifier reconstructs the public contribution from the approved statement. The prover and verifier require the following balance.

$$
\sum_{\text{segments, tables}} S + S_{\text{public}} = 0.
$$

In the [ZK profile](zero-knowledge.md#lookup-totals), each transmitted total includes an offset. The offsets cancel across all tables. The verifier checks their shared opening and uses the local opening in the terminal constraint.

For a table with domain size $n$, the prover splits the constraint quotient of degree below $3n$ into $Q_0 + X^n Q_1 + X^{2n} Q_2$.

## Implementation

The prover and verifier share the [field formulas](../../crates/zkhol-ir/src/air.rs), [rule relations](../../crates/zkhol-ir/src/air/relations.rs) and [semantic constraints](../../crates/zkhol-ir/src/semantics/). The [slot definitions](../../crates/zkhol-ir/src/slot_specs.rs) specify lookup inputs for the constraints and witness construction.
