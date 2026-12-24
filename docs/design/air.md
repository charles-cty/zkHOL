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

## Recursive verifier

The [recursive circuit](aggregation.md#dedicated-recursive-verifier) uses three tables outside the public HOL statement. The verifier computes the main commitment of `VerifierCode` from the accepted layout. It binds the operation, operands, output identifier and use count of each instruction. `VerifierGate` consumes that instruction and uses the `VerifierWire` bus for quartic values. Each multiply or inverse has four coordinate equations. An inverse must multiply its operand to one. The `VerifierPublic` bus binds each input by position and all four coordinates.

`VerifierHash` uses the same Poseidon2 round constraints as the hash component. The `VerifierPort` bus connects each four-word group to its input or output in a particular permutation. The arithmetic rows use these ports for all transcript, compression and row hash operations. Each selector is Boolean. Products of two witness coordinates and one selector give degree at most three.

The rule table enforces consecutive active theorem IDs. An independent rule leaf adds boundary terms with consecutive powers starting at $\lambda^{512}$. These constrain the first ID, the final active flag and the first padding flag when padding exists. Each term divides a column minus its required value by the linear factor at the specified subgroup point.

## Standalone components

### Verifier hashes

The [hash component](aggregation.md#hash-component) uses the `Permutation` table. Its active rows start with direct requests and continue with Merkle compressions. Either group can be empty. Each direct row supplies its ID and both 16-word states on the `Permutation` bus.

A compression row hashes the left and right digests together. It adds the left digest to the first eight output words. It supplies the result on the `MerkleNode` bus with the tree ID, depth $d$ and position $i$. It consumes the selected children at depth $d+1$ and positions $2i$ and $2i+1$. At least one child must be selected. An unselected child supplies a sibling digest as private input to the compression.

The verifier expects one root at depth and position zero for each tree, less the selected leaves at their declared positions. Intermediate nodes cancel. Each edge increases depth by one. The table height is less than the field characteristic, so a disconnected cycle cannot balance its depth labels.

### FRI verifier

The [FRI table](../../crates/zkhol-ir/src/semantics/fri.rs) uses 147 main columns and 28 lookup slots. It has five row types.

- An input row absorbs one block of the chip transcript or one block of a private opening. Transcript rows check the requested challenge words. Opening rows carry the hash state and a separate DEEP sum.
- A sponge row checks one permutation. The schedule fixes each root absorption, challenge, coefficient block and query draw. The state carries across steps and resets only at the start of a child.
- A sample row checks a transcript word $w$ against its position $i$ in a domain of size $m$. It enforces $w=i+mh$ and $h+s=\lfloor(p-1-i)/m\rfloor$. Both $h$ and $s$ have 26 bits. This fixes the canonical integer representative for every supported domain. The row also evaluates the final polynomial at the last folded point.
- A leaf row hashes one distinct quartic value with the length tag 4. Its digest connects to a Merkle path. The lookup multiplicity counts all queries that use that leaf.
- A fold row selects the queried side of a pair $(L,R)$ and checks $2xF=x(L+R)+\gamma(L-R)$ in the quartic extension. Here $x$ is the first point of the pair and $\gamma$ comes from the layer transcript. The next row for this query uses the reduced index, $x^2$ and the folded value $F$.

The FRI schedule and ordered positions use `FriStep` and `FriSample`. A standalone batch has public initial states and DEEP values. The program aggregate binds the initial state on `FriSeed` and each private sample value on `DeepValue`. The other buses link the draw words, coefficients, challenges, authenticated values and fold results. The ZK profile uses five coefficients on 16 points. The public profile uses one coefficient on four points.

#### Private openings

The [input constraints](../../crates/zkhol-ir/src/semantics/fri/input.rs) use `VerifierInput` for the operation ID, reset flags, tree position, lengths, padding and query multiplicity. Each continuation must follow the preceding ID. The `TranscriptBlock` bus binds public words and selected squeeze outputs. The `DeepWeights` bus binds the eight quartic coefficients of each opening block.

For a query point $x$, set $a=1/(x-z)$ and $b=1/(x-gz)$. The public offset subtracts the weighted out-of-domain evaluations. The weights on the private main and auxiliary words are $(a+b)\eta^i$. The quotient words use $a\eta^i$. The exponent continues across all three matrices. In the ZK profile the first four hiding words contribute at the local and shared points. The next four form the randomizer value. The last eight enter only the hash. Unused lanes in a partial block must be zero.

## Implementation

The prover and verifier share the [field formulas](../../crates/zkhol-ir/src/air.rs), [rule relations](../../crates/zkhol-ir/src/air/relations.rs) and [semantic constraints](../../crates/zkhol-ir/src/semantics/). The [slot definitions](../../crates/zkhol-ir/src/slot_specs.rs) specify lookup inputs for the constraints and witness construction.
