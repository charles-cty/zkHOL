# Zero knowledge and proof size

Use `--require-zk` on both commands in the [quick start](../../README.md#quick-start). The ZK profile targets the private rows of a valid HOL derivation. The statement, table dimensions, proof settings and public computation paths remain visible. The protocol needs an independent security review. See the [trust model](trust-model.md) before handling sensitive data.

## Proof domains

For a direct proof, the [layout code](../../crates/zkhol-zk/src/recursion/layout.rs) maps active rule rows from each lowering segment into a logical domain. It checks that discarded padding is zero. The prover applies each trace mask once per logical column. Each LogUp tile starts with a local sum of zero. The prover adds the preceding totals before it commits to the auxiliary columns. Changing the segment cap preserves the statement, commitment count and challenge order.

The fourfold extension of a BabyBear trace permits at most $2^{25}$ rows per table. The public step count is less than $2^{26}$. The first domain contains the global tables and up to $2^{25}$ rule rows. Only the remaining rule rows can use a second domain. The verifier checks the exact ranges, table order, presence and heights. This permits at most 18 table proofs for the 17 HOL program table types.

Let $n$ be the largest padded table height and $q$ the query count. Widths are fixed by the AIR. Each table supplies a fixed number of roots and out-of-domain evaluations, plus at most $q$ distinct row openings. A Merkle multiproof uses at most $O(q \log n)$ hashes. FRI has $O(\log n)$ layers with decreasing path lengths. For fixed $q$, the proof body and its verification cost grow at most as $O(q \log^2 n)$ in the private trace size. Sorting query positions also costs $O(q \log q)$ per layer.

The full file includes the public JSON statement. The verifier also reads that statement, checks definition certificates, builds public lookup tuples and compiles the selected CV paths. This work can grow with the computation. A large public statement can dominate both size and time. The prover still processes every private row.

With [recursive proving](aggregation.md), each rule segment uses its own padded domain. The cap and approved dimensions fix the shape of the binary reduction. The file includes the cap and a single descriptor root. The verifier checks three root tables. Child roots, challenge words, query positions, openings, out-of-domain evaluations, lookup totals and all intermediate proofs stay in the parent witness. The public instruction table is deterministic. Its main columns have no trace masks. Its auxiliary columns, the arithmetic and permutation witnesses, and the other proofs use the selected profile.

## Trace commitments

Direct proofs and recursive parents use an independent 32-byte seed from the operating system for each active table. For recursive leaves, the prover gets one fresh secret seed per job and derives a distinct seed for each table with keyed BLAKE3 and the table ordinal. Keyed BLAKE3 expands the seeds with separate labels for each use and column. Rejection sampling gives base field elements. A new proof gets new seeds. A cache rebuild within a proof uses the original seeds and must reproduce the original roots.

Each active height $n$ is a power of two with $n/4 \ge 2q+16$. With 24 queries the minimum height is 256. With 32 queries it is 512. For each main and auxiliary column $f$, the [prover](../../crates/zkhol-zk/src/stark/mask.rs) commits to

$$
\tilde f(X) = f(X) + (X^n-1)R(X), \qquad \deg R < n/4.
$$

The added term vanishes on the trace subgroup. LogUp uses the original rows. The extended domain has $4n$ points on a disjoint coset. The local opening point $z$ and the shared challenge $\zeta$ must each have degree four over the base field.

## Lookup totals

Number the active tables cyclically. For each edge $i$, sample a vector $E_i$ of four polynomials with $2q+16$ base field coefficients each. Let $g_i$ generate table $i$'s subgroup and let $l_i=g_i^{-1}$ denote its last point. Define

$$
B_i(X)=(E_i-E_{i-1})(g_i X), \qquad T_i=S_i+B_i(l_i).
$$

Here $S_i$ is the original LogUp sum. The prover packs the four coordinates into the extension basis to add them to $S_i$. The proof contains $T_i$. The offsets cancel because each edge occurs twice with opposite signs at one.

The global transcript binds all main and hiding roots before it samples $\zeta$ and the lookup challenges. The verifier checks that the evaluations $B_i(\zeta/g_i)$ sum to zero in each coordinate. It also checks the public lookup balance with the transmitted totals. At the local point $z$, the terminal AIR constraint uses $T_i-B_i(z)$. This constraint has weight one. The prover adds the polynomial

$$
\frac{B_i(l_i)-B_i(X)}{X-l_i}
$$

to the original quotient by synthetic division. Both sets of opening claims enter the table transcript before DEEP batching.

## Quotient and FRI

Rule segments have additional [boundary constraints](aggregation.md#commitments-and-coverage) at subgroup points. Their divided differences use the masked main columns and the public range. The prover adds these terms before it masks the quotient chunks.

The prover checks the original quotient degree bound of $3n$ and splits it into three chunks. For each coordinate it draws independent $A,C$ of degree below $n/4$ and commits to

$$
Q'_0=Q_0-X^n A,\qquad Q'_1=Q_1+A-X^n C,\qquad Q'_2=Q_2+C.
$$

Recombination with powers $1,X^n,X^{2n}$ gives the corrected quotient. Each chunk has degree below $5n/4$.

The [hiding commitment](../../crates/zkhol-zk/src/stark/hiding.rs) binds the four columns of $B_i$, the four coordinates of a fresh extension polynomial $W$ of degree below $5n/4$, and eight independent salt elements per row. The prover adds the following terms to the DEEP composition.

- Eight weighted divided differences bind the four columns of $B_i$ at both opening points.
- A nonzero transcript challenge multiplies $W$.

FRI folds the result to 16 points. The verifier checks the five final coefficients against the sampled folds. At each query the verifier authenticates all four row commitments and reconstructs the randomized DEEP value. The public profile omits the hiding commitment and folds to a constant on four points.

## Privacy argument and assumptions

The following argument describes the intended joint distribution for an honest prover. It assumes pseudorandom seed expansion, a programmable random oracle model for hashing and Fiat-Shamir, and the usual low-degree and polynomial identity checks. A concrete Poseidon2 implementation needs separate analysis.

1. At the queried coset positions and their successors the trace masks cover at most $2q$ base points. The two quartic openings require at most eight further base conditions. Interpolation of the independent masks gives uniform values at distinct points outside the subgroup. Repeated positions reuse the same value.
2. Each edge covers at most two sets of $q$ coset points, the two neighboring local points, the common quartic point and the point one. These need at most $2q+13$ base conditions. Its value at one stays uniform given the other evaluations. The transmitted totals are uniform subject to the public sum. For one table its total is already fixed by the public contribution.
3. At an exposed point the corrected AIR quotient follows from the masked current and successor rows, the transmitted total and the local mask. At a quartic point the base coordinate openings also determine evaluations at its conjugates. The two chunk masks randomize the remaining freedom of each three-way split subject to recombination.
4. The independent full-degree noise makes the composed polynomial uniform in the permitted degree space before query sampling. At a queried row the exposed noise value follows from that composition and the other exposed values. The prover salts the hiding leaves so that undisclosed leaves retain randomness even given the composition.
5. In the ideal model a simulator can sample the exposed masked values, apply these public relations, fold the randomized composition and program the authentication paths consistently with the roots. This outline omits concrete probability bounds and a reduction for the complete implementation.

The scope is the proof artifact from the whole-program prover. Protect the host, GPU, temporary storage and logs separately. The single-table API accepts caller-supplied challenges and exposes the table total. Use the whole-program API to hide individual totals.
