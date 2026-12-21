# zkHOL Architecture Deep-Dive

## 1. Why a Typed Relational SSA Proof IR (Not a Stack/Register VM)?

General-purpose zkVMs emulate a fetch-decode-execute CPU loop with linear RAM, paying large per-instruction overheads for program counters, register files, memory read/write timestamps, and sequential trace dependencies.

Formal proofs in Higher-Order Logic (HOL4, HOL Light, Isabelle/HOL) are **pure immutable DAGs**:
- Types, terms, hypothesis sets, and theorems are write-once content-addressed nodes.
- Proof checking has no mutable global heap; checking step $k$ depends only on immutable ancestor IDs $< k$.

By compiling HOL+ directly into a **Typed Relational SSA Proof IR**:
1. Every node class lives in its own narrow, specialized **SoA relational table (chip)** (`TypeTable`, `TermTable`, `EqTable`, `HypSetTable`, `SortClassTable`, `SubstTable`, `ProofRuleTable`, `ComputeTable`, `ByteTable`).
2. Row validation inside every chip is **100% data-parallel** across rows.
3. Cross-table references across all **16 Lookup Buses** (`TypeDigest`, `FunType`, `TermDigest`, `TermStruct`, `EqTerm`, `HypDigest`, `HypOp`, `Theorem`, `SortCheck`, `SubstRel`, `ComputeBridge`, `PublicExport`, `PublicAxiom`, `Range8`, `HypStruct`, `ComputeCall`) are **algebraically bound in-row** via Haböck LogUp quotient columns ($q_j(x) \cdot d_j(\text{main}, \text{digs}) = m_j(\text{main})$ and $(1 - \text{gate}_j) \cdot q_j(x) = 0$) over $\mathbb{F}_{p^4}$.
4. Locally-nameless representation (de Bruijn indices for bound variables + hash-consing) reduces $\alpha$-equivalence to a single BabyBear equality constraint `id_1 == id_2`.
5. **ID-Independent Canonical Public AST Commitment ($H_\zeta$)**: After committing all main trace roots, Fiat-Shamir samples $\zeta \in \mathbb{F}_{p^4}$. `TypeTable`, `TermTable`, and `HypSetTable` enforce bottom-up Schwartz-Zippel polynomial AST hashing ($H_\zeta$) inside AIR, while the client verifier independently evaluates $H_\zeta$ on `PublicStatement`'s full `PublicHypSetAst` / `PublicTermAst` (for both exported theorems and every `AXIOM` used). Prover cannot spoof theorem text or hide undeclared axioms!

## 2. HOL+ & arXiv:2002.10212 Consistency

HOL+ combines the classic Q0 / HOL Light / HOL4 kernel with Isabelle/HOL's **typeclasses (sorts)** and **ad-hoc overloading**:
- **Hypotheses**: `HypStruct` exposes a nonempty set's head and tail. `HypOp` rows describe singleton construction, sorted union, removal, and typed `NotFv`. For `NotFv`, closing the tested variable must leave each head unchanged.
- **Substitution**: `SubstRel` recurses over application children and abstraction bodies. Opening and closing increment the binder depth under an abstraction. `ABS` checks both closed bodies. The kernel still checks the actual term/type instantiation maps and sort derivations; the structural AIR alone does not certify those maps.
- **Sorts & Arities**: Every type variable carries a canonical minimized `SortId`. `INST_TYPE` checks `ty :: sort` via `SortAlgebra` and emits explicit `SortWitness` nodes into `SortClassTable`.
- **Ad-hoc Overloading (`crates/zkhol-hol/src/overload.rs`)**:
  - **Orthogonality**: Robinson unification guarantees no two definitions of the same overloaded constant have unifiable LHS type instances.
  - **Substitutive Dependency Acyclicity**: Unification-driven DFS across constant and typedef dependencies rejects direct cycles (`c[bool] = ~c[bool]`), mutual cycles, and cross-type Kunčar–Popescu paradoxes (`c['a list] -> d['a]`, `d[bool] -> c[bool list]`), while permitting structurally descending recursion (`eq['a list] -> eq['a]`).

## 3. Verified Computation Coprocessor (`crates/zkhol-compute`)

Inspired by *"Fast, Verified Computation for HOL ITPs"* (`cv_compute`), ground equational computations (`fib`, `fact`, `gcd`, arithmetic, pair/list traversal) bypass millions of primitive `BETA`/`TRANS`/`MK_COMB` steps:
- Values embed into `CvVal = Num(u32) | Pair(CvId, CvId)`.
- The evaluator executes natively and emits low-degree ($\le 3$) witness rows (`Add`, monus `Sub` with borrow bit, `Mul`, `Div`/`Mod` with `a = q*b + r`, `Eq` with inverse witness `(a-b)*inv + out = 1`).
- `ProofRuleTable` consumes `ComputeBridge(trace_id, fn_id, lhs_term_id, rhs_term_id)` from the top-level `CallRet`. Internal `CallRet` and `CallSite` rows match via `ComputeCall(trace_id, call_id, fn_id, arg0, arg1, out)`. This checks the first two numeric arguments and result, not full program execution or the semantics of pair operations.
- `Range8` reads a fixed `ByteTable` of 0 through 255, with a global multiplicity histogram in the first segment when needed. A 30-bit decomposition checks all four bytes and four times the high byte. The range applies to selected outputs and comparison gaps; arithmetic equations are field equations, not general integer overflow proofs.

## 4. Lookup-Centric Multi-Table STARK & Recursive Aggregation (`crates/zkhol-zk`)

- **Field**: BabyBear $p = 2^{31} - 2^{27} + 1$ with 8-lane AVX2 and 16-lane AVX-512F Montgomery arithmetic and quartic extension $\mathbb{F}_{p^4} = \mathbb{F}_p[X]/(X^4 - 11)$.
- **Commitments**: Poseidon2 ($t = 16$, $d = 7$) Merkle trees over coset LDEs ($g_{\text{coset}} = 31$, blowup $4\times$).
- **DEEP-ALI + In-Row Bound LogUp + AST Hashing**:
  - Global Fiat-Shamir commits `PublicStatement` canonical ASTs and all segment main trace roots *before* deriving shared challenges $(\zeta, \alpha, \beta) \in \mathbb{F}_{p^4}^3$.
  - Every chip proves its main AIR constraints, bottom-up $H_\zeta$ AST hash recurrences, in-row LogUp slot quotient equations ($q_j \cdot d_j = m_j$, $(1 - \text{gate}_j) \cdot q_j = 0$), and LogUp running-sum transition/boundary AIR (`phi(1) = 0`, `phi(gx) - phi(x) = sum_j q_j(x)`, last-row `claimed_sum`) via degree-$< 3N$ quotient chunking (`Q_0 + X^N Q_1 + X^{2N} Q_2`) + DEEP composition + full FRI commit & query rounds.
- **Recursive Binary-Tree Aggregation**:
  - Large DAGs are partitioned into topological segments bounded by `MemoryBudget`.
  - Segment proofs are folded pairwise in a binary tree summing `segment_logup_sum` and compressing `segment_digest` via Poseidon2.
  - At the root, all internal cross-segment bus terms cancel, and the verifier independently computes `public_logup_sum(zeta, alpha, beta)` over the visible exported theorem & axiom ASTs and asserts `root_logup_sum + public_logup_sum == 0`.

### CPU kernel dispatch

- On x86-64 the runtime checks `avx512f` and `avx2` before entering ISA-specific functions. Small batches and other architectures use scalar code. No global target feature flags are needed. The in-register `PackedBabyBear` representation is Montgomery encoded; the column and proof formats remain canonical.
- Poseidon2 assigns one independent row, FRI value or pair of Merkle children to each lane. Scalar and packed paths share the round constants, S-box, and diffusion code. Parent levels write directly into the disjoint prefix of the tree.
- After bit reversal, NTT stages with half-width 1, 2 and 4 run in registers using shuffles and blends. Subsequent stages use slice butterflies. Inverse transforms use the same kernels with inverse twiddles and final scaling.
- The prover evaluates adjacent coset points together. `PackedExt4` uses four registers per batch. `g*x` advances by `blowup` rows, wrapping at the end of the domain. The prover and scalar verifier share generic AIR, AST and LogUp formulas. DEEP precomputes eta weights and opening sums, shares the main/aux dot product between numerators, and batch-inverts denominators in bounded tiles.

## 5. Adaptive 3-Tier Heterogeneous Execution

```
  Tier 0: NVIDIA GPU + VRAM (CUDA kernels in crates/zkhol-cuda)
          └─ Activated ONLY if cc >= 7.5 AND VRAM >= 6 GiB AND not denylisted
             (GT 1030 sm_61 / 2 GiB is automatically skipped)
                  │
                  ▼ (fallback / default on consumer CPU machines)
  Tier 1: CPU + RAM (AVX-512F / AVX2 / scalar + Rayon + 64B-aligned SoA)
                  │
                  ▼ (MemoryBudget SoftSpill >= 75% / HardSpill >= 100%)
  Tier 2: SSD Streaming (Non-Compute: CRC32-verified chunked column spill & tiled streaming)
```
