# ITP compatibility review

HOL+ uses a common proof DAG. A source system can supply an existing rule directly or a checked derivation from supported rules. The current live tests exercise [HOL Light](HOL_LIGHT.md). The HOL4 and Isabelle/HOL entries below describe a source interface review. Neither system has a native export test in this repository.

## HOL Light

The recorder covers the ten theorem inference operations in [fusion.ml](https://github.com/jrh13/hol-light/blob/fefc2bfafcacbd9784decf48ec56ddc003bb5da8/fusion.ml), both primitive declarations, both basic definitions and the three standard axioms. The trace binds both results of a type definition to one nonempty judgement. The live test checks the selected source conclusions and assumptions before proving them. Other theory extensions, custom axioms and arbitrary library sizes are outside this test.

## HOL4

The review uses [FinalThm](https://github.com/HOL-Theorem-Prover/HOL/blob/master/src/prekernel/FinalThm-sig.sml), [FinalTerm](https://github.com/HOL-Theorem-Prover/HOL/blob/master/src/prekernel/FinalTerm-sig.sml) and [FinalType](https://github.com/HOL-Theorem-Prover/HOL/blob/master/src/prekernel/FinalType-sig.sml).

| Source operation | Current coverage |
|---|---|
| `ASSUME`, `REFL`, `BETA_CONV`, `ABS`, `INST_TYPE` | Corresponding HOL+ rules exist. HOL4 side conditions and dependency tags require source tests. |
| `DISCH`, `MP` | No direct trace rule. Implication needs its source definition or checked introduction and elimination rules. `EQ_MP` consumes equality. |
| `SUBST` | Requires equality theorems and a term template. `INST` only replaces free variables. |
| `ALPHA`, `MK_COMB`, `AP_TERM`, `AP_THM`, `SYM`, `TRANS`, `EQ_MP`, `INST` | Alpha equivalence, congruence, equality and instantiation operations are available. Derived cases require proof steps. |
| `EQ_IMP_RULE`, quantifiers, conjunction, disjunction, negation, classical rules and generalized binders | Need source definitions and checked derivations. |
| `prim_type_definition`, `prim_specification`, `gen_prim_specification` | The two HOL+ abstraction equations do not directly supply HOL4's type definition judgement or general constant specification rules. |
| Theory identity, epochs, tags, disk dependencies and oracles | HOL+ has public declarations and explicit axioms. It lacks HOL4 theory loading and provenance records. |
| `compute` | The native CV evaluator needs a checked correspondence to HOL4's source equations and value encoding. |

## Isabelle/HOL

The review uses [Pure theorem operations](https://github.com/isabelle-prover/mirror-isabelle/blob/master/src/Pure/thm.ML), [proof terms](https://github.com/isabelle-prover/mirror-isabelle/blob/master/src/Pure/proofterm.ML), [HOL.thy](https://github.com/isabelle-prover/mirror-isabelle/blob/master/src/HOL/HOL.thy), [Typedef.thy](https://github.com/isabelle-prover/mirror-isabelle/blob/master/src/HOL/Typedef.thy) and [typedef.ML](https://github.com/isabelle-prover/mirror-isabelle/blob/master/src/HOL/Tools/typedef.ML).

| Source operation | Current coverage |
|---|---|
| HOL terms, equality, lambda abstraction and substitution | HOL+ supports the corresponding term structures. Pure uses a separate `prop` judgement and a `Trueprop` embedding of HOL booleans. |
| `implies_intr`, `implies_elim`, `forall_intr`, `forall_elim`, meta-equality and eta conversion | No native Pure replay. The atomization lemmas in HOL.thy establish specific correspondences that require proof dependencies. |
| Indexed schematic variables, generalization, instantiation, flex-flex constraints and contexts | HOL+ records typed free variables and simultaneous substitutions. It lacks the source context, schematic index and constraint operations. |
| Sorts, arities, overloading and `PClass` | HOL+ checks declared sorts and overload dependencies. Isabelle class relation proofs, arity proofs and class obligations need source replay. |
| Type definitions | The two equations cover an abstraction inverse and a predicate characterization. Isabelle packages membership and inverses in a locale with an inhabitation proof and named bindings. |
| `PThm`, `PAxm`, `Oracle`, proof abstractions and applications, `MinProof` | No native proof-body reader. Omitted proof bodies require reconstruction. Oracle results require an explicit trust decision. |
