# HOL+ judgements in transparent v5

A judgement is `Γ ⊢ p` where `p` and each member of Γ have type bool. Bound variables use de Bruijn indices. Free variables are keyed by name and type. A closed definition has no free term variables and all bound indices must be in scope. The following describes the implemented profile, not a mechanized soundness theorem or full HOL4/Isabelle interchange format.

| Rule | Intended judgement / condition | Check |
|---|---|---|
| REFL | `⊢ t = t` | equality decomposition, same sides, empty hypotheses |
| TRANS | `s=t`, `t=u` yield `s=u` | two premises, middle term and union |
| MK_COMB | `f=g`, `x=y` yield `f x = g y` | typed applications, both sides and union |
| ABS | abstract the same typed variable on both sides | `CloseFVar` twice and `NotFv` over the premise hypotheses |
| BETA | `⊢ (λx.b) a = b[a/0]` | redex structure, `OpenBVar`, binder depth |
| ASSUME | `{p} ⊢ p` | singleton formation |
| EQ_MP | `p=q`, `p` yield `q` | premise identities and union |
| DEDUCT_ANTISYM | `Γ ⊢ p`, `Δ ⊢ q` yield `(Γ−{q})∪(Δ−{p}) ⊢ p=q` | two removals, union and equality |
| INST | simultaneous typed free-variable replacement | one ordered map for conclusion and set image |
| INST_TYPE | simultaneous type substitution | type images including binders and sort obligations |
| DefineConst | `⊢ c[τ] = rhs` | public definition, signature, closure, no hidden type variables and overload replay |
| DefineType | `⊢ P w` yields `⊢ abs (rep a) = a` and optionally `⊢ P r = (rep (abs r) = r)` | earlier empty-hypothesis premise, public equations and dependency replay |
| AXIOM | `⊢ p` | exact public proposition and local acceptance policy |
| ComputeEval | `⊢ f n₁ … nₖ = r` | public program and numeric application, gate and arithmetic traces |

## Definition certificates

`crates/zkhol-ir/src/theory.rs` reconstructs types and constants in declaration order. It checks built-in signatures, type constructors and arities, type scheme specialization, sorts, application types and binder scopes. Definition records reference a proof step and a symbol. Constant equations are replayed through `HolKernel::rule_define_const` and the existing orthogonality/acyclicity checker. The checker is a bounded native algorithm, not a formalization of the whole overloading metatheory.

A type definition introduces a fresh type and two distinct fresh constants. The premise must prove `⊢ P w` with no hypotheses. The predicate must be closed. Its type variables determine the parameters of the new type.

Use `(typedef abs_rep rep_abs type abs rep nonempty)` in a [HOL+ script](../examples/typedef.holp). Omit `rep_abs` to generate only the first theorem. In [HOLTrace 1](../examples/hol_light_typedef.50), `A` defines the type and yields the first equation. `D` selects the second equation by type definition ID.

When both theorems are requested, two consecutive proof steps use the same type and nonempty judgement. Replay registers the type once and checks the second equation against the predicate and both functions from the first step.

The trusted source defines the accepted theory. Consult [TRUST_MODEL.md](TRUST_MODEL.md) before relying on an artifact. Regression fixtures: `crates/zkhol-zk/tests/{relations,semantics,theory}.rs` and `crates/zkhol-cli/tests/policy.rs`.
