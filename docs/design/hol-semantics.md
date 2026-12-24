# HOL+ semantics

A judgement is `Γ ⊢ p` where `p` and each member of Γ have type bool. Bound variables use de Bruijn indices. Free variables are keyed by name and type. A closed definition has no free term variables and all bound indices must be in scope.

## Inference rules

| Rule | Judgement or condition | Check |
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
| DefineType | `⊢ P w` yields `⊢ abs (rep a) = a` and optionally `⊢ P r = (rep (abs r) = r)` | prior premise with no hypotheses, public equations and dependency replay |
| AXIOM | `⊢ p` | exact public proposition and local acceptance policy |
| ComputeEval | `⊢ f n₁ … nₖ = r` | public program and numeric application, gate and arithmetic traces |

## Substitution and sorts

A hypothesis set contains each proposition once. Union and substitution preserve this property. For `ABS`, closing the selected free variable must leave every hypothesis unchanged. For `INST` and `INST_TYPE`, one substitution map applies to the conclusion and every hypothesis.

The public theory declares classes, the superclass relation, canonical sorts and effective constructor arities. Each type substitution must satisfy the sort of the variable it replaces. For example, the [monoid script](../../examples/typeclass_monoid.holp) declares that `num` belongs to `comm_monoid`, a subclass of `monoid`. The arity of `list` then permits `list num` where a monoid is required.

## Definition certificates

The [theory checker](../../crates/zkhol-ir/src/theory.rs) reconstructs types and constants in declaration order. It checks built-in signatures, constructor arities, type specializations, sorts, application types and binder scopes. Each definition record identifies its proof step and symbol.

### Constants and overloading

The verifier replays constant equations with `HolKernel::rule_define_const`. The [overloading checker](../../crates/zkhol-hol/src/overload.rs) applies two checks to overloaded definitions.

- **Orthogonality.** Two definitions of the same overloaded constant must have type instances that cannot unify.
- **Dependency cycles.** The checker follows constant and type dependencies under substitution. It rejects direct, mutual and cross-type cycles. It permits a structurally decreasing dependency such as `eq['a list] → eq['a]`.

### Types

A type definition introduces a fresh type and two distinct fresh constants. The premise must prove `⊢ P w` with no hypotheses. The predicate must be closed. Its type variables determine the parameters of the new type.

Use `(typedef abs_rep rep_abs type abs rep nonempty)` in a [HOL+ script](../../examples/typedef.holp). Omit `rep_abs` to generate only the first theorem. In [HOLTrace 1](../../examples/hol_light_typedef.50), `A` defines the type and yields the first equation. `D` selects the second equation by type definition ID.

When both theorems are requested, two consecutive proof steps use the same type and nonempty judgement. Replay registers the type once and checks the second equation against the predicate and both functions from the first step.
