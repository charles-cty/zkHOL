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
| DefineType | `⊢ P w` yields `⊢ abs (rep a) = a` | earlier empty-hypothesis premise, public shape and dependency replay |
| AXIOM | `⊢ p` | exact public proposition and local acceptance policy |
| ComputeEval | `⊢ f n₁ … nₖ = r` | public program and numeric application, gate and arithmetic traces |

## Definition certificates

`crates/zkhol-ir/src/theory.rs` reconstructs types and constants in declaration order. It checks built-in signatures, type constructors and arities, type scheme specialization, sorts, application types and binder scopes. Definition records reference a proof step and a symbol. Constant equations are replayed through `HolKernel::rule_define_const` and the existing orthogonality/acyclicity checker. The checker is a bounded native algorithm, not a formalization of the whole overloading metatheory.

`(typedef theorem type abs rep nonempty)` introduces a fresh type and two distinct fresh constants. See `examples/typedef.holp`. The predicate must be closed, and the abstract type parameters correspond to its type variables. Replay checks the abstraction/representation shape and representation domain. The premise is a proof obligation, **not** an axiom supplied to replay. The only generated typedef theorem is the `abs (rep a)` equation, not the full set of Isabelle typedef lemmas.

The trusted source defines the accepted theory. Consult [TRUST_MODEL.md](TRUST_MODEL.md) before relying on an artifact. Regression fixtures: `crates/zkhol-zk/tests/{relations,semantics,theory}.rs` and `crates/zkhol-cli/tests/policy.rs`.
