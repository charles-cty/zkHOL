pub mod error;
#[cfg(feature = "frontend")]
pub mod frontend;
pub mod hyps;
pub mod kernel;
pub mod overload;
pub mod sorts;
pub mod terms;
pub mod types;

pub use error::HolError;
#[cfg(feature = "frontend")]
pub use frontend::{ScriptResult, execute_holp_script, import_holtrace};
pub use hyps::{HypOpKind, HypOpWitness, HypSetDag, HypSetId, HypSetKey};
pub use kernel::{HolKernel, ProofStep, RuleTag, ThmId};
pub use overload::OverloadingChecker;
pub use sorts::{ArityDecl, ClassId, SortAlgebra, SortId, SortWitness, SortWitnessKind, TConId};
pub use terms::{ConstId, SubstKind, SubstWitness, TermDag, TermId, TermKey};
pub use types::{
    TCON_BOOL, TCON_FUN, TCON_IND, TCON_LIST, TCON_NUM, TCON_PAIR, TypeDag, TypeId, TypeKey,
};

#[cfg(all(test, feature = "frontend"))]
mod tests {
    use super::*;
    use hashbrown::HashMap;
    use smallvec::SmallVec;

    #[test]
    fn free_variable_unions_keep_canonical_fingerprints() {
        let mut k = HolKernel::new();
        let ty = k.types.ty_bool;
        let [x, y, z] = ["x", "y", "z"].map(|name| k.terms.mk_fvar(name, ty));
        let mut eq = |a, b| k.terms.mk_eq(a, b, &mut k.types, &k.sorts).unwrap();
        let xy = eq(x, y);
        let yz = eq(y, z);
        let all = eq(xy, yz);
        let reverse = eq(yz, xy);
        let subset = eq(xy, all);
        let superset = eq(all, yz);
        let same = eq(all, all);
        let expected = k.terms.meta(all);
        assert_eq!(expected.free_vars.len(), 3);
        for term in [reverse, subset, superset, same] {
            let actual = k.terms.meta(term);
            assert_eq!(actual.free_vars, expected.free_vars);
            assert_eq!(actual.fv_fingerprint, expected.fv_fingerprint);
        }
    }

    #[test]
    fn test_alpha_equivalence_and_beta() {
        let mut k = HolKernel::new();
        let ty_num = k.types.ty_num;
        let x = k.terms.mk_fvar("x", ty_num);
        let y = k.terms.mk_fvar("y", ty_num);
        let xid = k.terms.intern_var_name("x");
        let yid = k.terms.intern_var_name("y");

        let lam_x = k.terms.mk_abs_var(xid, ty_num, x, &mut k.types);
        let lam_y = k.terms.mk_abs_var(yid, ty_num, y, &mut k.types);
        // Locally-nameless hash-consing makes alpha-equivalence O(1) TermId equality!
        assert_eq!(lam_x, lam_y);

        let zero = k.terms.mk_const(terms::CONST_NUM_ZERO, ty_num);
        let redex = k.terms.mk_comb(lam_x, zero, &k.types, &k.sorts).unwrap();
        let thm = k.rule_beta(redex).unwrap();
        let (lhs, rhs) = k.terms.dest_eq(k.get_thm(thm).concl).unwrap();
        assert_eq!(lhs, redex);
        assert_eq!(rhs, zero);
    }

    #[test]
    fn test_abs_free_var_side_condition() {
        let mut k = HolKernel::new();
        let b = k.types.ty_bool;
        let p = k.terms.mk_fvar("p", b);
        let pid = k.terms.intern_var_name("p");
        let assm = k.rule_assume(p).unwrap(); // p |- p
        let refl_p = k.rule_refl(p).unwrap(); // |- p = p
        let eq_p = k.rule_deduct_antisym(assm, assm).unwrap(); // |- p = p (empty hyps)
        assert!(k.rule_abs(pid, b, eq_p).is_ok());

        // Now force p into hyps: {p} |- p = p
        let t_const = k.terms.mk_const(terms::CONST_TRUE, b);
        let assm_t = k.rule_assume(t_const).unwrap();
        let _ = refl_p;
        // {p} |- p = p via trans on {p} |- p = t and {t} |- t = p? Simpler:
        // Use ded_antisym({p} |- p, {t} |- t) -> {p, t} wait: {p}\{t} U {t}\{p} = {p, t} |- p = t
        let pt = k.rule_deduct_antisym(assm, assm_t).unwrap();
        // p is free in hyps(pt), so ABS p must fail!
        let err = k.rule_abs(pid, b, pt).unwrap_err();
        assert!(matches!(err, HolError::FreeVarInHypotheses { .. }));
    }

    #[test]
    fn test_isabelle_typeclasses_and_sort_checked_inst_type() {
        let mut k = HolKernel::new();
        let c_semi = k.declare_class("semigroup", &[]);
        let c_monoid = k.declare_class("monoid", &[c_semi]);
        let s_monoid = k.sorts.intern_sort(&[c_monoid]);

        // num :: monoid, list :: (monoid) monoid; bool is NOT a monoid
        k.declare_arity(TCON_NUM, c_monoid, SmallVec::new());
        k.declare_arity(TCON_LIST, c_monoid, SmallVec::from_slice(&[s_monoid]));
        for tcon in [TCON_NUM, TCON_LIST] {
            let semi = k.sorts.lookup_arity(tcon, c_semi).unwrap().0;
            let monoid = k.sorts.lookup_arity(tcon, c_monoid).unwrap().0;
            assert!(semi < monoid, "arity indices follow stable class ID order");
        }

        let a_monoid = k.types.mk_tvar("A", s_monoid);
        let x = k.terms.mk_fvar("x", a_monoid);
        let thm = k.rule_refl(x).unwrap();

        let a_nid = k.types.intern_tvar_name("A");
        // Valid instantiation: A::monoid |-> num list
        let num_list = k.types.mk_list_ty(k.types.ty_num);
        let mut good_sub = HashMap::new();
        good_sub.insert((a_nid, s_monoid), num_list);
        assert!(k.rule_inst_type(&good_sub, thm).is_ok());
        assert!(!k.sorts.witnesses().is_empty());

        // Invalid instantiation: A::monoid |-> bool (bool does NOT inhabit monoid!)
        let mut bad_sub = HashMap::new();
        bad_sub.insert((a_nid, s_monoid), k.types.ty_bool);
        let err = k.rule_inst_type(&bad_sub, thm).unwrap_err();
        assert!(matches!(err, HolError::SortViolation { .. }));
    }

    #[test]
    fn test_arxiv_2002_10212_overloading_consistency() {
        let mut k = HolKernel::new();
        let a = k.types.mk_tvar("A", k.sorts.top_sort);
        let ty_bool = k.types.ty_bool;
        let ty_num = k.types.ty_num;

        // 1. Orthogonal overloading: `my_zero[num] = 0`, `my_zero[bool] = F` -> VALID
        let c_myzero = k.terms.declare_const("my_zero", a, true);
        let zero = k.terms.mk_const(terms::CONST_NUM_ZERO, ty_num);
        let fls = k.terms.mk_const(terms::CONST_FALSE, ty_bool);
        assert!(k.rule_define_const(c_myzero, ty_num, zero).is_ok());
        assert!(k.rule_define_const(c_myzero, ty_bool, fls).is_ok());

        // 2. Non-orthogonal overlapping def: `my_zero['A]` overlaps with `my_zero[num]` -> REJECTED!
        let c_other = k.terms.declare_const("helper", a, false);
        let h_a = k.terms.mk_const(c_other, a);
        let err = k.rule_define_const(c_myzero, a, h_a).unwrap_err();
        assert!(matches!(err, HolError::OverloadingNotOrthogonal { .. }));

        // 3. Direct cycle: `bad[bool] = ~bad[bool]` -> REJECTED!
        let c_bad = k.terms.declare_const("bad", ty_bool, true);
        let not_ty = k.types.mk_fun(ty_bool, ty_bool);
        let not_c = k.terms.mk_const(terms::CONST_NOT, not_ty);
        let bad_b = k.terms.mk_const(c_bad, ty_bool);
        let rhs_cycle = k.terms.mk_comb(not_c, bad_b, &k.types, &k.sorts).unwrap();
        let err = k.rule_define_const(c_bad, ty_bool, rhs_cycle).unwrap_err();
        assert!(matches!(err, HolError::OverloadingCycle { .. }));

        // 4. Kunčar & Popescu cross-type paradox (arXiv:2002.10212):
        //    `c['a list -> bool] = \xs. d['a -> bool] (@ (\x. T))`
        //    `d[bool -> bool]    = \b.  c[bool list -> bool] ...`
        //    Wait: simpler version with constant type `bool` indexed via `pair`:
        //    `pc['a list] = pd['a]` (using dummy projections / phantom polymorphic const)
        let a_list = k.types.mk_list_ty(a);
        let bool_list = k.types.mk_list_ty(ty_bool);
        let ty_pd_a = k.types.mk_fun(a, ty_bool);
        let ty_pc_alist = k.types.mk_fun(a_list, ty_bool);
        let ty_pc_blist = k.types.mk_fun(bool_list, ty_bool);
        let ty_pd_bool = k.types.mk_fun(ty_bool, ty_bool);
        let ty_b1 = k.types.mk_fun(ty_pd_a, ty_pc_alist);
        let ty_b2 = k.types.mk_fun(ty_pc_blist, ty_pd_bool);

        let c_pc = k.terms.declare_const("pc", ty_pd_a, true);
        let c_pd = k.terms.declare_const("pd", ty_pd_a, true);
        let c_bridge1 = k.terms.declare_const("b1", ty_b1, false);
        let c_bridge2 = k.terms.declare_const("b2", ty_b2, false);

        let b1_t = k.terms.mk_const(c_bridge1, ty_b1);
        let pd_a = k.terms.mk_const(c_pd, ty_pd_a);
        let rhs1 = k.terms.mk_comb(b1_t, pd_a, &k.types, &k.sorts).unwrap();
        assert!(k.rule_define_const(c_pc, ty_pc_alist, rhs1).is_ok());

        let b2_t = k.terms.mk_const(c_bridge2, ty_b2);
        let pc_blist = k.terms.mk_const(c_pc, ty_pc_blist);
        let rhs2 = k.terms.mk_comb(b2_t, pc_blist, &k.types, &k.sorts).unwrap();
        // Now defining pd[bool -> bool] closes the cross-type cycle via A := bool!
        let err = k.rule_define_const(c_pd, ty_pd_bool, rhs2).unwrap_err();
        assert!(matches!(err, HolError::OverloadingCycle { .. }));
    }

    #[test]
    fn test_holp_script() {
        let script = r#"
            (class semigroup)
            (class monoid semigroup)
            (arity num monoid ())
            (refl r0 (var x 'A::monoid))
            (inst_type r1 ((A monoid num)) r0)
            (export r1)
        "#;
        let mut k = HolKernel::new();
        let res = execute_holp_script(&mut k, script).unwrap();
        assert_eq!(res.exported_theorems.len(), 1);
    }
}
