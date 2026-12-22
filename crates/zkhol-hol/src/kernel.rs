use crate::error::HolError;
use crate::hyps::{HypSetDag, HypSetId};
use crate::overload::OverloadingChecker;
use crate::sorts::{ClassId, SortAlgebra, SortId, TConId};
use crate::terms::{ConstId, TermDag, TermId, TermKey};
use crate::types::{TypeDag, TypeId};
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use zkhol_store::NodeId;

pub type ThmId = NodeId;

/// Opcode tag for each HOL+ inference rule (directly corresponds to selectors in `ProofRuleChip`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum RuleTag {
    Refl = 1,
    Trans = 2,
    MkComb = 3,
    Abs = 4,
    Beta = 5,
    Assume = 6,
    EqMp = 7,
    DeductAntisym = 8,
    InstType = 9,
    Inst = 10,
    DefineConst = 11,
    DefineType = 12,
    Axiom = 13,
    ComputeEval = 14,
}

/// Immutable SSA proof derivation node inside the HOL+ proof DAG.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProofStep {
    pub id: ThmId,
    pub rule: RuleTag,
    pub hyps: HypSetId,
    pub concl: TermId,
    /// Premise theorem IDs (0 if unused).
    pub prem1: ThmId,
    pub prem2: ThmId,
    /// Rule-specific auxiliary SSA references (e.g., term ID, subst witness ID, compute trace ID).
    pub aux1: u32,
    pub aux2: u32,
    /// Human-readable label for axioms/definitions.
    pub label: Option<String>,
}

/// HOL+ logical kernel. See docs/ITP_COMPATIBILITY.md for source system coverage.
/// - HOL equality rules, typeclasses and arXiv:2002.10212 overloading
/// - Locally-nameless hash-consed Term & Type DAGs (alpha-equivalence = O(1) ID equality)
/// - Immutable SSA proof DAG ready for lowering to zkHOL Typed Relational SSA Proof IR
#[derive(Clone, Debug)]
pub struct HolKernel {
    pub sorts: SortAlgebra,
    pub types: TypeDag,
    pub terms: TermDag,
    pub hyps: HypSetDag,
    pub overloading: OverloadingChecker,
    steps: Vec<ProofStep>,
    axioms_used: Vec<(String, ThmId)>,
}

impl Default for HolKernel {
    fn default() -> Self {
        Self::new()
    }
}

impl HolKernel {
    pub fn new() -> Self {
        let sorts = SortAlgebra::new();
        let mut types = TypeDag::new();
        let terms = TermDag::new(&mut types, &sorts);
        let hyps = HypSetDag::new();
        Self {
            sorts,
            types,
            terms,
            hyps,
            overloading: OverloadingChecker::new(),
            steps: Vec::new(),
            axioms_used: Vec::new(),
        }
    }

    pub fn steps(&self) -> &[ProofStep] {
        &self.steps
    }

    pub fn get_thm(&self, id: ThmId) -> &ProofStep {
        &self.steps[id.index()]
    }

    pub fn axioms_used(&self) -> &[(String, ThmId)] {
        &self.axioms_used
    }

    fn push_step(
        &mut self,
        rule: RuleTag,
        hyps: HypSetId,
        concl: TermId,
        prem1: ThmId,
        prem2: ThmId,
        aux1: u32,
        aux2: u32,
        label: Option<String>,
    ) -> ThmId {
        let id = NodeId::new((self.steps.len() + 1) as u32);
        self.steps.push(ProofStep {
            id,
            rule,
            hyps,
            concl,
            prem1,
            prem2,
            aux1,
            aux2,
            label,
        });
        id
    }

    // -------------------------------------------------------------------------
    // Isabelle/HOL Typeclasses, Sorts & Arities
    // -------------------------------------------------------------------------

    pub fn declare_class(&mut self, name: &str, supers: &[ClassId]) -> ClassId {
        self.sorts.declare_class(name, supers)
    }

    pub fn add_subclass(&mut self, sub: ClassId, sup: ClassId) {
        self.sorts.add_subclass(sub, sup);
    }

    pub fn declare_arity(
        &mut self,
        tcon: TConId,
        class: ClassId,
        arg_sorts: SmallVec<[SortId; 2]>,
    ) {
        self.sorts.declare_arity(tcon, class, arg_sorts);
    }

    // -------------------------------------------------------------------------
    // Primitive HOL+ Inference Rules
    // -------------------------------------------------------------------------

    /// REFL: `|- t = t`
    pub fn rule_refl(&mut self, t: TermId) -> Result<ThmId, HolError> {
        let eq = self.terms.mk_eq(t, t, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::Refl,
            self.hyps.empty,
            eq,
            NodeId::NULL,
            NodeId::NULL,
            t.raw(),
            0,
            None,
        ))
    }

    /// TRANS: `G1 |- s = t`, `G2 |- t = u`  ==>  `G1 U G2 |- s = u`
    pub fn rule_trans(&mut self, thm1: ThmId, thm2: ThmId) -> Result<ThmId, HolError> {
        let (h1, c1) = {
            let s = self.get_thm(thm1);
            (s.hyps, s.concl)
        };
        let (h2, c2) = {
            let s = self.get_thm(thm2);
            (s.hyps, s.concl)
        };
        let (s, t1) = self.terms.dest_eq(c1).ok_or(HolError::NotAnEquality)?;
        let (t2, u) = self.terms.dest_eq(c2).ok_or(HolError::NotAnEquality)?;
        if t1 != t2 {
            return Err(HolError::TransMismatch);
        }
        let hyps = self.hyps.union(h1, h2);
        let concl = self.terms.mk_eq(s, u, &mut self.types, &self.sorts)?;
        Ok(self.push_step(RuleTag::Trans, hyps, concl, thm1, thm2, t1.raw(), 0, None))
    }

    /// MK_COMB: `G1 |- f = g`, `G2 |- x = y`  ==>  `G1 U G2 |- f x = g y`
    pub fn rule_mk_comb(&mut self, thm_f: ThmId, thm_x: ThmId) -> Result<ThmId, HolError> {
        let (h1, c1) = {
            let s = self.get_thm(thm_f);
            (s.hyps, s.concl)
        };
        let (h2, c2) = {
            let s = self.get_thm(thm_x);
            (s.hyps, s.concl)
        };
        let (f, g) = self.terms.dest_eq(c1).ok_or(HolError::NotAnEquality)?;
        let (x, y) = self.terms.dest_eq(c2).ok_or(HolError::NotAnEquality)?;
        let fx = self.terms.mk_comb(f, x, &self.types, &self.sorts)?;
        let gy = self.terms.mk_comb(g, y, &self.types, &self.sorts)?;
        let hyps = self.hyps.union(h1, h2);
        let concl = self.terms.mk_eq(fx, gy, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::MkComb,
            hyps,
            concl,
            thm_f,
            thm_x,
            fx.raw(),
            gy.raw(),
            None,
        ))
    }

    /// ABS: `G |- s = t` (with `x not in FV(G)`)  ==>  `G |- (\x. s) = (\x. t)`
    pub fn rule_abs(
        &mut self,
        var_name_id: u32,
        var_ty: TypeId,
        thm: ThmId,
    ) -> Result<ThmId, HolError> {
        let (h, c) = {
            let s = self.get_thm(thm);
            (s.hyps, s.concl)
        };
        let (lhs, rhs) = self.terms.dest_eq(c).ok_or(HolError::NotAnEquality)?;
        if !self.hyps.check_not_fv(h, var_name_id, var_ty, &self.terms) {
            return Err(HolError::FreeVarInHypotheses {
                var: self.terms.var_name(var_name_id).to_string(),
            });
        }
        // A successful NotFv step is witnessed by closing the head to itself.
        for head in self.hyps.to_vec(h) {
            let closed = self.terms.close_fvar(head, var_name_id, var_ty);
            debug_assert_eq!(closed, head);
        }
        let abs_l = self
            .terms
            .mk_abs_var(var_name_id, var_ty, lhs, &mut self.types);
        let abs_r = self
            .terms
            .mk_abs_var(var_name_id, var_ty, rhs, &mut self.types);
        let concl = self
            .terms
            .mk_eq(abs_l, abs_r, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::Abs,
            h,
            concl,
            thm,
            NodeId::NULL,
            var_name_id,
            var_ty.raw(),
            None,
        ))
    }

    /// BETA: `|- (\x. body) arg = body[arg / BVar(0)]`
    pub fn rule_beta(&mut self, redex: TermId) -> Result<ThmId, HolError> {
        let (body, arg) = match *self.terms.get(redex) {
            TermKey::Comb { func, arg, .. } => match *self.terms.get(func) {
                TermKey::Abs { body, .. } => (body, arg),
                _ => return Err(HolError::NotABetaRedex),
            },
            _ => return Err(HolError::NotABetaRedex),
        };
        let reduced = self.terms.open_bvar(body, arg);
        let subst_id = self
            .terms
            .subst_witnesses()
            .last()
            .map(|w| w.subst_id)
            .unwrap_or(0);
        let concl = self
            .terms
            .mk_eq(redex, reduced, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::Beta,
            self.hyps.empty,
            concl,
            NodeId::NULL,
            NodeId::NULL,
            redex.raw(),
            subst_id,
            None,
        ))
    }

    /// ASSUME: `{p} |- p` (requires `p : bool`)
    pub fn rule_assume(&mut self, p: TermId) -> Result<ThmId, HolError> {
        let pty = self.terms.type_of(p);
        if pty != self.types.ty_bool {
            return Err(HolError::NotBooleanTerm(
                self.types.format_type(pty, &self.sorts),
            ));
        }
        let h = self.hyps.singleton(p);
        Ok(self.push_step(
            RuleTag::Assume,
            h,
            p,
            NodeId::NULL,
            NodeId::NULL,
            p.raw(),
            0,
            None,
        ))
    }

    /// EQ_MP: `G1 |- p = q`, `G2 |- p`  ==>  `G1 U G2 |- q`
    pub fn rule_eq_mp(&mut self, eq_thm: ThmId, p_thm: ThmId) -> Result<ThmId, HolError> {
        let (h1, c1) = {
            let s = self.get_thm(eq_thm);
            (s.hyps, s.concl)
        };
        let (h2, p2) = {
            let s = self.get_thm(p_thm);
            (s.hyps, s.concl)
        };
        let (p1, q) = self.terms.dest_eq(c1).ok_or(HolError::NotAnEquality)?;
        if p1 != p2 {
            return Err(HolError::EqMpMismatch);
        }
        let hyps = self.hyps.union(h1, h2);
        Ok(self.push_step(
            RuleTag::EqMp,
            hyps,
            q,
            eq_thm,
            p_thm,
            p1.raw(),
            q.raw(),
            None,
        ))
    }

    /// DEDUCT_ANTISYM_RULE: `G1 |- p`, `G2 |- q`  ==>  `(G1 \ {q}) U (G2 \ {p}) |- p = q`
    pub fn rule_deduct_antisym(&mut self, thm1: ThmId, thm2: ThmId) -> Result<ThmId, HolError> {
        let (h1, p) = {
            let s = self.get_thm(thm1);
            (s.hyps, s.concl)
        };
        let (h2, q) = {
            let s = self.get_thm(thm2);
            (s.hyps, s.concl)
        };
        let h1_rem = self.hyps.remove(h1, q);
        let h2_rem = self.hyps.remove(h2, p);
        let hyps = self.hyps.union(h1_rem, h2_rem);
        let concl = self.terms.mk_eq(p, q, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::DeductAntisym,
            hyps,
            concl,
            thm1,
            thm2,
            h1_rem.raw(),
            h2_rem.raw(),
            None,
        ))
    }

    /// INST_TYPE: Type instantiation with Isabelle/HOL sort-constraint checking!
    pub fn rule_inst_type(
        &mut self,
        subst: &HashMap<(u32, SortId), TypeId>,
        thm: ThmId,
    ) -> Result<ThmId, HolError> {
        let (h, c) = {
            let s = self.get_thm(thm);
            (s.hyps, s.concl)
        };
        let h_terms = self.hyps.to_vec(h);
        let mut new_h_terms = Vec::with_capacity(h_terms.len());
        for ht in h_terms {
            let nt = self
                .terms
                .inst_type(ht, subst, &mut self.types, &mut self.sorts)?;
            new_h_terms.push(nt);
        }
        let new_h = self.hyps.image(&new_h_terms);
        let new_c = self
            .terms
            .inst_type(c, subst, &mut self.types, &mut self.sorts)?;
        let subst_id = self
            .terms
            .subst_witnesses()
            .last()
            .map(|w| w.subst_id)
            .unwrap_or(0);
        let sort_w_id = self.sorts.witnesses().last().map(|w| w.id).unwrap_or(0);
        Ok(self.push_step(
            RuleTag::InstType,
            new_h,
            new_c,
            thm,
            NodeId::NULL,
            subst_id,
            sort_w_id,
            None,
        ))
    }

    /// INST: Capture-avoiding simultaneous free-variable substitution!
    pub fn rule_inst(
        &mut self,
        subst: &HashMap<(u32, TypeId), TermId>,
        thm: ThmId,
    ) -> Result<ThmId, HolError> {
        for (&(_, vty), &rep) in subst {
            let rty = self.terms.type_of(rep);
            if rty != vty {
                return Err(HolError::TypeMismatch {
                    expected: self.types.format_type(vty, &self.sorts),
                    actual: self.types.format_type(rty, &self.sorts),
                });
            }
        }
        let (h, c) = {
            let s = self.get_thm(thm);
            (s.hyps, s.concl)
        };
        let h_terms = self.hyps.to_vec(h);
        let new_h_terms: Vec<TermId> = h_terms
            .into_iter()
            .map(|ht| self.terms.subst_term(ht, subst))
            .collect::<Vec<_>>();
        let new_h = self.hyps.image(&new_h_terms);
        let new_c = self.terms.subst_term(c, subst);
        let subst_id = self
            .terms
            .subst_witnesses()
            .last()
            .map(|w| w.subst_id)
            .unwrap_or(0);
        Ok(self.push_step(
            RuleTag::Inst,
            new_h,
            new_c,
            thm,
            NodeId::NULL,
            subst_id,
            0,
            None,
        ))
    }

    /// NEW_BASIC_DEFINITION / NEW_OVERLOADED_DEFINITION (enforces arXiv:2002.10212!):
    /// Checks:
    /// 1. `rhs` is closed (no free variables).
    /// 2. Every type variable in `rhs` occurs in `const_ty` (no hidden type variables!).
    /// 3. Overloading orthogonality & dependency acyclicity (arXiv:2002.10212).
    /// Emits `|- c[const_ty] = rhs`.
    pub fn rule_define_const(
        &mut self,
        const_id: ConstId,
        const_ty: TypeId,
        rhs: TermId,
    ) -> Result<ThmId, HolError> {
        let info = self.terms.const_info(const_id);
        if self.types.match_type(info.poly_ty, const_ty).is_none() {
            return Err(HolError::InvalidDefinition(
                "definition does not match its declared type scheme".into(),
            ));
        }
        if !info.is_overloaded
            && self
                .overloading
                .const_defs()
                .iter()
                .any(|d| d.const_id == const_id)
        {
            return Err(HolError::InvalidDefinition(
                "multiple definitions of a non-overloaded constant".into(),
            ));
        }
        let rhs_ty = self.terms.type_of(rhs);
        if rhs_ty != const_ty {
            return Err(HolError::TypeMismatch {
                expected: self.types.format_type(const_ty, &self.sorts),
                actual: self.types.format_type(rhs_ty, &self.sorts),
            });
        }
        if !self.terms.meta(rhs).free_vars.is_empty() {
            return Err(HolError::InvalidDefinition(
                "RHS contains free term variables".to_string(),
            ));
        }
        let mut lhs_tvars = HashSet::new();
        self.types.collect_tvars(const_ty, &mut lhs_tvars);
        let mut rhs_tvars = HashSet::new();
        self.terms.collect_tvars(rhs, &self.types, &mut rhs_tvars);
        for tv in &rhs_tvars {
            if !lhs_tvars.contains(tv) {
                return Err(HolError::InvalidDefinition(format!(
                    "RHS contains type variable '{}' not present on LHS",
                    self.types.tvar_name(tv.0)
                )));
            }
        }

        // arXiv:2002.10212 orthogonality & dependency acyclicity check!
        self.overloading.check_and_register_const_def(
            const_id,
            const_ty,
            rhs,
            &mut self.types,
            &self.terms,
            &self.sorts,
        )?;

        let c_term = self.terms.mk_const(const_id, const_ty);
        let concl = self
            .terms
            .mk_eq(c_term, rhs, &mut self.types, &self.sorts)?;
        let cname = self.terms.const_info(const_id).name.clone();
        Ok(self.push_step(
            RuleTag::DefineConst,
            self.hyps.empty,
            concl,
            NodeId::NULL,
            NodeId::NULL,
            const_id.0,
            const_ty.raw(),
            Some(cname),
        ))
    }

    /// NEW_BASIC_TYPE_DEFINITION: given `|- P witness` (empty hyps), defines type constructor `name`
    /// with `abs_name` and `rep_name` and checks typedef dependency acyclicity.
    pub fn rule_define_type(
        &mut self,
        name: &str,
        abs_name: &str,
        rep_name: &str,
        nonempty_thm: ThmId,
    ) -> Result<(TConId, ThmId), HolError> {
        let (h, c) = {
            let s = self.get_thm(nonempty_thm);
            (s.hyps, s.concl)
        };
        if h != self.hyps.empty {
            return Err(HolError::InvalidDefinition(
                "type definition witness theorem must have empty hypotheses".to_string(),
            ));
        }
        let (pred, _witness) = match *self.terms.get(c) {
            TermKey::Comb { func, arg, .. } => (func, arg),
            _ => {
                return Err(HolError::InvalidDefinition(
                    "type definition witness must have form `P witness`".to_string(),
                ));
            }
        };
        if self.types.lookup_tcon(name).is_some()
            || abs_name == rep_name
            || self.terms.lookup_const(abs_name).is_some()
            || self.terms.lookup_const(rep_name).is_some()
        {
            return Err(HolError::InvalidDefinition(
                "typedef must introduce fresh type, abstraction and representation symbols".into(),
            ));
        }
        if !self.terms.meta(pred).free_vars.is_empty() {
            return Err(HolError::InvalidDefinition(
                "typedef predicate must be closed".into(),
            ));
        }
        let pred_ty = self.terms.type_of(pred);
        let (rep_ty, cod) = self.types.dest_fun(pred_ty).ok_or_else(|| {
            HolError::NotAFunctionType(self.types.format_type(pred_ty, &self.sorts))
        })?;
        if cod != self.types.ty_bool {
            return Err(HolError::NotBooleanTerm(
                self.types.format_type(cod, &self.sorts),
            ));
        }

        let mut tvars = HashSet::new();
        self.terms.collect_tvars(pred, &self.types, &mut tvars);
        let mut sorted_tvars: Vec<(u32, SortId)> = tvars.into_iter().collect();
        // HOL Light orders type parameters by name, independent of interning order.
        sorted_tvars.sort_unstable_by_key(|&(name, sort)| (self.types.tvar_name(name), sort));

        let tcon = self.types.declare_tcon(name, sorted_tvars.len(), true);
        self.overloading.check_and_register_type_def(
            tcon,
            pred,
            &mut self.types,
            &self.terms,
            &self.sorts,
        )?;

        let mut tcon_args = SmallVec::new();
        for &(nid, sid) in &sorted_tvars {
            tcon_args.push(self.types.mk_tvar_id(nid, sid));
        }
        let abs_ty = self.types.mk_tcon(tcon, tcon_args)?;

        let abs_fn_ty = self.types.mk_fun(rep_ty, abs_ty);
        let rep_fn_ty = self.types.mk_fun(abs_ty, rep_ty);
        let abs_c = self.terms.declare_const(abs_name, abs_fn_ty, false);
        let rep_c = self.terms.declare_const(rep_name, rep_fn_ty, false);

        // Emit `|- abs (rep a) = a`
        let a_var = self.terms.mk_fvar("a", abs_ty);
        let rep_term = self.terms.mk_const(rep_c, rep_fn_ty);
        let abs_term = self.terms.mk_const(abs_c, abs_fn_ty);
        let rep_a = self
            .terms
            .mk_comb(rep_term, a_var, &self.types, &self.sorts)?;
        let abs_rep_a = self
            .terms
            .mk_comb(abs_term, rep_a, &self.types, &self.sorts)?;
        let concl = self
            .terms
            .mk_eq(abs_rep_a, a_var, &mut self.types, &self.sorts)?;

        let thm = self.push_step(
            RuleTag::DefineType,
            self.hyps.empty,
            concl,
            nonempty_thm,
            NodeId::NULL,
            tcon.0,
            abs_ty.raw(),
            Some(name.to_string()),
        );
        Ok((tcon, thm))
    }

    /// Define the type once and return both HOL Light type definition theorems.
    pub fn rule_define_type_pair(
        &mut self,
        name: &str,
        abs_name: &str,
        rep_name: &str,
        nonempty: ThmId,
    ) -> Result<(TConId, ThmId, ThmId), HolError> {
        let (tcon, first) = self.rule_define_type(name, abs_name, rep_name, nonempty)?;
        let concl =
            self.mk_rep_abs_equation(self.get_thm(first).concl, self.get_thm(nonempty).concl)?;
        let second = self.push_step(
            RuleTag::DefineType,
            self.hyps.empty,
            concl,
            nonempty,
            NodeId::NULL,
            tcon.0,
            self.get_thm(first).aux2,
            Some(name.to_string()),
        );
        Ok((tcon, first, second))
    }

    /// Build `P r = (rep (abs r) = r)` from the checked first equation and premise.
    pub fn mk_rep_abs_equation(
        &mut self,
        abs_rep: TermId,
        nonempty: TermId,
    ) -> Result<TermId, HolError> {
        let (lhs, _) = self.terms.dest_eq(abs_rep).ok_or(HolError::NotAnEquality)?;
        let comb = |tm| match *self.terms.get(tm) {
            TermKey::Comb { func, arg, .. } => Ok((func, arg)),
            _ => Err(HolError::InvalidDefinition(
                "expected an application".into(),
            )),
        };
        let (abs, rep_a) = comb(lhs)?;
        let (rep, _) = comb(rep_a)?;
        let (pred, witness) = comb(nonempty)?;
        let r = self.terms.mk_fvar("r", self.terms.type_of(witness));
        let pr = self.terms.mk_comb(pred, r, &self.types, &self.sorts)?;
        let abs_r = self.terms.mk_comb(abs, r, &self.types, &self.sorts)?;
        let rep_abs_r = self.terms.mk_comb(rep, abs_r, &self.types, &self.sorts)?;
        let fixed = self
            .terms
            .mk_eq(rep_abs_r, r, &mut self.types, &self.sorts)?;
        self.terms.mk_eq(pr, fixed, &mut self.types, &self.sorts)
    }

    /// AXIOM: introduces a named axiom (tracked explicitly in the public statement of the zkVM proof!).
    pub fn rule_axiom(&mut self, name: &str, prop: TermId) -> Result<ThmId, HolError> {
        let pty = self.terms.type_of(prop);
        if pty != self.types.ty_bool {
            return Err(HolError::NotBooleanTerm(
                self.types.format_type(pty, &self.sorts),
            ));
        }
        let id = self.push_step(
            RuleTag::Axiom,
            self.hyps.empty,
            prop,
            NodeId::NULL,
            NodeId::NULL,
            prop.raw(),
            0,
            Some(name.to_string()),
        );
        self.axioms_used.push((name.to_string(), id));
        Ok(id)
    }

    /// COMPUTE_EVAL: verified computation coprocessor bridge rule!
    /// Records `|- lhs = rhs` justified by `compute_trace_id` verified in `ComputeCoprocessorChip`.
    pub fn rule_compute_eval(
        &mut self,
        lhs: TermId,
        rhs: TermId,
        compute_trace_id: u32,
        fn_id: u32,
    ) -> Result<ThmId, HolError> {
        let concl = self.terms.mk_eq(lhs, rhs, &mut self.types, &self.sorts)?;
        Ok(self.push_step(
            RuleTag::ComputeEval,
            self.hyps.empty,
            concl,
            NodeId::NULL,
            NodeId::NULL,
            compute_trace_id,
            fn_id,
            Some(format!("cv_compute#{compute_trace_id}")),
        ))
    }

    pub fn format_thm(&self, id: ThmId) -> String {
        let step = self.get_thm(id);
        let h_terms = self.hyps.to_vec(step.hyps);
        let hs: Vec<String> = h_terms
            .iter()
            .map(|&t| self.terms.format_term(t, &self.types, &self.sorts))
            .collect();
        let concl_str = self.terms.format_term(step.concl, &self.types, &self.sorts);
        if hs.is_empty() {
            format!("|- {concl_str}")
        } else {
            format!("{} |- {concl_str}", hs.join(", "))
        }
    }
}
