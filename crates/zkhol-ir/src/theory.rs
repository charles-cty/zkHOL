//! Public theory certificate. Replay uses the HOL definition checker, not the
//! private proof DAG. A typedef's non-emptiness judgement is a separate AIR
//! obligation; it is never introduced as a trusted axiom during replay.
use crate::{
    BusId, PublicStatement, PublicTermAst as Term, PublicTypeAst as Ty, rlc_tuple,
    symbol_fingerprint,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use zkhol_field::Ext4;
#[cfg(feature = "lowering")]
use zkhol_hol::RuleTag;
use zkhol_hol::{ClassId, ConstId, HolKernel, SortId, TConId, TermId, TermKey, TypeId, TypeKey};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeDeclaration {
    pub name: String,
    pub arity: usize,
    pub defined: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstantDeclaration {
    pub name: String,
    pub scheme: Ty,
    pub overloaded: bool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Definition {
    pub step: u32,
    pub symbol: u32,
    pub equation: Term,
    /// Some(P witness) for a type definition, None for a constant definition.
    pub nonempty: Option<Term>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Theory {
    pub types: Vec<TypeDeclaration>,
    pub constants: Vec<ConstantDeclaration>,
    pub definitions: Vec<Definition>,
    /// Public specializations used by the transparent proof, indexed by symbol.
    pub instances: Vec<(u32, Ty)>,
}

impl Theory {
    #[cfg(feature = "lowering")]
    pub(crate) fn from_kernel(k: &HolKernel) -> Self {
        Self {
            types: k
                .types
                .declarations()
                .iter()
                .map(|d| TypeDeclaration {
                    name: d.name.clone(),
                    arity: d.arity,
                    defined: d.is_defined,
                })
                .collect(),
            constants: k
                .terms
                .declarations()
                .iter()
                .map(|d| ConstantDeclaration {
                    name: d.name.clone(),
                    scheme: Ty::from_kernel(k, d.poly_ty),
                    overloaded: d.is_overloaded,
                })
                .collect(),
            definitions: k
                .steps()
                .iter()
                .filter(|s| matches!(s.rule, RuleTag::DefineConst | RuleTag::DefineType))
                .map(|s| Definition {
                    step: s.id.raw(),
                    symbol: s.aux1,
                    equation: Term::from_kernel(k, s.concl),
                    nonempty: (s.rule == RuleTag::DefineType)
                        .then(|| Term::from_kernel(k, k.get_thm(s.prem1).concl)),
                })
                .collect(),
            instances: k
                .terms
                .dag
                .iter()
                .filter_map(|(_, key, _)| match *key {
                    TermKey::Const { const_id, ty } => Some((const_id.0, Ty::from_kernel(k, ty))),
                    _ => None,
                })
                .collect(),
        }
    }

    pub(crate) fn boundary(&self, zeta: Ext4, alpha: Ext4, beta: Ext4) -> Ext4 {
        let mut sum = Ext4::ZERO;
        for d in &self.definitions {
            let fields = [
                Ext4::from_u32(d.step),
                Ext4::from_u32(d.symbol),
                Ext4::from_u32(d.nonempty.is_some() as u32),
                d.equation.hash(zeta),
                d.nonempty.as_ref().map_or(Ext4::ZERO, |p| p.hash(zeta)),
            ];
            sum -= rlc_tuple(BusId::Definition, &fields, alpha, beta).inv();
        }
        for (id, ty) in &self.instances {
            if let Some(sig) = self.constants.get(*id as usize) {
                let (lo, hi) = symbol_fingerprint(&sig.name);
                sum -= rlc_tuple(
                    BusId::ConstantInstance,
                    &[Ext4::from_u32(*id), lo.into(), hi.into(), ty.hash(zeta)],
                    alpha,
                    beta,
                )
                .inv();
            }
        }
        sum
    }
}

struct Replay {
    k: HolKernel,
    sorts: HashMap<String, SortId>,
    primitives: usize,
    defined_types: HashSet<u32>,
    reserved: HashSet<u32>,
}

impl Replay {
    fn ty(&mut self, t: &Ty) -> Option<TypeId> {
        match t {
            Ty::TVar { name, sort } if !name.is_empty() => {
                Some(self.k.types.mk_tvar(name, *self.sorts.get(sort)?))
            }
            Ty::TVar { .. } => None,
            Ty::TCon { name, args } => {
                let con = self.k.types.lookup_tcon(name)?;
                let args = args.iter().map(|t| self.ty(t)).collect::<Option<_>>()?;
                self.k.types.mk_tcon(con, args).ok()
            }
        }
    }
    fn instance(&mut self, id: ConstId, ty: TypeId) -> Option<()> {
        let scheme = self.k.terms.declarations().get(id.0 as usize)?.poly_ty;
        let map = self.k.types.match_type(scheme, ty)?;
        for ((_, required), target) in map {
            self.k
                .types
                .check_sort(target, required, &mut self.k.sorts)
                .ok()?;
        }
        Some(())
    }
    fn term(&mut self, t: &Term, env: &mut Vec<TypeId>) -> Option<TermId> {
        let term = match t {
            Term::BVar { index, ty } => {
                let actual = self.ty(ty)?;
                if *env.iter().rev().nth(*index as usize)? != actual {
                    return None;
                }
                self.k.terms.mk_bvar(*index, actual)
            }
            Term::FVar { name, ty } => {
                let ty = self.ty(ty)?;
                self.k.terms.mk_fvar(name, ty)
            }
            Term::Const { name, ty } => {
                let id = self.k.terms.lookup_const(name)?;
                let ty = self.ty(ty)?;
                self.instance(id, ty)?;
                self.k.terms.mk_const(id, ty)
            }
            Term::Comb { func, arg, ty } => {
                let func = self.term(func, env)?;
                let arg = self.term(arg, env)?;
                let expected = self.ty(ty)?;
                let tm = self
                    .k
                    .terms
                    .mk_comb(func, arg, &self.k.types, &self.k.sorts)
                    .ok()?;
                if self.k.terms.type_of(tm) != expected {
                    return None;
                }
                tm
            }
            Term::Abs {
                binder_ty,
                body,
                ty,
            } => {
                let b = self.ty(binder_ty)?;
                env.push(b);
                let body = self.term(body, env)?;
                env.pop();
                let expected = self.ty(ty)?;
                let tm = self.k.terms.mk_abs_raw(b, body, &mut self.k.types);
                if self.k.terms.type_of(tm) != expected {
                    return None;
                }
                tm
            }
        };
        Some(term)
    }
    fn proposition(&mut self, t: &Term) -> Option<TermId> {
        let tm = self.term(t, &mut vec![])?;
        (self.k.terms.type_of(tm) == self.k.types.ty_bool).then_some(tm)
    }
    fn reserve(&mut self, id: ConstId) -> Option<()> {
        let sig = self.k.terms.declarations().get(id.0 as usize)?;
        if (id.0 as usize) < self.primitives
            || sig.is_overloaded
            || !self.reserved.insert(id.0)
            || self
                .k
                .overloading
                .const_defs()
                .iter()
                .any(|d| d.const_id == id)
        {
            return None;
        }
        Some(())
    }
    fn definition(&mut self, d: &Definition, rep_abs: Option<&Term>) -> Option<()> {
        let eq = self.proposition(&d.equation)?;
        let (lhs, rhs) = self.k.terms.dest_eq(eq)?;
        let Some(nonempty) = &d.nonempty else {
            let TermKey::Const { const_id, ty } = *self.k.terms.get(lhs) else {
                return None;
            };
            if const_id.0 != d.symbol
                || (const_id.0 as usize) < self.primitives
                || self.reserved.contains(&const_id.0)
            {
                return None;
            }
            self.k.rule_define_const(const_id, ty, rhs).ok()?;
            return Some(());
        };
        let premise = self.proposition(nonempty)?;
        let TermKey::Comb {
            func: pred,
            arg: witness,
            ..
        } = *self.k.terms.get(premise)
        else {
            return None;
        };
        if !self.k.terms.meta(pred).free_vars.is_empty() {
            return None;
        }
        let TermKey::FVar {
            ty: abstract_ty, ..
        } = *self.k.terms.get(rhs)
        else {
            return None;
        };
        let TypeKey::TCon { con_id, args } = self.k.types.get(abstract_ty).clone() else {
            return None;
        };
        if con_id.0 != d.symbol
            || !self.k.types.tcon_info(con_id).is_defined
            || !self.defined_types.insert(d.symbol)
        {
            return None;
        }
        let mut vars = Default::default();
        self.k.terms.collect_tvars(pred, &self.k.types, &mut vars);
        for arg in args {
            let TypeKey::TVar { name_id, sort_id } = *self.k.types.get(arg) else {
                return None;
            };
            if !vars.remove(&(name_id, sort_id)) {
                return None;
            }
        }
        if !vars.is_empty() {
            return None;
        }
        // Exactly abs (rep a) = a, with rep landing in the predicate domain.
        let TermKey::Comb {
            func: abs,
            arg: rep_a,
            ..
        } = *self.k.terms.get(lhs)
        else {
            return None;
        };
        let TermKey::Comb { func: rep, arg, .. } = *self.k.terms.get(rep_a) else {
            return None;
        };
        if arg != rhs || self.k.terms.type_of(rep_a) != self.k.terms.type_of(witness) {
            return None;
        }
        for tm in [abs, rep] {
            let TermKey::Const { const_id, ty } = *self.k.terms.get(tm) else {
                return None;
            };
            self.reserve(const_id)?;
            if self.k.terms.const_info(const_id).poly_ty != ty {
                return None;
            }
        }
        if let Some(second) = rep_abs {
            let expected = self.k.mk_rep_abs_equation(eq, premise).ok()?;
            if self.proposition(second)? != expected {
                return None;
            }
        }
        self.k
            .overloading
            .check_and_register_type_def(
                con_id,
                pred,
                &mut self.k.types,
                &self.k.terms,
                &self.k.sorts,
            )
            .ok()?;
        Some(())
    }
}

impl PublicStatement {
    /// Validate public syntax, declaration signatures and ordered definition
    /// certificates. Approval of this particular theory remains caller policy.
    pub fn validate(&self) -> bool {
        self.total_proof_steps < (1 << 26)
            && matches!(self.table_domains[crate::ChipKind::ByteTable as usize], 0 | 256)
            && self.table_domains.iter().all(|&n| {
                n == 0 || ((8..=Self::MAX_TABLE_ROWS).contains(&n) && n.is_power_of_two())
            })
            && self.table_domains[crate::ChipKind::ProofRuleTable as usize] == self.rule_domain()
            && self
                .semantics
                .validate(self.total_compute_steps, &self.theory)
            && self.replay().is_some()
    }
    fn replay(&self) -> Option<()> {
        let mut k = HolKernel::new();
        let sig = &self.theory;
        let sem = &self.semantics;
        let primitives = k.terms.declarations().len();
        if sig.types.len() < k.types.declarations().len() || sig.constants.len() < primitives {
            return None;
        }
        for (i, t) in sig.types.iter().enumerate() {
            if t.name.is_empty() || t.name.contains('\0') {
                return None;
            }
            let id = k.types.declare_tcon(&t.name, t.arity, t.defined);
            let info = k.types.tcon_info(id);
            if id.0 as usize != i || info.arity != t.arity || info.is_defined != t.defined {
                return None;
            }
        }
        for name in &sem.classes {
            k.declare_class(name, &[]);
        }
        for (i, supers) in sem.supers.iter().enumerate() {
            for &sup in supers {
                k.add_subclass(ClassId(i as u32), ClassId(sup));
            }
        }
        let mut sorts = HashMap::new();
        for (i, classes) in sem.sorts.iter().enumerate() {
            let cs: Vec<_> = classes.iter().copied().map(ClassId).collect();
            let id = k.sorts.intern_sort(&cs);
            if id.index() != i || k.sorts.sort_classes(id) != cs {
                return None;
            }
            sorts.insert(crate::ast_hash::canonical_sort_key(&k, id), id);
        }
        for (con, name, class, req) in &sem.arities {
            let t = sig.types.get(*con as usize)?;
            if t.name != *name || t.arity != req.len() {
                return None;
            }
            k.declare_arity(
                TConId(*con),
                ClassId(*class),
                req.iter().copied().map(SortId::new).collect(),
            );
        }
        let mut replay = Replay {
            k,
            sorts,
            primitives,
            defined_types: HashSet::new(),
            reserved: HashSet::new(),
        };
        for (i, c) in sig.constants.iter().enumerate() {
            if c.name.is_empty() || c.name.contains('\0') {
                return None;
            }
            let ty = replay.ty(&c.scheme)?;
            let id = replay.k.terms.declare_const(&c.name, ty, c.overloaded);
            let info = replay.k.terms.const_info(id);
            if id.0 as usize != i || info.poly_ty != ty || info.is_overloaded != c.overloaded {
                return None;
            }
        }
        for (symbol, ty) in &sig.instances {
            let ty = replay.ty(ty)?;
            replay.instance(ConstId(*symbol), ty)?;
        }
        let mut prev = 0;
        let mut definitions = sig.definitions.iter().peekable();
        while let Some(def) = definitions.next() {
            if def.step <= prev || def.step as usize > self.total_proof_steps {
                return None;
            }
            prev = def.step;
            // A second equation shares the first declaration and nonempty judgement.
            let second = definitions.next_if(|next| {
                def.nonempty.is_some() && next.nonempty.is_some() && next.symbol == def.symbol
            });
            if let Some(next) = second {
                if next.step != def.step + 1
                    || next.step as usize > self.total_proof_steps
                    || next.nonempty != def.nonempty
                {
                    return None;
                }
                prev = next.step;
            }
            replay.definition(def, second.map(|d| &d.equation))?;
        }
        if replay.defined_types.len() != sig.types.iter().filter(|d| d.defined).count() {
            return None;
        }
        for call in &sem.calls {
            replay.proposition(&call.conclusion()?)?;
        }
        for ax in &self.axioms_used {
            replay.proposition(&ax.prop_ast)?;
        }
        for th in &self.exported_theorems {
            replay.proposition(&th.concl_ast)?;
            for h in &th.hyps_ast.hyps {
                replay.proposition(h)?;
            }
        }
        Some(())
    }
}
