use crate::error::HolError;
use crate::sorts::{ClassId, SortAlgebra, SortId, SortWitnessKind, TConId};
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use zkhol_store::{HashConsDag, NodeId};

pub type TypeId = NodeId;

/// Hash-consed HOL+ type node.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeKey {
    /// Type variable `'a :: sort` (Isabelle/HOL sort-annotated type variable).
    TVar { name_id: u32, sort_id: SortId },
    /// Type constructor application `('a, 'b) tcon`.
    TCon {
        con_id: TConId,
        args: SmallVec<[TypeId; 2]>,
    },
}

/// Built-in type constructor IDs.
pub const TCON_BOOL: TConId = TConId(0);
pub const TCON_FUN: TConId = TConId(1);
pub const TCON_IND: TConId = TConId(2);
pub const TCON_NUM: TConId = TConId(3);
pub const TCON_PAIR: TConId = TConId(4);
pub const TCON_LIST: TConId = TConId(5);

#[derive(Clone, Debug)]
pub struct TConInfo {
    pub name: String,
    pub arity: usize,
    pub is_defined: bool,
}

/// Hash-consed Type DAG + symbol interner for type names and type constructors.
#[derive(Clone, Debug)]
pub struct TypeDag {
    pub dag: HashConsDag<TypeKey>,
    tcons: Vec<TConInfo>,
    tcon_by_name: HashMap<String, TConId>,
    tvar_names: Vec<String>,
    tvar_by_name: HashMap<String, u32>,
    pub ty_bool: TypeId,
    pub ty_ind: TypeId,
    pub ty_num: TypeId,
}

impl Default for TypeDag {
    fn default() -> Self {
        Self::new()
    }
}

impl TypeDag {
    pub fn new() -> Self {
        let mut dag = HashConsDag::new();
        let mut tcons = Vec::new();
        let mut tcon_by_name = HashMap::new();

        let builtins = [
            ("bool", 0usize),
            ("fun", 2),
            ("ind", 0),
            ("num", 0),
            ("pair", 2),
            ("list", 1),
        ];
        for (idx, &(name, arity)) in builtins.iter().enumerate() {
            tcons.push(TConInfo {
                name: name.to_string(),
                arity,
                is_defined: false,
            });
            tcon_by_name.insert(name.to_string(), TConId(idx as u32));
        }

        let ty_bool = dag.intern(TypeKey::TCon {
            con_id: TCON_BOOL,
            args: SmallVec::new(),
        });
        let ty_ind = dag.intern(TypeKey::TCon {
            con_id: TCON_IND,
            args: SmallVec::new(),
        });
        let ty_num = dag.intern(TypeKey::TCon {
            con_id: TCON_NUM,
            args: SmallVec::new(),
        });

        Self {
            dag,
            tcons,
            tcon_by_name,
            tvar_names: Vec::new(),
            tvar_by_name: HashMap::new(),
            ty_bool,
            ty_ind,
            ty_num,
        }
    }

    pub fn declare_tcon(&mut self, name: &str, arity: usize, is_defined: bool) -> TConId {
        if let Some(&id) = self.tcon_by_name.get(name) {
            return id;
        }
        let id = TConId(self.tcons.len() as u32);
        self.tcons.push(TConInfo {
            name: name.to_string(),
            arity,
            is_defined,
        });
        self.tcon_by_name.insert(name.to_string(), id);
        id
    }

    pub fn lookup_tcon(&self, name: &str) -> Option<TConId> {
        self.tcon_by_name.get(name).copied()
    }

    pub fn declarations(&self) -> &[TConInfo] {
        &self.tcons
    }

    pub fn tcon_info(&self, id: TConId) -> &TConInfo {
        &self.tcons[id.0 as usize]
    }

    pub fn intern_tvar_name(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.tvar_by_name.get(name) {
            return id;
        }
        let id = self.tvar_names.len() as u32;
        self.tvar_names.push(name.to_string());
        self.tvar_by_name.insert(name.to_string(), id);
        id
    }

    pub fn tvar_name(&self, name_id: u32) -> &str {
        &self.tvar_names[name_id as usize]
    }

    pub fn mk_tvar(&mut self, name: &str, sort_id: SortId) -> TypeId {
        let name_id = self.intern_tvar_name(name);
        self.dag.intern(TypeKey::TVar { name_id, sort_id })
    }

    pub fn mk_tvar_id(&mut self, name_id: u32, sort_id: SortId) -> TypeId {
        self.dag.intern(TypeKey::TVar { name_id, sort_id })
    }

    pub fn mk_tcon(&mut self, con_id: TConId, args: SmallVec<[TypeId; 2]>) -> Result<TypeId, HolError> {
        let info = &self.tcons[con_id.0 as usize];
        if info.arity != args.len() {
            return Err(HolError::ArityMismatch {
                name: info.name.clone(),
                expected: info.arity,
                actual: args.len(),
            });
        }
        Ok(self.dag.intern(TypeKey::TCon { con_id, args }))
    }

    pub fn mk_fun(&mut self, dom: TypeId, cod: TypeId) -> TypeId {
        let mut args = SmallVec::new();
        args.push(dom);
        args.push(cod);
        self.dag.intern(TypeKey::TCon {
            con_id: TCON_FUN,
            args,
        })
    }

    pub fn mk_pair_ty(&mut self, a: TypeId, b: TypeId) -> TypeId {
        let mut args = SmallVec::new();
        args.push(a);
        args.push(b);
        self.dag.intern(TypeKey::TCon {
            con_id: TCON_PAIR,
            args,
        })
    }

    pub fn mk_list_ty(&mut self, elem: TypeId) -> TypeId {
        let mut args = SmallVec::new();
        args.push(elem);
        self.dag.intern(TypeKey::TCon {
            con_id: TCON_LIST,
            args,
        })
    }

    pub fn dest_fun(&self, ty: TypeId) -> Option<(TypeId, TypeId)> {
        match self.dag.get(ty) {
            TypeKey::TCon { con_id, args } if *con_id == TCON_FUN && args.len() == 2 => {
                Some((args[0], args[1]))
            }
            _ => None,
        }
    }

    pub fn get(&self, id: TypeId) -> &TypeKey {
        self.dag.get(id)
    }

    /// Collect all type variables `(name_id, sort_id)` occurring in `ty`.
    pub fn collect_tvars(&self, ty: TypeId, out: &mut HashSet<(u32, SortId)>) {
        match self.dag.get(ty) {
            TypeKey::TVar { name_id, sort_id } => {
                out.insert((*name_id, *sort_id));
            }
            TypeKey::TCon { args, .. } => {
                for &a in args {
                    self.collect_tvars(a, out);
                }
            }
        }
    }

    /// Collect all defined type constructors appearing in `ty`.
    pub fn collect_defined_tcons(&self, ty: TypeId, out: &mut HashSet<TConId>) {
        if let TypeKey::TCon { con_id, args } = self.dag.get(ty) {
            if self.tcons[con_id.0 as usize].is_defined {
                out.insert(*con_id);
            }
            for &a in args {
                self.collect_defined_tcons(a, out);
            }
        }
    }

    /// Check `ty :: sort` against `SortAlgebra`, emitting `SortWitness` rows on success.
    pub fn check_sort(
        &self,
        ty: TypeId,
        sort: SortId,
        sorts: &mut SortAlgebra,
    ) -> Result<u32, HolError> {
        if sort == sorts.top_sort {
            return Ok(sorts.record_witness(ty, sort, SortWitnessKind::TopSort));
        }

        let classes: SmallVec<[ClassId; 4]> = sorts.sort_classes(sort).iter().copied().collect();
        match self.dag.get(ty).clone() {
            TypeKey::TVar { sort_id: var_sort, .. } => {
                if sorts.is_subsort(var_sort, sort) {
                    Ok(sorts.record_witness(ty, sort, SortWitnessKind::TVarSubsort { var_sort }))
                } else {
                    Err(HolError::SortViolation {
                        ty: self.format_type(ty, sorts),
                        sort: sorts.format_sort(sort),
                    })
                }
            }
            TypeKey::TCon { con_id, args } => {
                let mut sub_witnesses = SmallVec::new();
                for class in classes {
                    let (arity_idx, arg_sorts) = match sorts.lookup_arity(con_id, class) {
                        Some((idx, decl)) => (idx, decl.arg_sorts.clone()),
                        None => {
                            return Err(HolError::SortViolation {
                                ty: self.format_type(ty, sorts),
                                sort: sorts.format_sort(sort),
                            });
                        }
                    };
                    if arg_sorts.len() != args.len() {
                        return Err(HolError::SortViolation {
                            ty: self.format_type(ty, sorts),
                            sort: sorts.format_sort(sort),
                        });
                    }
                    for (&arg_ty, &req_sort) in args.iter().zip(arg_sorts.iter()) {
                        self.check_sort(arg_ty, req_sort, sorts)?;
                    }
                    let single_sort = sorts.intern_sort(&[class]);
                    let w = sorts.record_witness(
                        ty,
                        single_sort,
                        SortWitnessKind::TConArity {
                            tcon: con_id,
                            class,
                            arity_idx,
                        },
                    );
                    sub_witnesses.push(w);
                }
                if sub_witnesses.len() == 1 {
                    Ok(sub_witnesses[0])
                } else {
                    Ok(sorts.record_witness(ty, sort, SortWitnessKind::SortConj { sub_witnesses }))
                }
            }
        }
    }

    /// Apply a type substitution `(name_id, sort_id) -> TypeId`, verifying sort constraints!
    pub fn inst_type(
        &mut self,
        ty: TypeId,
        subst: &HashMap<(u32, SortId), TypeId>,
        sorts: &mut SortAlgebra,
    ) -> Result<TypeId, HolError> {
        if subst.is_empty() {
            return Ok(ty);
        }
        // Validate all sort constraints in subst up front
        for (&(_, req_sort), &target_ty) in subst {
            self.check_sort(target_ty, req_sort, sorts)?;
        }
        Ok(self.inst_type_unchecked(ty, subst))
    }

    pub fn inst_type_unchecked(
        &mut self,
        ty: TypeId,
        subst: &HashMap<(u32, SortId), TypeId>,
    ) -> TypeId {
        match self.dag.get(ty).clone() {
            TypeKey::TVar { name_id, sort_id } => {
                if let Some(&rep) = subst.get(&(name_id, sort_id)) {
                    rep
                } else {
                    ty
                }
            }
            TypeKey::TCon { con_id, args } => {
                let mut changed = false;
                let mut new_args = SmallVec::with_capacity(args.len());
                for &a in &args {
                    let na = self.inst_type_unchecked(a, subst);
                    if na != a {
                        changed = true;
                    }
                    new_args.push(na);
                }
                if !changed {
                    ty
                } else {
                    self.dag.intern(TypeKey::TCon {
                        con_id,
                        args: new_args,
                    })
                }
            }
        }
    }

    /// Rename all type variables in `ty` with a fresh suffix (for clean unification).
    pub fn freshen_tvars(&mut self, ty: TypeId, suffix: &str) -> TypeId {
        let mut vars = HashSet::new();
        self.collect_tvars(ty, &mut vars);
        let mut subst = HashMap::new();
        for (name_id, sort_id) in vars {
            let fresh_name = format!("{}_{}", self.tvar_name(name_id), suffix);
            let fresh_ty = self.mk_tvar(&fresh_name, sort_id);
            subst.insert((name_id, sort_id), fresh_ty);
        }
        self.inst_type_unchecked(ty, &subst)
    }

    /// First-order Robinson unification of two types (ignoring sort restrictions for conservative
    /// orthogonality checking as in arXiv:2002.10212). Returns MGU if unifiable, None otherwise.
    pub fn unify_types(&self, t1: TypeId, t2: TypeId) -> Option<HashMap<(u32, SortId), TypeId>> {
        let mut subst: HashMap<(u32, SortId), TypeId> = HashMap::new();
        let mut stack = vec![(t1, t2)];

        while let Some((a, b)) = stack.pop() {
            let a = self.resolve_in_subst(a, &subst);
            let b = self.resolve_in_subst(b, &subst);
            if a == b {
                continue;
            }
            match (self.dag.get(a), self.dag.get(b)) {
                (TypeKey::TVar { name_id, sort_id }, _) => {
                    if self.occurs_in((*name_id, *sort_id), b, &subst) {
                        return None;
                    }
                    subst.insert((*name_id, *sort_id), b);
                }
                (_, TypeKey::TVar { name_id, sort_id }) => {
                    if self.occurs_in((*name_id, *sort_id), a, &subst) {
                        return None;
                    }
                    subst.insert((*name_id, *sort_id), a);
                }
                (
                    TypeKey::TCon {
                        con_id: c1,
                        args: a1,
                    },
                    TypeKey::TCon {
                        con_id: c2,
                        args: a2,
                    },
                ) => {
                    if c1 != c2 || a1.len() != a2.len() {
                        return None;
                    }
                    for (&x, &y) in a1.iter().zip(a2.iter()) {
                        stack.push((x, y));
                    }
                }
            }
        }
        Some(subst)
    }

    /// One-way matching: find substitution `theta` such that `theta(pattern) == target`.
    pub fn match_type(&self, pattern: TypeId, target: TypeId) -> Option<HashMap<(u32, SortId), TypeId>> {
        let mut subst: HashMap<(u32, SortId), TypeId> = HashMap::new();
        let mut stack = vec![(pattern, target)];
        while let Some((p, t)) = stack.pop() {
            match (self.dag.get(p), self.dag.get(t)) {
                (TypeKey::TVar { name_id, sort_id }, _) => {
                    let key = (*name_id, *sort_id);
                    if let Some(&prev) = subst.get(&key) {
                        if prev != t {
                            return None;
                        }
                    } else {
                        subst.insert(key, t);
                    }
                }
                (
                    TypeKey::TCon {
                        con_id: c1,
                        args: a1,
                    },
                    TypeKey::TCon {
                        con_id: c2,
                        args: a2,
                    },
                ) => {
                    if c1 != c2 || a1.len() != a2.len() {
                        return None;
                    }
                    for (&x, &y) in a1.iter().zip(a2.iter()) {
                        stack.push((x, y));
                    }
                }
                _ => return None,
            }
        }
        Some(subst)
    }

    fn resolve_in_subst(&self, mut ty: TypeId, subst: &HashMap<(u32, SortId), TypeId>) -> TypeId {
        loop {
            match self.dag.get(ty) {
                TypeKey::TVar { name_id, sort_id } => {
                    if let Some(&next) = subst.get(&(*name_id, *sort_id)) {
                        ty = next;
                    } else {
                        return ty;
                    }
                }
                _ => return ty,
            }
        }
    }

    fn occurs_in(
        &self,
        var: (u32, SortId),
        ty: TypeId,
        subst: &HashMap<(u32, SortId), TypeId>,
    ) -> bool {
        let ty = self.resolve_in_subst(ty, subst);
        match self.dag.get(ty) {
            TypeKey::TVar { name_id, sort_id } => (*name_id, *sort_id) == var,
            TypeKey::TCon { args, .. } => args.iter().any(|&a| self.occurs_in(var, a, subst)),
        }
    }

    pub fn format_type(&self, ty: TypeId, sorts: &SortAlgebra) -> String {
        match self.dag.get(ty) {
            TypeKey::TVar { name_id, sort_id } => {
                let n = self.tvar_name(*name_id);
                if *sort_id == sorts.top_sort {
                    format!("'{n}")
                } else {
                    format!("'{n}::{}", sorts.format_sort(*sort_id))
                }
            }
            TypeKey::TCon { con_id, args } => {
                if *con_id == TCON_FUN && args.len() == 2 {
                    format!(
                        "({} -> {})",
                        self.format_type(args[0], sorts),
                        self.format_type(args[1], sorts)
                    )
                } else if args.is_empty() {
                    self.tcons[con_id.0 as usize].name.clone()
                } else if args.len() == 1 {
                    format!(
                        "({} {})",
                        self.format_type(args[0], sorts),
                        self.tcons[con_id.0 as usize].name
                    )
                } else {
                    let s: Vec<String> = args.iter().map(|&a| self.format_type(a, sorts)).collect();
                    format!("(({}) {})", s.join(", "), self.tcons[con_id.0 as usize].name)
                }
            }
        }
    }
}
