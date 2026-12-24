use crate::error::HolError;
use crate::sorts::{SortAlgebra, SortId};
use crate::types::{TypeDag, TypeId};
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use zkhol_field::{BabyBear, poseidon2_hash};
use zkhol_store::{HashConsDag, NodeId};

pub type TermId = NodeId;

#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize,
)]
pub struct ConstId(pub u32);

pub const CONST_EQ: ConstId = ConstId(0);
pub const CONST_SELECT: ConstId = ConstId(1);
pub const CONST_TRUE: ConstId = ConstId(2);
pub const CONST_FALSE: ConstId = ConstId(3);
pub const CONST_IMP: ConstId = ConstId(4);
pub const CONST_AND: ConstId = ConstId(5);
pub const CONST_OR: ConstId = ConstId(6);
pub const CONST_NOT: ConstId = ConstId(7);
pub const CONST_FORALL: ConstId = ConstId(8);
pub const CONST_EXISTS: ConstId = ConstId(9);
pub const CONST_NUM_ZERO: ConstId = ConstId(10);
pub const CONST_NUM_SUC: ConstId = ConstId(11);
pub const CONST_NUM_ADD: ConstId = ConstId(12);
pub const CONST_NUM_SUB: ConstId = ConstId(13);
pub const CONST_NUM_MUL: ConstId = ConstId(14);
pub const CONST_PAIR: ConstId = ConstId(15);
pub const CONST_FST: ConstId = ConstId(16);
pub const CONST_SND: ConstId = ConstId(17);

/// Structural hash-cons key for locally-nameless HOL+ terms.
/// Alpha-equivalent lambda terms have the exact same key and therefore the exact same `TermId`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TermKey {
    /// Bound variable with de Bruijn index (0 = innermost binder).
    BVar { index: u32, ty: TypeId },
    /// Free variable identified by `(name_id, ty)` (HOL allows same name at different types).
    FVar { name_id: u32, ty: TypeId },
    /// Polymorphic/overloaded constant instantiated at type `ty`.
    Const { const_id: ConstId, ty: TypeId },
    /// Function application `func arg`.
    Comb {
        func: TermId,
        arg: TermId,
        ty: TypeId,
    },
    /// Lambda abstraction `\(:binder_ty). body` (binder name omitted for canonical alpha-equivalence).
    Abs {
        binder_ty: TypeId,
        body: TermId,
        ty: TypeId,
    },
}

impl TermKey {
    #[inline]
    pub fn ty(&self) -> TypeId {
        match *self {
            TermKey::BVar { ty, .. }
            | TermKey::FVar { ty, .. }
            | TermKey::Const { ty, .. }
            | TermKey::Comb { ty, .. }
            | TermKey::Abs { ty, .. } => ty,
        }
    }
}

/// Cached metadata per interned term node.
#[derive(Clone, Debug)]
pub struct TermMeta {
    /// Sorted list of free variables `(name_id, ty)`.
    pub free_vars: Arc<[(u32, TypeId)]>,
    /// Field-native Poseidon2 digest of `free_vars` (first lane used as compact fingerprint in AIR).
    pub fv_fingerprint: BabyBear,
}

/// Constant declaration in the global HOL+ signature.
#[derive(Clone, Debug)]
pub struct ConstInfo {
    pub name: String,
    /// Polymorphic generic type scheme of the constant (may contain sort-annotated TVars).
    pub poly_ty: TypeId,
    pub is_overloaded: bool,
}

/// Relational substitution witness emitted for the zkVM `SubstChip`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SubstKind {
    OpenBVar = 1,
    CloseFVar = 2,
    TermSubst = 3,
    TypeInst = 4,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SubstWitness {
    pub subst_id: u32,
    pub kind: SubstKind,
    pub src_term: TermId,
    pub dst_term: TermId,
    pub aux_param: u32,
    /// CloseFVar identifies a variable by both its name and its type.
    pub close_ty: TypeId,
    /// Binder depth (used by OpenBVar / CloseFVar structural induction; 0 for top-level / TermSubst / TypeInst).
    pub depth: u32,
}

/// A canonical map shared by all recursively visited nodes of one traversal.
#[derive(Clone, Debug)]
pub struct InstMap {
    pub id: u32,
    pub kind: SubstKind,
    pub entries: Arc<[(NodeId, NodeId)]>,
}

type MapKey = (SubstKind, Arc<[(NodeId, NodeId)]>);

/// Opening and closing depend on binder depth. INST uses a separate index
/// because its map ID fixes the kind and all ordered, typed bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Operation {
    Close(u32, TypeId),
    Open(TermId),
}

// Private postorder edges. Keep proof rows and serialized witnesses unchanged.
const NO_CHILD: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Children([u32; 2]);

impl Children {
    const NONE: Self = Self([NO_CHILD; 2]);

    fn record(&mut self, slot: usize, (term, index): (TermId, u32)) -> TermId {
        self.0[slot] = index;
        term
    }
}

/// Disjoint pairs of term maps that can use one binding table in a proof.
/// The kernel keeps the exact source maps and replayed judgements.
pub struct InstSharing<'a> {
    terms: &'a TermDag,
    partner: Vec<u32>,
}

impl InstSharing<'_> {
    pub fn binding_id(&self, id: u32) -> u32 {
        let other = self.partner[id as usize];
        if other != 0 && self.terms.inst_maps[id as usize - 1].entries.len() == 1 {
            other
        } else {
            id
        }
    }

    pub fn propagate_subst_reads(&self, reads: &mut [u32]) {
        self.terms.propagate(reads, &self.partner);
    }
}

/// Hash-consed locally-nameless Term DAG.
#[derive(Clone, Debug)]
pub struct TermDag {
    pub dag: HashConsDag<TermKey, TermMeta>,
    consts: Vec<ConstInfo>,
    const_by_name: HashMap<String, ConstId>,
    var_names: Vec<String>,
    var_by_name: HashMap<String, u32>,
    subst_witnesses: Vec<SubstWitness>,
    children: Vec<Children>,
    // All nodes visited by a substitution share one typed map ID. Keep
    // the hot hash table local to that map and store only source IDs.
    inst_index: Vec<HashMap<TermId, u32>>,
    parsed_bodies: HashMap<(TermId, u32), TermId>,
    subst_index: HashMap<(Operation, TermId, u32), u32>,
    map_ids: HashMap<MapKey, u32>,
    type_images: HashMap<(u32, TypeId), TypeId>,
    inst_maps: Vec<InstMap>,
}

impl TermDag {
    pub fn new(types: &mut TypeDag, sorts: &SortAlgebra) -> Self {
        let mut td = Self {
            dag: HashConsDag::new(),
            consts: Vec::new(),
            const_by_name: HashMap::new(),
            var_names: Vec::new(),
            var_by_name: HashMap::new(),
            subst_witnesses: Vec::new(),
            children: Vec::new(),
            inst_index: Vec::new(),
            parsed_bodies: HashMap::new(),
            subst_index: HashMap::new(),
            map_ids: HashMap::new(),
            type_images: HashMap::new(),
            inst_maps: Vec::new(),
        };

        let a = types.mk_tvar("A", sorts.top_sort);
        let b = types.mk_tvar("B", sorts.top_sort);
        let ty_bool = types.ty_bool;
        let ty_num = types.ty_num;

        let eq_ty = {
            let a_to_bool = types.mk_fun(a, ty_bool);
            types.mk_fun(a, a_to_bool)
        };
        let sel_ty = {
            let pred = types.mk_fun(a, ty_bool);
            types.mk_fun(pred, a)
        };
        let bool_bin = {
            let b_to_b = types.mk_fun(ty_bool, ty_bool);
            types.mk_fun(ty_bool, b_to_b)
        };
        let bool_un = types.mk_fun(ty_bool, ty_bool);
        let quant_ty = {
            let pred = types.mk_fun(a, ty_bool);
            types.mk_fun(pred, ty_bool)
        };
        let num_un = types.mk_fun(ty_num, ty_num);
        let num_bin = {
            let n_to_n = types.mk_fun(ty_num, ty_num);
            types.mk_fun(ty_num, n_to_n)
        };
        let pair_ab = types.mk_pair_ty(a, b);
        let pair_con_ty = {
            let b_to_p = types.mk_fun(b, pair_ab);
            types.mk_fun(a, b_to_p)
        };
        let fst_ty = types.mk_fun(pair_ab, a);
        let snd_ty = types.mk_fun(pair_ab, b);

        let builtins: &[(&str, TypeId)] = &[
            ("=", eq_ty),
            ("@", sel_ty),
            ("T", ty_bool),
            ("F", ty_bool),
            ("==>", bool_bin),
            ("/\\", bool_bin),
            ("\\/", bool_bin),
            ("~", bool_un),
            ("!", quant_ty),
            ("?", quant_ty),
            ("0", ty_num),
            ("SUC", num_un),
            ("+", num_bin),
            ("-", num_bin),
            ("*", num_bin),
            ("PAIR", pair_con_ty),
            ("FST", fst_ty),
            ("SND", snd_ty),
        ];

        for &(name, poly_ty) in builtins {
            td.declare_const(name, poly_ty, false);
        }

        td
    }

    pub fn declare_const(&mut self, name: &str, poly_ty: TypeId, is_overloaded: bool) -> ConstId {
        if let Some(&id) = self.const_by_name.get(name) {
            return id;
        }
        let id = ConstId(self.consts.len() as u32);
        self.consts.push(ConstInfo {
            name: name.to_string(),
            poly_ty,
            is_overloaded,
        });
        self.const_by_name.insert(name.to_string(), id);
        id
    }

    pub fn lookup_const(&self, name: &str) -> Option<ConstId> {
        self.const_by_name.get(name).copied()
    }

    pub fn declarations(&self) -> &[ConstInfo] {
        &self.consts
    }

    pub fn const_info(&self, id: ConstId) -> &ConstInfo {
        &self.consts[id.0 as usize]
    }

    pub fn intern_var_name(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.var_by_name.get(name) {
            return id;
        }
        let id = self.var_names.len() as u32;
        self.var_names.push(name.to_string());
        self.var_by_name.insert(name.to_string(), id);
        id
    }

    pub fn var_name(&self, id: u32) -> &str {
        &self.var_names[id as usize]
    }

    fn compute_meta(key: &TermKey, meta: &[TermMeta]) -> TermMeta {
        let fvs: Vec<(u32, TypeId)> = match *key {
            TermKey::BVar { .. } | TermKey::Const { .. } => Vec::new(),
            TermKey::FVar { name_id, ty } => vec![(name_id, ty)],
            TermKey::Comb { func, arg, .. } => {
                let f = &meta[func.index()];
                let x = &meta[arg.index()];
                if f.free_vars.is_empty() {
                    return x.clone();
                }
                if x.free_vars.is_empty()
                    || Arc::ptr_eq(&f.free_vars, &x.free_vars)
                    || f.free_vars == x.free_vars
                {
                    return f.clone();
                }
                // Merge the sorted sets. If one contains the other, its
                // fingerprint already covers the complete result.
                let mut v = Vec::with_capacity(f.free_vars.len() + x.free_vars.len());
                let (mut left, mut right) = (&f.free_vars[..], &x.free_vars[..]);
                while let (Some(&a), Some(&b)) = (left.first(), right.first()) {
                    v.push(a.min(b));
                    if a <= b {
                        left = &left[1..];
                    }
                    if b <= a {
                        right = &right[1..];
                    }
                }
                v.extend_from_slice(left);
                v.extend_from_slice(right);
                if v.len() == f.free_vars.len() {
                    return f.clone();
                }
                if v.len() == x.free_vars.len() {
                    return x.clone();
                }
                v
            }
            TermKey::Abs { body, .. } => return meta[body.index()].clone(),
        };
        let fv_fingerprint = if fvs.is_empty() {
            BabyBear::ZERO
        } else {
            let mut elems = smallvec::SmallVec::<[BabyBear; 8]>::with_capacity(fvs.len() * 2);
            for &(nid, tid) in &fvs {
                elems.push(BabyBear::from_u64(nid as u64 + 1));
                elems.push(BabyBear::from_u64(tid.raw() as u64));
            }
            poseidon2_hash(&elems)[0]
        };
        TermMeta {
            free_vars: fvs.into(),
            fv_fingerprint,
        }
    }

    fn intern(&mut self, key: TermKey) -> TermId {
        self.dag
            .intern_with_meta(key, |_, key, meta| Self::compute_meta(key, meta))
    }

    pub fn mk_bvar(&mut self, index: u32, ty: TypeId) -> TermId {
        self.intern(TermKey::BVar { index, ty })
    }

    pub fn mk_fvar(&mut self, name: &str, ty: TypeId) -> TermId {
        let name_id = self.intern_var_name(name);
        self.intern(TermKey::FVar { name_id, ty })
    }

    pub fn mk_fvar_id(&mut self, name_id: u32, ty: TypeId) -> TermId {
        self.intern(TermKey::FVar { name_id, ty })
    }

    pub fn mk_const(&mut self, const_id: ConstId, ty: TypeId) -> TermId {
        self.intern(TermKey::Const { const_id, ty })
    }

    pub fn mk_comb(
        &mut self,
        func: TermId,
        arg: TermId,
        types: &TypeDag,
        sorts: &SortAlgebra,
    ) -> Result<TermId, HolError> {
        let f_ty = self.type_of(func);
        let a_ty = self.type_of(arg);
        let (dom, cod) = types
            .dest_fun(f_ty)
            .ok_or_else(|| HolError::NotAFunctionType(types.format_type(f_ty, sorts)))?;
        if dom != a_ty {
            return Err(HolError::TypeMismatch {
                expected: types.format_type(dom, sorts),
                actual: types.format_type(a_ty, sorts),
            });
        }
        Ok(self.intern(TermKey::Comb { func, arg, ty: cod }))
    }

    /// Build `\x:ty. body` by closing free variable `(name_id, binder_ty)` to `BVar(0)` in `body`.
    pub fn mk_abs_var(
        &mut self,
        var_name_id: u32,
        binder_ty: TypeId,
        body: TermId,
        types: &mut TypeDag,
    ) -> TermId {
        let closed_body = self.close_fvar(body, var_name_id, binder_ty);
        let body_ty = self.type_of(closed_body);
        let ty = types.mk_fun(binder_ty, body_ty);
        self.intern(TermKey::Abs {
            binder_ty,
            body: closed_body,
            ty,
        })
    }

    /// Build `\(:binder_ty). closed_body` directly from an already locally-nameless body.
    pub fn mk_abs_raw(
        &mut self,
        binder_ty: TypeId,
        closed_body: TermId,
        types: &mut TypeDag,
    ) -> TermId {
        let body_ty = self.type_of(closed_body);
        let ty = types.mk_fun(binder_ty, body_ty);
        self.intern(TermKey::Abs {
            binder_ty,
            body: closed_body,
            ty,
        })
    }

    /// Build equality `lhs = rhs` (checks equal types!).
    pub fn mk_eq(
        &mut self,
        lhs: TermId,
        rhs: TermId,
        types: &mut TypeDag,
        sorts: &SortAlgebra,
    ) -> Result<TermId, HolError> {
        let lty = self.type_of(lhs);
        let rty = self.type_of(rhs);
        if lty != rty {
            return Err(HolError::TypeMismatch {
                expected: types.format_type(lty, sorts),
                actual: types.format_type(rty, sorts),
            });
        }
        let lty_to_bool = types.mk_fun(lty, types.ty_bool);
        let eq_ty = types.mk_fun(lty, lty_to_bool);
        let eq_c = self.mk_const(CONST_EQ, eq_ty);
        let eq_lhs = self.mk_comb(eq_c, lhs, types, sorts)?;
        self.mk_comb(eq_lhs, rhs, types, sorts)
    }

    /// Destruct `(= lhs rhs)` into `Some((lhs, rhs))`.
    pub fn dest_eq(&self, term: TermId) -> Option<(TermId, TermId)> {
        if let TermKey::Comb { func, arg: rhs, .. } = *self.dag.get(term) {
            if let TermKey::Comb {
                func: eq_c,
                arg: lhs,
                ..
            } = *self.dag.get(func)
            {
                if let TermKey::Const { const_id, .. } = *self.dag.get(eq_c) {
                    if const_id == CONST_EQ {
                        return Some((lhs, rhs));
                    }
                }
            }
        }
        None
    }

    #[inline]
    pub fn get(&self, id: TermId) -> &TermKey {
        self.dag.get(id)
    }

    #[inline]
    pub fn meta(&self, id: TermId) -> &TermMeta {
        self.dag.get_meta(id)
    }

    #[inline]
    pub fn type_of(&self, id: TermId) -> TypeId {
        self.dag.get(id).ty()
    }

    #[inline]
    pub fn has_free_var(&self, id: TermId, name_id: u32, ty: TypeId) -> bool {
        self.dag
            .get_meta(id)
            .free_vars
            .binary_search(&(name_id, ty))
            .is_ok()
    }

    /// Close free variable `(name_id, var_ty)` into `BVar(0)` (shifting nested indices),
    /// recording every structural induction step for `SubstTable`.
    pub fn close_fvar(&mut self, term: TermId, name_id: u32, var_ty: TypeId) -> TermId {
        self.close_fvar_rec(term, name_id, var_ty, 0, true).0
    }

    /// Source syntax constructs a lambda without making an ABS inference.
    #[cfg(feature = "frontend")]
    pub(crate) fn parse_abs(
        &mut self,
        name: u32,
        ty: TypeId,
        body: TermId,
        types: &mut TypeDag,
    ) -> TermId {
        // This scratch index belongs to just one typed binder.
        self.parsed_bodies.clear();
        let body = self.close_fvar_rec(body, name, ty, 0, false).0;
        self.mk_abs_raw(ty, body, types)
    }

    fn close_fvar_rec(
        &mut self,
        term: TermId,
        name_id: u32,
        var_ty: TypeId,
        depth: u32,
        record: bool,
    ) -> (TermId, u32) {
        if !record {
            if !self.has_free_var(term, name_id, var_ty) {
                return (term, NO_CHILD);
            }
            if let Some(&dst) = self.parsed_bodies.get(&(term, depth)) {
                return (dst, NO_CHILD);
            }
        }
        let key = (Operation::Close(name_id, var_ty), term, depth);
        if let Some(&idx) = self.subst_index.get(&key) {
            return (self.subst_witnesses[idx as usize].dst_term, idx);
        }
        let mut edges = Children::NONE;
        let res = match *self.dag.get(term) {
            TermKey::FVar { name_id: n, ty: t } if n == name_id && t == var_ty => {
                self.mk_bvar(depth, var_ty)
            }
            TermKey::Comb { func, arg, ty } => {
                let nf = edges.record(0, self.close_fvar_rec(func, name_id, var_ty, depth, record));
                let na = edges.record(1, self.close_fvar_rec(arg, name_id, var_ty, depth, record));
                if nf == func && na == arg {
                    term
                } else {
                    self.intern(TermKey::Comb {
                        func: nf,
                        arg: na,
                        ty,
                    })
                }
            }
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => {
                let nb = edges.record(
                    0,
                    self.close_fvar_rec(body, name_id, var_ty, depth + 1, record),
                );
                if nb == body {
                    term
                } else {
                    self.intern(TermKey::Abs {
                        binder_ty,
                        body: nb,
                        ty,
                    })
                }
            }
            _ => term,
        };
        if record {
            let index = self.record(
                edges,
                SubstWitness {
                    subst_id: var_ty.raw(),
                    kind: SubstKind::CloseFVar,
                    src_term: term,
                    dst_term: res,
                    aux_param: name_id,
                    close_ty: var_ty,
                    depth,
                },
            );
            self.subst_index.insert(key, index);
            (res, index)
        } else {
            self.parsed_bodies.insert((term, depth), res);
            (res, NO_CHILD)
        }
    }

    /// Open `BVar(0)` in `body` with locally-closed term `replacement` (used by `BETA`),
    /// recording every structural induction step for `SubstTable`.
    pub fn open_bvar(&mut self, body: TermId, replacement: TermId) -> TermId {
        self.open_bvar_rec(body, replacement, 0).0
    }

    fn open_bvar_rec(&mut self, term: TermId, replacement: TermId, depth: u32) -> (TermId, u32) {
        let key = (Operation::Open(replacement), term, depth);
        if let Some(&idx) = self.subst_index.get(&key) {
            return (self.subst_witnesses[idx as usize].dst_term, idx);
        }
        let mut edges = Children::NONE;
        let res = match *self.dag.get(term) {
            TermKey::BVar { index, ty } => {
                if index == depth {
                    replacement
                } else if index > depth {
                    self.mk_bvar(index - 1, ty)
                } else {
                    term
                }
            }
            TermKey::FVar { .. } | TermKey::Const { .. } => term,
            TermKey::Comb { func, arg, ty } => {
                let nf = edges.record(0, self.open_bvar_rec(func, replacement, depth));
                let na = edges.record(1, self.open_bvar_rec(arg, replacement, depth));
                if nf == func && na == arg {
                    term
                } else {
                    self.intern(TermKey::Comb {
                        func: nf,
                        arg: na,
                        ty,
                    })
                }
            }
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => {
                let nb = edges.record(0, self.open_bvar_rec(body, replacement, depth + 1));
                if nb == body {
                    term
                } else {
                    self.intern(TermKey::Abs {
                        binder_ty,
                        body: nb,
                        ty,
                    })
                }
            }
        };
        let index = self.record(
            edges,
            SubstWitness {
                subst_id: replacement.raw(),
                kind: SubstKind::OpenBVar,
                src_term: term,
                dst_term: res,
                aux_param: replacement.raw(),
                close_ty: TypeId::NULL,
                depth,
            },
        );
        self.subst_index.insert(key, index);
        (res, index)
    }

    /// Simultaneous capture-avoiding substitution of free variables `{(name_id, ty) -> term}`.
    /// Records every structural induction step for `SubstTable`.
    pub fn subst_term(&mut self, term: TermId, subst: &HashMap<(u32, TypeId), TermId>) -> TermId {
        let id = self.term_map(subst);
        self.subst_term_rec(term, subst, id)
    }

    pub(crate) fn term_map(&mut self, subst: &HashMap<(u32, TypeId), TermId>) -> u32 {
        let mut entries: smallvec::SmallVec<[_; 4]> = subst
            .iter()
            .map(|(&(name, ty), &dst)| ((name, ty), dst))
            .collect();
        entries.sort_unstable();
        let mut map: Vec<_> = entries
            .into_iter()
            .map(|((name, ty), dst)| (self.mk_fvar_id(name, ty), dst))
            .collect();
        map.sort_unstable();
        self.intern_map(SubstKind::TermSubst, map)
    }

    pub(crate) fn subst_term_rec(
        &mut self,
        term: TermId,
        subst: &HashMap<(u32, TypeId), TermId>,
        subst_id: u32,
    ) -> TermId {
        self.subst_term_node(term, subst, subst_id).0
    }

    fn subst_term_node(
        &mut self,
        term: TermId,
        subst: &HashMap<(u32, TypeId), TermId>,
        subst_id: u32,
    ) -> (TermId, u32) {
        let slot = subst_id as usize - 1;
        if let Some(&idx) = self.inst_index[slot].get(&term) {
            return (self.subst_witnesses[idx as usize].dst_term, idx);
        }
        let mut edges = Children::NONE;
        let res = match *self.dag.get(term) {
            TermKey::FVar { name_id, ty } => {
                if let Some(&rep) = subst.get(&(name_id, ty)) {
                    rep
                } else {
                    term
                }
            }
            TermKey::BVar { .. } | TermKey::Const { .. } => term,
            TermKey::Comb { func, arg, ty } => {
                let nf = edges.record(0, self.subst_term_node(func, subst, subst_id));
                let na = edges.record(1, self.subst_term_node(arg, subst, subst_id));
                if nf == func && na == arg {
                    term
                } else {
                    self.intern(TermKey::Comb {
                        func: nf,
                        arg: na,
                        ty,
                    })
                }
            }
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => {
                let nb = edges.record(0, self.subst_term_node(body, subst, subst_id));
                if nb == body {
                    term
                } else {
                    self.intern(TermKey::Abs {
                        binder_ty,
                        body: nb,
                        ty,
                    })
                }
            }
        };
        let index = self.record(
            edges,
            SubstWitness {
                subst_id,
                kind: SubstKind::TermSubst,
                close_ty: TypeId::NULL,
                src_term: term,
                dst_term: res,
                aux_param: subst.len() as u32,
                depth: 0,
            },
        );
        self.inst_index[slot].insert(term, index);
        (res, index)
    }

    /// Type instantiation throughout a term (after sort constraints have been validated).
    /// Records every structural induction step for `SubstTable`.
    pub fn inst_type(
        &mut self,
        term: TermId,
        subst: &HashMap<(u32, SortId), TypeId>,
        types: &mut TypeDag,
        sorts: &mut SortAlgebra,
    ) -> Result<TermId, HolError> {
        let id = self.type_map(subst, types, sorts)?;
        Ok(self.inst_type_rec(term, subst, types, id))
    }

    pub(crate) fn type_map(
        &mut self,
        subst: &HashMap<(u32, SortId), TypeId>,
        types: &mut TypeDag,
        sorts: &mut SortAlgebra,
    ) -> Result<u32, HolError> {
        let mut entries: smallvec::SmallVec<[_; 4]> = subst
            .iter()
            .map(|(&(name, sort), &dst)| ((name, sort), dst))
            .collect();
        entries.sort_unstable();
        for &((_, req_sort), target_ty) in &entries {
            types.check_sort(target_ty, req_sort, sorts)?;
        }
        let mut map: Vec<_> = entries
            .into_iter()
            .map(|((name, sort), dst)| (types.mk_tvar_id(name, sort), dst))
            .collect();
        map.sort_unstable();
        Ok(self.intern_map(SubstKind::TypeInst, map))
    }

    fn type_image(
        &mut self,
        types: &mut TypeDag,
        subst: &HashMap<(u32, SortId), TypeId>,
        id: u32,
        ty: TypeId,
    ) -> TypeId {
        *self
            .type_images
            .entry((id, ty))
            .or_insert_with(|| types.inst_type_unchecked(ty, subst))
    }

    pub(crate) fn inst_type_rec(
        &mut self,
        term: TermId,
        subst: &HashMap<(u32, SortId), TypeId>,
        types: &mut TypeDag,
        subst_id: u32,
    ) -> TermId {
        self.inst_type_node(term, subst, types, subst_id).0
    }

    fn inst_type_node(
        &mut self,
        term: TermId,
        subst: &HashMap<(u32, SortId), TypeId>,
        types: &mut TypeDag,
        subst_id: u32,
    ) -> (TermId, u32) {
        let slot = subst_id as usize - 1;
        if let Some(&idx) = self.inst_index[slot].get(&term) {
            return (self.subst_witnesses[idx as usize].dst_term, idx);
        }
        let mut edges = Children::NONE;
        let res = match *self.dag.get(term) {
            TermKey::BVar { index, ty } => {
                let nty = self.type_image(types, subst, subst_id, ty);
                self.mk_bvar(index, nty)
            }
            TermKey::FVar { name_id, ty } => {
                let nty = self.type_image(types, subst, subst_id, ty);
                self.mk_fvar_id(name_id, nty)
            }
            TermKey::Const { const_id, ty } => {
                let nty = self.type_image(types, subst, subst_id, ty);
                self.mk_const(const_id, nty)
            }
            TermKey::Comb { func, arg, ty } => {
                let nf = edges.record(0, self.inst_type_node(func, subst, types, subst_id));
                let na = edges.record(1, self.inst_type_node(arg, subst, types, subst_id));
                let nty = self.type_image(types, subst, subst_id, ty);
                self.intern(TermKey::Comb {
                    func: nf,
                    arg: na,
                    ty: nty,
                })
            }
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => {
                let nbt = self.type_image(types, subst, subst_id, binder_ty);
                let nb = edges.record(0, self.inst_type_node(body, subst, types, subst_id));
                let nty = self.type_image(types, subst, subst_id, ty);
                self.intern(TermKey::Abs {
                    binder_ty: nbt,
                    body: nb,
                    ty: nty,
                })
            }
        };
        let index = self.record(
            edges,
            SubstWitness {
                subst_id,
                kind: SubstKind::TypeInst,
                close_ty: TypeId::NULL,
                src_term: term,
                dst_term: res,
                aux_param: subst.len() as u32,
                depth: 0,
            },
        );
        self.inst_index[slot].insert(term, index);
        (res, index)
    }

    /// Collect all constant instances `(const_id, ty)` occurring in `term`.
    pub fn collect_consts(&self, term: TermId, out: &mut HashSet<(ConstId, TypeId)>) {
        match *self.dag.get(term) {
            TermKey::Const { const_id, ty } => {
                out.insert((const_id, ty));
            }
            TermKey::Comb { func, arg, .. } => {
                self.collect_consts(func, out);
                self.collect_consts(arg, out);
            }
            TermKey::Abs { body, .. } => {
                self.collect_consts(body, out);
            }
            TermKey::BVar { .. } | TermKey::FVar { .. } => {}
        }
    }

    /// Collect all type variables appearing anywhere in `term`.
    pub fn collect_tvars(&self, term: TermId, types: &TypeDag, out: &mut HashSet<(u32, SortId)>) {
        match *self.dag.get(term) {
            TermKey::BVar { ty, .. } | TermKey::FVar { ty, .. } | TermKey::Const { ty, .. } => {
                types.collect_tvars(ty, out);
            }
            TermKey::Comb { func, arg, ty } => {
                types.collect_tvars(ty, out);
                self.collect_tvars(func, types, out);
                self.collect_tvars(arg, types, out);
            }
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => {
                types.collect_tvars(binder_ty, out);
                types.collect_tvars(ty, out);
                self.collect_tvars(body, types, out);
            }
        }
    }

    pub fn inst_maps(&self) -> &[InstMap] {
        &self.inst_maps
    }

    pub fn subst_witnesses(&self) -> &[SubstWitness] {
        &self.subst_witnesses
    }

    fn intern_map(&mut self, kind: SubstKind, entries: Vec<(NodeId, NodeId)>) -> u32 {
        let entries: Arc<[_]> = entries.into();
        *self
            .map_ids
            .entry((kind, entries.clone()))
            .or_insert_with(|| {
                let id =
                    u32::try_from(self.inst_maps.len() + 1).expect("too many substitution maps");
                self.inst_index.push(HashMap::with_capacity(8));
                self.inst_maps.push(InstMap { id, kind, entries });
                id
            })
    }

    fn record(&mut self, edges: Children, w: SubstWitness) -> u32 {
        let index =
            u32::try_from(self.subst_witnesses.len()).expect("too many substitution witnesses");
        assert_ne!(index, NO_CHILD);
        self.children.push(edges);
        self.subst_witnesses.push(w);
        index
    }

    pub fn inst_root(&self, map: u32, src: TermId) -> usize {
        self.inst_index[map as usize - 1][&src] as usize
    }

    pub fn open_root(&self, replacement: TermId, body: TermId) -> usize {
        self.subst_index[&(Operation::Open(replacement), body, 0)] as usize
    }

    /// Match a singleton {x -> t} to a pair {x -> t, y -> u}. Only the
    /// typed variable x may occur free in ANY source of the singleton.
    /// Substitution is simultaneous, so occurrences of y inside t are safe.
    /// Both maps must already visit x. This also avoids extra Resolve rows.
    pub fn inst_sharing(&self) -> InstSharing<'_> {
        let mut partner = vec![0; self.inst_maps.len() + 1];
        let mut singles = HashMap::new();
        for map in &self.inst_maps {
            if map.kind == SubstKind::TermSubst
                && let [entry] = &*map.entries
            {
                singles.insert(*entry, map.id);
            }
        }
        // The DAG traversal visits every free leaf, also below binders
        // and in hypotheses. Bound variables have a separate term tag.
        for w in &self.subst_witnesses {
            if w.kind == SubstKind::TermSubst
                && w.aux_param == 1
                && matches!(self.get(w.src_term), TermKey::FVar { .. })
            {
                let entry = self.inst_maps[w.subst_id as usize - 1].entries[0];
                if entry.0 != w.src_term {
                    singles.remove(&entry);
                }
            }
        }
        for map in &self.inst_maps {
            if map.kind != SubstKind::TermSubst || map.entries.len() != 2 {
                continue;
            }
            for entry in &*map.entries {
                let Some(&id) = singles.get(entry) else {
                    continue;
                };
                if [id, map.id]
                    .iter()
                    .all(|&m| self.inst_index[m as usize - 1].contains_key(&entry.0))
                {
                    partner[id as usize] = map.id;
                    partner[map.id as usize] = id;
                    singles.remove(entry);
                    break;
                }
            }
        }
        InstSharing {
            terms: self,
            partner,
        }
    }

    /// Nodes are in postorder. Count each edge from a live row once, even
    /// when many lookups consume that row. Ignore unused subgraphs.
    pub fn propagate_subst_reads(&self, reads: &mut [u32]) {
        self.propagate(reads, &[]);
    }

    fn propagate(&self, reads: &mut [u32], partner: &[u32]) {
        assert_eq!(reads.len(), self.subst_witnesses.len());
        for (i, w) in self.subst_witnesses.iter().enumerate().rev() {
            if reads[i] == 0 {
                continue;
            }
            // Redirect to the earlier provider before following its edges.
            // Both original subtrees are in postorder. Redirecting only to
            // smaller indices preserves that order even for interleaved maps.
            if w.kind == SubstKind::TermSubst && !partner.is_empty() {
                let other = partner[w.subst_id as usize];
                if other != 0
                    && let Some(&j) = self.inst_index[other as usize - 1].get(&w.src_term)
                    && (j as usize) < i
                {
                    let j = j as usize;
                    assert_eq!(self.subst_witnesses[j].dst_term, w.dst_term);
                    reads[j] += reads[i];
                    reads[i] = 0;
                    continue;
                }
            }
            for child in self.children[i].0 {
                if child != NO_CHILD {
                    debug_assert!((child as usize) < i);
                    reads[child as usize] += 1;
                }
            }
        }
    }

    pub fn format_term(&self, term: TermId, types: &TypeDag, sorts: &SortAlgebra) -> String {
        match *self.dag.get(term) {
            TermKey::BVar { index, .. } => format!("#{index}"),
            TermKey::FVar { name_id, .. } => self.var_name(name_id).to_string(),
            TermKey::Const { const_id, .. } => self.const_info(const_id).name.clone(),
            TermKey::Comb { func, arg, .. } => {
                if let Some((l, r)) = self.dest_eq(term) {
                    return format!(
                        "({} = {})",
                        self.format_term(l, types, sorts),
                        self.format_term(r, types, sorts)
                    );
                }
                format!(
                    "({} {})",
                    self.format_term(func, types, sorts),
                    self.format_term(arg, types, sorts)
                )
            }
            TermKey::Abs {
                binder_ty, body, ..
            } => format!(
                "(\\:{} . {})",
                types.format_type(binder_ty, sorts),
                self.format_term(body, types, sorts)
            ),
        }
    }
}

#[cfg(test)]
mod substitution_tests {
    use super::*;
    use crate::HolKernel;

    #[test]
    fn instantiation_cache_separates_maps_and_variable_types() {
        let mut k = HolKernel::new();
        let (boolean, num) = (k.types.ty_bool, k.types.ty_num);
        let name = k.terms.intern_var_name("x");
        let x = k.terms.mk_fvar_id(name, boolean);
        let xn = k.terms.mk_fvar_id(name, num);
        let p = k.terms.mk_fvar("p", boolean);
        let q = k.terms.mk_fvar("q", boolean);
        let n = k.terms.mk_fvar("n", num);
        let first = HashMap::from([((name, boolean), p), ((name, num), n)]);
        let second = HashMap::from([((name, boolean), q)]);
        assert_eq!(k.terms.subst_term(x, &first), p);
        assert_eq!(k.terms.subst_term(xn, &first), n);
        assert_eq!(k.terms.subst_term(x, &second), q);
        assert_eq!(k.terms.subst_term(xn, &second), xn);
        let reversed = HashMap::from([((name, num), n), ((name, boolean), p)]);
        assert_eq!(k.terms.subst_term(x, &reversed), p);
        assert_eq!(k.terms.inst_maps().len(), 2);
        assert_eq!(k.terms.subst_witnesses().len(), 4);
    }

    #[test]
    fn shared_nodes_keep_their_binder_depth_and_type() {
        let mut k = HolKernel::new();
        let ty = k.types.ty_bool;
        let name = k.terms.intern_var_name("x");
        let x = k.terms.mk_fvar_id(name, ty);
        let lam = k.terms.mk_abs_raw(ty, x, &mut k.types);
        let root = k.terms.mk_comb(lam, x, &k.types, &k.sorts).unwrap();
        let closed = k.terms.close_fvar(root, name, ty);
        let count = k.terms.subst_witnesses().len();
        assert_eq!(k.terms.close_fvar(root, name, ty), closed);
        assert_eq!(k.terms.subst_witnesses().len(), count);
        assert_eq!(k.terms.close_fvar(root, name, k.types.ty_num), root);
        let TermKey::Comb { func, arg, .. } = *k.terms.get(closed) else {
            panic!()
        };
        let TermKey::Abs { body, .. } = *k.terms.get(func) else {
            panic!()
        };
        assert_eq!(arg, k.terms.mk_bvar(0, ty));
        assert_eq!(body, k.terms.mk_bvar(1, ty));
        assert_eq!(k.terms.open_bvar(closed, x), root);
    }

    #[test]
    fn repeated_subexpressions_grow_by_distinct_nodes() {
        let mut k = HolKernel::new();
        let ty = k.types.ty_bool;
        let name = k.terms.intern_var_name("p");
        let mut term = k.terms.mk_fvar_id(name, ty);
        for _ in 0..24 {
            term = k.terms.mk_eq(term, term, &mut k.types, &k.sorts).unwrap();
        }
        k.terms.close_fvar(term, name, ty);
        let n = k.terms.subst_witnesses().len();
        assert_eq!(n, 2 + 24 * 2);
        let mut reads = vec![0; n];
        reads[n - 1] = 7;
        k.terms.propagate_subst_reads(&mut reads);
        // Each live application contributes two edges, even when the
        // parent is read more than once. The same equality constant
        // supplies all 24 partial applications.
        assert_eq!(reads.iter().sum::<u32>(), 7 + 24 * 4);
        assert_eq!(reads.iter().copied().max(), Some(24));
    }
}
