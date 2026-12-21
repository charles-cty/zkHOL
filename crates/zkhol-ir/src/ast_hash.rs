use serde::{Deserialize, Serialize};
use zkhol_field::{BabyBear, Ext4, poseidon2_hash_bytes};
use zkhol_hol::{HolKernel, HypSetId, HypSetKey, SortId, TermId, TermKey, TypeId, TypeKey};

/// Domain tags for canonical bottom-up Schwartz-Zippel AST polynomial hashing H_zeta(node) ∈ F_{p^4}.
pub const TAG_TVAR: u32 = 1;
pub const TAG_TCON: u32 = 2;
pub const TAG_BVAR: u32 = 3;
pub const TAG_FVAR: u32 = 4;
pub const TAG_CONST: u32 = 5;
pub const TAG_COMB: u32 = 6;
pub const TAG_ABS: u32 = 7;
pub const TAG_HYP_EMPTY: u32 = 8;
pub const TAG_HYP_CONS: u32 = 9;

/// Deterministic 62-bit-ish symbol fingerprint `(lo, hi)` over BabyBear from UTF-8 name.
/// Eliminates all dependence on internal prover-assigned integer symbol IDs!
#[inline]
pub fn symbol_fingerprint(name: &str) -> (BabyBear, BabyBear) {
    let d = poseidon2_hash_bytes(name.as_bytes());
    (d[0], d[1])
}

/// Canonicalize a sort into a deterministic string key for symbol fingerprinting.
pub fn canonical_sort_key(kernel: &HolKernel, sort_id: SortId) -> String {
    let cs = kernel.sorts.sort_classes(sort_id);
    if cs.is_empty() {
        return "type".to_string();
    }
    let mut names: Vec<&str> = cs.iter().map(|&c| kernel.sorts.class_name(c)).collect();
    names.sort_unstable();
    names.join("+")
}

/// Self-contained, ID-independent canonical HOL+ Type AST exposed in `PublicStatement`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PublicTypeAst {
    TVar {
        name: String,
        sort: String,
    },
    TCon {
        name: String,
        args: Vec<PublicTypeAst>,
    },
}

/// Self-contained, ID-independent canonical locally-nameless HOL+ Term AST exposed in `PublicStatement`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PublicTermAst {
    BVar {
        index: u32,
        ty: PublicTypeAst,
    },
    FVar {
        name: String,
        ty: PublicTypeAst,
    },
    Const {
        name: String,
        ty: PublicTypeAst,
    },
    Comb {
        func: Box<PublicTermAst>,
        arg: Box<PublicTermAst>,
        ty: PublicTypeAst,
    },
    Abs {
        binder_ty: PublicTypeAst,
        body: Box<PublicTermAst>,
        ty: PublicTypeAst,
    },
}

/// Self-contained, ID-independent canonical sorted hypothesis list.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PublicHypSetAst {
    pub hyps: Vec<PublicTermAst>,
}

/// Exact algebraic hash formula for TVar:
///   TAG_TVAR + zeta * sym_lo + zeta^2 * sym_hi + zeta^3 * sort_lo + zeta^4 * sort_hi
#[inline]
pub fn hash_tvar_fields(
    sym_lo: Ext4,
    sym_hi: Ext4,
    sort_lo: Ext4,
    sort_hi: Ext4,
    zeta: Ext4,
) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    let z4 = z2 * z2;
    Ext4::from_u32(TAG_TVAR) + zeta * sym_lo + z2 * sym_hi + z3 * sort_lo + z4 * sort_hi
}

/// Exact algebraic hash formula for TCon (up to arity 2, covering all built-in HOL+ type constructors):
///   TAG_TCON + zeta * sym_lo + zeta^2 * sym_hi + zeta^3 * arity + zeta^4 * d_arg0 + zeta^5 * d_arg1
#[inline]
pub fn hash_tcon_fields(
    sym_lo: Ext4,
    sym_hi: Ext4,
    arity: Ext4,
    d_arg0: Ext4,
    d_arg1: Ext4,
    zeta: Ext4,
) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    let z4 = z2 * z2;
    let z5 = z4 * zeta;
    Ext4::from_u32(TAG_TCON)
        + zeta * sym_lo
        + z2 * sym_hi
        + z3 * arity
        + z4 * d_arg0
        + z5 * d_arg1
}

/// Exact algebraic hash formula for BVar:
///   TAG_BVAR + zeta * d_ty + zeta^2 * index
#[inline]
pub fn hash_bvar_fields(d_ty: Ext4, index: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    Ext4::from_u32(TAG_BVAR) + zeta * d_ty + z2 * index
}

/// Exact algebraic hash formula for FVar:
///   TAG_FVAR + zeta * d_ty + zeta^2 * sym_lo + zeta^3 * sym_hi
#[inline]
pub fn hash_fvar_fields(d_ty: Ext4, sym_lo: Ext4, sym_hi: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    Ext4::from_u32(TAG_FVAR) + zeta * d_ty + z2 * sym_lo + z3 * sym_hi
}

/// Exact algebraic hash formula for Const:
///   TAG_CONST + zeta * d_ty + zeta^2 * sym_lo + zeta^3 * sym_hi
#[inline]
pub fn hash_const_fields(d_ty: Ext4, sym_lo: Ext4, sym_hi: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    Ext4::from_u32(TAG_CONST) + zeta * d_ty + z2 * sym_lo + z3 * sym_hi
}

/// Exact algebraic hash formula for Comb:
///   TAG_COMB + zeta * d_ty + zeta^2 * d_func + zeta^3 * d_arg
#[inline]
pub fn hash_comb_fields(d_ty: Ext4, d_func: Ext4, d_arg: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    Ext4::from_u32(TAG_COMB) + zeta * d_ty + z2 * d_func + z3 * d_arg
}

/// Exact algebraic hash formula for Abs:
///   TAG_ABS + zeta * d_ty + zeta^2 * d_binder_ty + zeta^3 * d_body
#[inline]
pub fn hash_abs_fields(d_ty: Ext4, d_binder_ty: Ext4, d_body: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    Ext4::from_u32(TAG_ABS) + zeta * d_ty + z2 * d_binder_ty + z3 * d_body
}

/// Exact algebraic hash formula for HypSet::Empty:
#[inline]
pub fn hash_hyp_empty() -> Ext4 {
    Ext4::from_u32(TAG_HYP_EMPTY)
}

/// Exact algebraic hash formula for HypSet::Cons(head, tail):
///   TAG_HYP_CONS + zeta * d_head + zeta^2 * d_tail
#[inline]
pub fn hash_hyp_cons_fields(d_head: Ext4, d_tail: Ext4, zeta: Ext4) -> Ext4 {
    let z2 = zeta * zeta;
    Ext4::from_u32(TAG_HYP_CONS) + zeta * d_head + z2 * d_tail
}

impl PublicTypeAst {
    pub fn from_kernel(kernel: &HolKernel, ty: TypeId) -> Self {
        match kernel.types.get(ty) {
            TypeKey::TVar { name_id, sort_id } => PublicTypeAst::TVar {
                name: kernel.types.tvar_name(*name_id).to_string(),
                sort: canonical_sort_key(kernel, *sort_id),
            },
            TypeKey::TCon { con_id, args } => PublicTypeAst::TCon {
                name: kernel.types.tcon_info(*con_id).name.clone(),
                args: args
                    .iter()
                    .map(|&a| PublicTypeAst::from_kernel(kernel, a))
                    .collect(),
            },
        }
    }

    /// Verifier-side independent evaluation of `H_zeta(self)` (matches `TypeTable` AIR bit-for-bit!).
    pub fn hash(&self, zeta: Ext4) -> Ext4 {
        match self {
            PublicTypeAst::TVar { name, sort } => {
                let (slo, shi) = symbol_fingerprint(name);
                let (klo, khi) = symbol_fingerprint(sort);
                hash_tvar_fields(
                    Ext4::from_base(slo),
                    Ext4::from_base(shi),
                    Ext4::from_base(klo),
                    Ext4::from_base(khi),
                    zeta,
                )
            }
            PublicTypeAst::TCon { name, args } => {
                let (slo, shi) = symbol_fingerprint(name);
                let d0 = args.first().map(|a| a.hash(zeta)).unwrap_or(Ext4::ZERO);
                let d1 = args.get(1).map(|a| a.hash(zeta)).unwrap_or(Ext4::ZERO);
                hash_tcon_fields(
                    Ext4::from_base(slo),
                    Ext4::from_base(shi),
                    Ext4::from_u32(args.len() as u32),
                    d0,
                    d1,
                    zeta,
                )
            }
        }
    }
}

impl PublicTermAst {
    pub fn from_kernel(kernel: &HolKernel, term: TermId) -> Self {
        match *kernel.terms.get(term) {
            TermKey::BVar { index, ty } => PublicTermAst::BVar {
                index,
                ty: PublicTypeAst::from_kernel(kernel, ty),
            },
            TermKey::FVar { name_id, ty } => PublicTermAst::FVar {
                name: kernel.terms.var_name(name_id).to_string(),
                ty: PublicTypeAst::from_kernel(kernel, ty),
            },
            TermKey::Const { const_id, ty } => PublicTermAst::Const {
                name: kernel.terms.const_info(const_id).name.clone(),
                ty: PublicTypeAst::from_kernel(kernel, ty),
            },
            TermKey::Comb { func, arg, ty } => PublicTermAst::Comb {
                func: Box::new(PublicTermAst::from_kernel(kernel, func)),
                arg: Box::new(PublicTermAst::from_kernel(kernel, arg)),
                ty: PublicTypeAst::from_kernel(kernel, ty),
            },
            TermKey::Abs {
                binder_ty,
                body,
                ty,
            } => PublicTermAst::Abs {
                binder_ty: PublicTypeAst::from_kernel(kernel, binder_ty),
                body: Box::new(PublicTermAst::from_kernel(kernel, body)),
                ty: PublicTypeAst::from_kernel(kernel, ty),
            },
        }
    }

    /// Verifier-side independent evaluation of `H_zeta(self)` (matches `TermTable` AIR bit-for-bit!).
    pub fn hash(&self, zeta: Ext4) -> Ext4 {
        match self {
            PublicTermAst::BVar { index, ty } => {
                hash_bvar_fields(ty.hash(zeta), Ext4::from_u32(*index), zeta)
            }
            PublicTermAst::FVar { name, ty } => {
                let (slo, shi) = symbol_fingerprint(name);
                hash_fvar_fields(
                    ty.hash(zeta),
                    Ext4::from_base(slo),
                    Ext4::from_base(shi),
                    zeta,
                )
            }
            PublicTermAst::Const { name, ty } => {
                let (slo, shi) = symbol_fingerprint(name);
                hash_const_fields(
                    ty.hash(zeta),
                    Ext4::from_base(slo),
                    Ext4::from_base(shi),
                    zeta,
                )
            }
            PublicTermAst::Comb { func, arg, ty } => {
                hash_comb_fields(ty.hash(zeta), func.hash(zeta), arg.hash(zeta), zeta)
            }
            PublicTermAst::Abs {
                binder_ty,
                body,
                ty,
            } => hash_abs_fields(ty.hash(zeta), binder_ty.hash(zeta), body.hash(zeta), zeta),
        }
    }
}

impl PublicHypSetAst {
    pub fn from_kernel(kernel: &HolKernel, mut set: HypSetId) -> Self {
        let mut hyps = Vec::new();
        while let HypSetKey::Cons { head, tail } = *kernel.hyps.dag.get(set) {
            hyps.push(PublicTermAst::from_kernel(kernel, head));
            set = tail;
        }
        Self { hyps }
    }

    /// Verifier-side independent evaluation of `H_zeta(self)` (matches `HypSetTable` AIR bit-for-bit!).
    pub fn hash(&self, zeta: Ext4) -> Ext4 {
        let mut acc = hash_hyp_empty();
        for h in self.hyps.iter().rev() {
            acc = hash_hyp_cons_fields(h.hash(zeta), acc, zeta);
        }
        acc
    }
}
