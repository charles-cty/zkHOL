//! Snapshot immutable digest inputs while lowering. Keep IDs and fingerprints
//! instead of expanding the shared subtrees of all interned terms.
use super::AstDigestLookup;
use crate::{ast_hash::*, hyp_cols as h, term_cols as t, type_cols as y};
use zkhol_field::{BabyBear as F, Ext4 as E};

#[derive(Default, Debug)]
pub(super) struct Dag {
    types: Vec<[F; 7]>,
    terms: Vec<[F; 6]>,
    hyps: Vec<[u32; 2]>,
}

impl Dag {
    pub fn push_type(&mut self, row: &[F]) {
        self.types.push(
            [
                y::IS_TVAR,
                y::SYM_LO,
                y::SYM_HI,
                y::SORT_LO,
                y::SORT_HI,
                y::ARG0,
                y::ARG1,
            ]
            .map(|i| row[i]),
        );
    }
    pub fn push_term(&mut self, row: &[F]) {
        self.terms
            .push([t::TAG_NUM, t::TY_ID, t::SYM_LO, t::SYM_HI, t::ARG0, t::ARG1].map(|i| row[i]));
    }
    pub fn push_hyp(&mut self, row: &[F]) {
        self.hyps
            .push([row[h::HEAD_TERM].as_u32(), row[h::TAIL_SET].as_u32()]);
    }
    pub fn digest_bytes(&self) -> u64 {
        (self.types.len() + self.terms.len() + self.hyps.len()) as u64 * 16
            + self.types.len() as u64 * 9
    }
    pub fn evaluate(&self, z: E) -> AstDigestLookup {
        let mut types = vec![E::ZERO; self.types.len()];
        let mut done = vec![false; types.len()];
        let mut stack = Vec::new();
        // Normalization can put a synthetic pair after its parent.
        for root in 0..types.len() {
            stack.push(root);
            while let Some(&i) = stack.last() {
                if done[i] {
                    stack.pop();
                    continue;
                }
                let [var, lo, hi, slo, shi, a, b] = self.types[i];
                let children = [a, b].map(|x| x.as_u32() as usize);
                if let Some(j) = children.into_iter().find(|&j| j != 0 && !done[j - 1]) {
                    stack.push(j - 1);
                    continue;
                }
                let [left, right] = children.map(|j| if j == 0 { E::ZERO } else { types[j - 1] });
                types[i] = if !var.is_zero() {
                    hash_tvar_fields(lo.into(), hi.into(), slo.into(), shi.into(), z)
                } else {
                    let arity = (!a.is_zero() as u32) + (!b.is_zero() as u32);
                    hash_tcon_fields(lo.into(), hi.into(), E::from_u32(arity), left, right, z)
                };
                done[i] = true;
                stack.pop();
            }
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for &[tag, ty, lo, hi, a, b] in &self.terms {
            let ty = types[ty.as_u32() as usize - 1];
            let digest = match tag.as_u32() {
                TAG_BVAR => hash_bvar_fields(ty, a.into(), z),
                TAG_FVAR => hash_fvar_fields(ty, lo.into(), hi.into(), z),
                TAG_CONST => hash_const_fields(ty, lo.into(), hi.into(), z),
                TAG_COMB => hash_comb_fields(
                    ty,
                    terms[a.as_u32() as usize - 1],
                    terms[b.as_u32() as usize - 1],
                    z,
                ),
                TAG_ABS => hash_abs_fields(
                    ty,
                    types[a.as_u32() as usize - 1],
                    terms[b.as_u32() as usize - 1],
                    z,
                ),
                _ => unreachable!(),
            };
            terms.push(digest);
        }
        let mut hyps = Vec::with_capacity(self.hyps.len());
        for &[head, tail] in &self.hyps {
            hyps.push(if head == 0 {
                hash_hyp_empty()
            } else {
                hash_hyp_cons_fields(terms[head as usize - 1], hyps[tail as usize - 1], z)
            });
        }
        AstDigestLookup {
            type_digests: types,
            term_digests: terms,
            hyp_digests: hyps,
        }
    }
}

/// Estimate expanded public trees before converting shared nodes into boxes.
/// Saturation makes an exponentially shared term fail admission cheaply.
pub(super) fn public_bytes(
    k: &zkhol_hol::HolKernel,
    exports: &[(String, zkhol_hol::ThmId)],
) -> u64 {
    use zkhol_hol::{HypSetKey, RuleTag, TermKey, TypeKey};
    let mut types = Vec::<u64>::with_capacity(k.types.dag.len());
    for (_, key, _) in k.types.dag.iter() {
        let bytes = match key {
            TypeKey::TVar { name_id, .. } => 128 + k.types.tvar_name(*name_id).len() as u64,
            TypeKey::TCon { con_id, args } => args
                .iter()
                .fold(96 + k.types.tcon_info(*con_id).name.len() as u64, |s, a| {
                    s.saturating_add(types[a.index()])
                }),
        };
        types.push(bytes);
    }
    let mut total = 0u64;
    for d in k.terms.declarations() {
        total = total.saturating_add(types[d.poly_ty.index()]);
    }
    let mut terms = Vec::<u64>::with_capacity(k.terms.dag.len());
    for (_, key, _) in k.terms.dag.iter() {
        let ty = types[key.ty().index()];
        let children = match *key {
            TermKey::BVar { .. } => 0,
            TermKey::Const { const_id, .. } => {
                total = total.saturating_add(ty);
                k.terms.const_info(const_id).name.len() as u64
            }
            TermKey::FVar { name_id, .. } => k.terms.var_name(name_id).len() as u64,
            TermKey::Comb { func, arg, .. } => {
                terms[func.index()].saturating_add(terms[arg.index()])
            }
            TermKey::Abs {
                binder_ty, body, ..
            } => types[binder_ty.index()].saturating_add(terms[body.index()]),
        };
        terms.push(ty.saturating_add(children).saturating_add(160));
    }
    let mut hyps = Vec::<u64>::with_capacity(k.hyps.dag.len());
    for (_, key, _) in k.hyps.dag.iter() {
        hyps.push(match *key {
            HypSetKey::Empty => 0,
            HypSetKey::Cons { head, tail } => {
                terms[head.index()].saturating_add(hyps[tail.index()])
            }
        });
    }
    for (_, id) in exports {
        let thm = k.get_thm(*id);
        total = total
            .saturating_add(terms[thm.concl.index()])
            .saturating_add(hyps[thm.hyps.index()]);
    }
    for (_, id) in k.axioms_used() {
        total = total.saturating_add(terms[k.get_thm(*id).concl.index()]);
    }
    for step in k.steps() {
        if matches!(step.rule, RuleTag::DefineType | RuleTag::DefineConst) {
            total = total.saturating_add(terms[step.concl.index()]);
            if step.rule == RuleTag::DefineType {
                total = total.saturating_add(terms[k.get_thm(step.prem1).concl.index()]);
            }
        }
    }
    total.saturating_mul(3)
}
