//! Witness construction for recursive relations and coprocessor lookups.
use crate::ast_hash::{TAG_ABS, TAG_BVAR, TAG_COMB, TAG_CONST, TAG_FVAR};
use crate::tables::{compute_cols as c, hyp_cols as h, subst_cols as s};
use hashbrown::HashMap;
use zkhol_compute::{ComputeStepRow, CvOp};
use zkhol_field::BabyBear as F;
use zkhol_hol::{HolKernel, HypOpKind, HypOpWitness, HypSetKey, SubstKind, SubstWitness, TermKey};
use zkhol_store::NodeId;

pub(crate) type HypKey = (u32, u32, u32, u32, u32);
// (binder type, variable name, open term, closed term)
pub(crate) type CloseKey = (u32, u32, u32, u32);

#[derive(Default)]
pub(crate) struct Consumers {
    pub ops: HashMap<HypKey, u32>,
    pub structures: Vec<u32>,
    pub closes: HashMap<CloseKey, u32>,
    pub bytes: Vec<u32>,
}

impl Consumers {
    pub fn new(hyps: usize) -> Self {
        Self {
            structures: vec![0; hyps + 1],
            bytes: vec![0; 256],
            ..Self::default()
        }
    }

    fn range30(&mut self, value: u32) -> [F; 4] {
        let bytes = value.to_le_bytes();
        for b in bytes {
            self.bytes[b as usize] += 1;
        }
        // An out-of-range value must fail the scaled high-byte lookup, not panic.
        if bytes[3] < 64 {
            self.bytes[4 * bytes[3] as usize] += 1;
        }
        bytes.map(|b| F::new(b as u32))
    }

    pub fn hyp_row(&mut self, kernel: &HolKernel, op: &HypOpWitness) -> [F; h::WIDTH] {
        let mut row = [F::ZERO; h::WIDTH];
        let (lhs, rhs, res) = (op.lhs.raw(), op.rhs, op.result.raw());
        let empty = kernel.hyps.empty.raw();
        let tag = op.kind as u32;
        let ty = op.var_ty.raw();
        row[h::ACTIVE] = F::ONE;
        row[h::IS_OP] = F::ONE;
        row[h::OP_TAG] = F::new(tag);
        row[h::LHS_ID] = F::new(lhs);
        row[h::RHS_ID] = F::new(rhs);
        row[h::RES_ID] = F::new(res);
        row[h::VAR_TY] = F::new(ty);
        let parts = |id| match *kernel.hyps.dag.get(NodeId::new(id)) {
            HypSetKey::Cons { head, tail } => (head.raw(), tail.raw()),
            HypSetKey::Empty => unreachable!("expected a nonempty hypothesis set"),
        };
        let mut sub = None;
        let mut diff = None;
        let case = match op.kind {
            HypOpKind::Singleton => h::C_SING,
            HypOpKind::Union if lhs == empty => h::C_U_EMPTY_L,
            HypOpKind::Union if rhs == empty || rhs == lhs => h::C_U_EMPTY_R_EQ,
            HypOpKind::Union => {
                let (ha, ta) = parts(lhs);
                let (hb, tb) = parts(rhs);
                let tail = parts(res).1;
                if ha == hb {
                    sub = Some((ta, tb, tail));
                    h::C_U_EQ
                } else if ha < hb {
                    sub = Some((ta, rhs, tail));
                    diff = Some(hb - ha - 1);
                    h::C_U_LT
                } else {
                    sub = Some((lhs, tb, tail));
                    diff = Some(ha - hb - 1);
                    h::C_U_GT
                }
            }
            HypOpKind::Remove if lhs == empty => h::C_R_EMPTY,
            HypOpKind::Remove => {
                let (ha, ta) = parts(lhs);
                if ha == rhs {
                    h::C_R_HIT
                } else if ha > rhs {
                    diff = Some(ha - rhs - 1);
                    h::C_R_PAST
                } else {
                    diff = Some(rhs - ha - 1);
                    sub = Some((ta, rhs, parts(res).1));
                    h::C_R_REC
                }
            }
            HypOpKind::NotFv if lhs == empty => h::C_NFV_EMPTY,
            HypOpKind::NotFv => {
                let (head, tail) = parts(lhs);
                *self.closes.entry((ty, rhs, head, head)).or_default() += 1;
                sub = Some((tail, rhs, empty));
                h::C_NFV_CONS
            }
        };
        row[case] = F::ONE;
        let union = matches!(case, h::C_U_EQ | h::C_U_LT | h::C_U_GT);
        let read_a = union || matches!(case, h::C_R_HIT | h::C_R_PAST | h::C_R_REC | h::C_NFV_CONS);
        if read_a {
            let (head, tail) = parts(lhs);
            row[h::HA] = F::new(head);
            row[h::TA] = F::new(tail);
            row[h::HAS_HS_A] = F::ONE;
            self.structures[lhs as usize] += 1;
        }
        if union {
            let (head, tail) = parts(rhs);
            row[h::HB] = F::new(head);
            row[h::TB] = F::new(tail);
            row[h::HAS_HS_B] = F::ONE;
            self.structures[rhs as usize] += 1;
        }
        if union || matches!(case, h::C_SING | h::C_R_REC) {
            row[h::HAS_HS_RES] = F::ONE;
            self.structures[res as usize] += 1;
        }
        if let Some((a, b, r)) = sub {
            row[h::HAS_SUB_OP] = F::ONE;
            row[h::SUB_RES] = F::new(r);
            *self.ops.entry((tag, a, b, r, ty)).or_default() += 1;
        }
        if let Some(value) = diff {
            row[h::HAS_DIFF_RANGE] = F::ONE;
            [
                row[h::DIFF_B0],
                row[h::DIFF_B1],
                row[h::DIFF_B2],
                row[h::DIFF_B3],
            ] = self.range30(value);
        }
        row
    }

    pub fn subst_row(&mut self, kernel: &HolKernel, w: &SubstWitness, mult: u32) -> [F; s::WIDTH] {
        let mut row = [F::ZERO; s::WIDTH];
        let src = kernel.terms.get(w.src_term);
        let dst = kernel.terms.get(w.dst_term);
        let parts = |key: &TermKey| match *key {
            TermKey::BVar { index, .. } => [TAG_BVAR, index, 0],
            TermKey::FVar { name_id, .. } => [TAG_FVAR, name_id, 0],
            TermKey::Const { const_id, .. } => [TAG_CONST, const_id.0, 0],
            TermKey::Comb { func, arg, .. } => [TAG_COMB, func.raw(), arg.raw()],
            TermKey::Abs {
                binder_ty, body, ..
            } => [TAG_ABS, binder_ty.raw(), body.raw()],
        };
        row[s::ACTIVE] = F::ONE;
        // Close is a pure relation keyed by the typed variable, not an instantiation map.
        row[s::SUBST_ID] = F::new(if w.kind == SubstKind::CloseFVar {
            w.close_ty.raw()
        } else {
            w.subst_id
        });
        row[s::KIND_TAG] = F::new(w.kind as u32);
        row[s::K_OPEN + w.kind as usize - 1] = F::ONE;
        row[s::SRC_TERM] = F::new(w.src_term.raw());
        row[s::DST_TERM] = F::new(w.dst_term.raw());
        row[s::AUX_PARAM] = F::new(w.aux_param);
        row[s::DEPTH] = F::new(w.depth);
        row[s::SRC_TY] = F::new(src.ty().raw());
        row[s::DST_TY] = F::new(dst.ty().raw());
        row[s::BUS_MULT] = F::new(mult);
        row[s::SRC_TAG..=s::SRC_A1].copy_from_slice(&parts(src).map(F::new));
        row[s::DST_TAG..=s::DST_A1].copy_from_slice(&parts(dst).map(F::new));
        if w.kind == SubstKind::TypeInst {
            let name = match *src {
                TermKey::FVar { name_id, .. } => Some(kernel.terms.var_name(name_id)),
                TermKey::Const { const_id, .. } => {
                    Some(kernel.terms.const_info(const_id).name.as_str())
                }
                _ => None,
            };
            if let Some(name) = name {
                (row[s::SYM_LO], row[s::SYM_HI]) = crate::symbol_fingerprint(name);
            }
        }
        row[s::HAS_DST_TS] = F::ONE;
        match src {
            TermKey::Comb { .. } => {
                row[s::S_COMB] = F::ONE;
                row[s::HAS_SUB0] = F::ONE;
                row[s::HAS_SUB1] = F::ONE;
            }
            TermKey::Abs { .. } => {
                row[s::S_ABS] = F::ONE;
                row[s::HAS_SUB0] = F::ONE;
            }
            _ => {
                row[s::S_LEAF] = F::ONE;
                row[s::SRC_BVAR] = F::from(matches!(src, TermKey::BVar { .. }));
                row[s::SRC_FVAR] = F::from(matches!(src, TermKey::FVar { .. }));
                let case = match (w.kind, src.clone()) {
                    (SubstKind::OpenBVar, TermKey::BVar { index, .. }) if index == w.depth => {
                        s::LEAF_HIT
                    }
                    (SubstKind::OpenBVar, TermKey::BVar { index, .. }) => {
                        let diff = index.abs_diff(w.depth) - 1;
                        row[s::HAS_DIFF] = F::ONE;
                        row[s::DIFF_B0] = F::new(diff & 255);
                        row[s::DIFF_B1] = F::new(diff >> 8);
                        self.bytes[(diff & 255) as usize] += 1;
                        if diff < 65536 {
                            self.bytes[(diff >> 8) as usize] += 1;
                        }
                        if index > w.depth {
                            s::LEAF_DEC
                        } else {
                            s::LEAF_ID
                        }
                    }
                    (SubstKind::CloseFVar, TermKey::FVar { name_id, ty }) => {
                        if name_id != w.aux_param {
                            row[s::NAME_INV] = (F::new(name_id) - row[s::AUX_PARAM]).inv();
                            s::LEAF_ID
                        } else if ty != w.close_ty {
                            row[s::TYPE_INV] = (row[s::SRC_TY] - row[s::SUBST_ID]).inv();
                            s::LEAF_ID
                        } else {
                            s::LEAF_HIT
                        }
                    }
                    (SubstKind::TermSubst, TermKey::FVar { .. }) if w.src_term != w.dst_term => {
                        s::LEAF_HIT
                    }
                    _ => s::LEAF_ID,
                };
                row[case] = F::ONE;
            }
        }
        row
    }

    pub fn compute_row(&mut self, step: &ComputeStepRow, mult: u32) -> [F; c::WIDTH] {
        let mut row = [F::ZERO; c::WIDTH];
        row[c::ACTIVE] = F::ONE;
        row[c::TRACE_ID] = F::new(step.trace_id);
        row[c::STEP] = F::new(step.step);
        row[c::CALL_ID] = F::new(step.call_id);
        row[c::FN_ID] = F::new(step.fn_id);
        row[c::OP_TAG] = F::new(step.op as u32);
        row[c::ARG0] = F::new(step.arg0);
        row[c::ARG1] = F::new(step.arg1);
        row[c::OUT] = F::new(step.out);
        row[c::AUX0] = F::new(step.aux0);
        row[c::AUX1] = F::new(step.aux1);
        row[c::IS_TOP_BRIDGE] = F::from(step.is_top_bridge);
        row[c::BRIDGE_MULT] = F::new(mult);
        let (selector, range) = match step.op {
            CvOp::Const => (c::IS_CONST, Some(step.out)),
            CvOp::Add => (c::IS_ADD, Some(step.out)),
            CvOp::Mul => (c::IS_MUL, Some(step.out)),
            CvOp::Sub => (c::IS_SUB, Some(step.aux1)),
            CvOp::Lt => (c::IS_LT, Some(step.aux0)),
            CvOp::Div | CvOp::Mod => {
                row[c::IS_MOD] = F::from(step.op == CvOp::Mod);
                let diff = if row[c::ARG1].is_zero() {
                    None
                } else {
                    row[c::IS_DIV_NZ] = F::ONE;
                    row[c::DIV_INV] = row[c::ARG1].inv();
                    Some(step.arg1.wrapping_sub(step.aux1).wrapping_sub(1))
                };
                (c::IS_DIVMOD, diff)
            }
            CvOp::Eq => (c::IS_EQ, None),
            CvOp::Pair => (c::IS_PAIR, None),
            CvOp::Fst => (c::IS_FST, None),
            CvOp::Snd => (c::IS_SND, None),
            CvOp::IsPair => (c::IS_PAIR_TEST, None),
            CvOp::CallSite => (c::IS_CALLSITE, None),
            CvOp::CallRet if step.is_top_bridge => (c::IS_TOP_BRIDGE, None),
            CvOp::CallRet => (c::IS_INTERNAL_RET, None),
        };
        row[selector] = F::ONE;
        if let Some(value) = range {
            row[c::HAS_RANGE] = F::ONE;
            row[c::RANGE_VAL] = F::new(value);
            row[c::RB0..=c::RB3].copy_from_slice(&self.range30(value));
        }
        row
    }
}
