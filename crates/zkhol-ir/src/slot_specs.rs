use crate::ast_hash::{TAG_ABS, TAG_COMB, TAG_CONST};
use crate::bus::{BusId, rlc_tuple};
use crate::tables::{
    ChipKind, byte_cols, compute_cols, eq_cols, hyp_cols, proof_cols, sort_cols, subst_cols,
    term_cols, type_cols,
};
use zkhol_field::{AirField, Ext4};

/// Built-in canonical node IDs guaranteed by `TypeDag::new()`, `HypSetDag::new()`, and `TermDag::new()`.
pub const TY_BOOL_ID: u32 = 1;
pub const EMPTY_HYPS_ID: u32 = 1;
pub const CONST_EQ_ID: u32 = 0;

/// Single algebraically specified LogUp slot evaluated identically by:
///   1. `zkhol-zk/src/logup.rs` (when building the auxiliary trace)
///   2. `zkhol-ir/src/air.rs` (when checking AIR constraints on coset LDE and at OOD point `z`)
#[derive(Clone, Debug)]
pub struct SlotEval<E = Ext4> {
    pub bus: BusId,
    /// Compressed denominator `rlc(bus, values, alpha, beta) ∈ F_{p^4}`.
    pub denom: E,
    /// Signed multiplicity `m ∈ F_{p^4}` (provide: `+mult`, consume: `-flag`).
    pub mult: E,
    /// Boolean activation gate (`1` if slot may be non-zero, `0` forces `q == 0` unconditionally!).
    pub gate: E,
}

/// Evaluate ALL in-row LogUp slots for `chip` from a single row's `main` and `aux_digests` values.
/// Guaranteed length == `chip.num_logup_slots()`.
pub fn eval_chip_logup_slots<E: AirField>(
    chip: ChipKind,
    main: &[E],
    digs: &[E],
    alpha: E,
    beta: E,
) -> Vec<SlotEval<E>> {
    let mut slots = Vec::with_capacity(chip.num_logup_slots());
    eval_chip_logup_slots_into(chip, main, digs, alpha, beta, &mut slots);
    slots
}

/// Allocation-free variant of `eval_chip_logup_slots` writing into a caller-reused buffer.
#[inline(always)]
pub fn eval_chip_logup_slots_into<E: AirField>(
    chip: ChipKind,
    main: &[E],
    digs: &[E],
    alpha: E,
    beta: E,
    slots: &mut Vec<SlotEval<E>>,
) {
    slots.clear();
    let z = E::from_u32(0);
    let one = E::from_u32(1);
    let byte = |value, gate: E| SlotEval {
        bus: BusId::Range8,
        denom: rlc_tuple(BusId::Range8, &[value], alpha, beta),
        mult: -gate,
        gate,
    };
    match chip {
        ChipKind::TypeTable => {
            let active = main[type_cols::ACTIVE];
            let tid = main[type_cols::TYPE_ID];
            let is_fun = main[type_cols::IS_FUN];
            let a0 = main[type_cols::ARG0];
            let a1 = main[type_cols::ARG1];
            let has0 = main[type_cols::HAS_ARG0];
            let has1 = main[type_cols::HAS_ARG1];
            let bmult = main[type_cols::BUS_MULT];
            let fmult = main[type_cols::FUN_MULT];
            slots.extend([
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[tid, digs[0]], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::FunType,
                    denom: rlc_tuple(BusId::FunType, &[tid, a0, a1], alpha, beta),
                    mult: fmult,
                    gate: is_fun,
                },
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a0, digs[1]], alpha, beta),
                    mult: -has0,
                    gate: has0,
                },
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a1, digs[2]], alpha, beta),
                    mult: -has1,
                    gate: has1,
                },
            ]);
        }
        ChipKind::TermTable => {
            let active = main[term_cols::ACTIVE];
            let tid = main[term_cols::TERM_ID];
            let is_comb = main[term_cols::IS_COMB];
            let is_abs = main[term_cols::IS_ABS];
            let tag = main[term_cols::TAG_NUM];
            let ty = main[term_cols::TY_ID];
            let a0 = main[term_cols::ARG0];
            let a1 = main[term_cols::ARG1];
            let fb_ty = main[term_cols::FUNC_OR_BODY_TY];
            let arg_ty = main[term_cols::ARG_TY];
            let bmult = main[term_cols::BUS_MULT];
            let smult = main[term_cols::STRUCT_MULT];

            let is_comb_or_abs = is_comb + is_abs;
            let ft_id = is_comb * fb_ty + is_abs * ty;
            let ft_dom = is_comb * arg_ty + is_abs * a0;
            let ft_cod = is_comb * ty + is_abs * arg_ty;

            slots.extend([
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[tid, digs[0], ty], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(BusId::TermStruct, &[tid, tag, a0, a1], alpha, beta),
                    mult: smult,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[ty, digs[1]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[a0, digs[2], fb_ty], alpha, beta),
                    mult: -is_comb,
                    gate: is_comb,
                },
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[a1, digs[3], arg_ty], alpha, beta),
                    mult: -is_comb_or_abs,
                    gate: is_comb_or_abs,
                },
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a0, digs[2]], alpha, beta),
                    mult: -is_abs,
                    gate: is_abs,
                },
                SlotEval {
                    bus: BusId::FunType,
                    denom: rlc_tuple(BusId::FunType, &[ft_id, ft_dom, ft_cod], alpha, beta),
                    mult: -is_comb_or_abs,
                    gate: is_comb_or_abs,
                },
            ]);
        }
        ChipKind::EqTable => {
            let active = main[eq_cols::ACTIVE];
            let eq_id = main[eq_cols::EQ_TERM_ID];
            let app_id = main[eq_cols::EQ_APP_ID];
            let eqc_id = main[eq_cols::EQ_CONST_ID];
            let lhs = main[eq_cols::LHS_ID];
            let rhs = main[eq_cols::RHS_ID];
            let emult = main[eq_cols::EQ_MULT];
            slots.extend([
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[eq_id, lhs, rhs], alpha, beta),
                    mult: emult,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[eq_id, E::from_u32(TAG_COMB), app_id, rhs],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[app_id, E::from_u32(TAG_COMB), eqc_id, lhs],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[eqc_id, E::from_u32(TAG_CONST), E::from_u32(CONST_EQ_ID), z],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
            ]);
        }
        ChipKind::HypSetTable => {
            let is_empty = main[hyp_cols::IS_EMPTY];
            let is_cons = main[hyp_cols::IS_CONS];
            let is_op = main[hyp_cols::IS_OP];
            let op_tag = main[hyp_cols::OP_TAG];
            let set_id = main[hyp_cols::SET_ID];
            let head = main[hyp_cols::HEAD_TERM];
            let tail = main[hyp_cols::TAIL_SET];
            let lhs = main[hyp_cols::LHS_ID];
            let rhs = main[hyp_cols::RHS_ID];
            let res = main[hyp_cols::RES_ID];
            let dmult = main[hyp_cols::DIG_MULT];
            let smult = main[hyp_cols::STRUCT_MULT];
            let omult = main[hyp_cols::OP_MULT];

            let c_sing = main[hyp_cols::C_SING];
            let c_u_eq = main[hyp_cols::C_U_EQ];
            let c_u_lt = main[hyp_cols::C_U_LT];
            let c_u_gt = main[hyp_cols::C_U_GT];
            let c_r_rec = main[hyp_cols::C_R_REC];
            let c_nfv_cons = main[hyp_cols::C_NFV_CONS];

            let ha = main[hyp_cols::HA];
            let ta = main[hyp_cols::TA];
            let hb = main[hyp_cols::HB];
            let tb = main[hyp_cols::TB];
            let sub_res = main[hyp_cols::SUB_RES];
            let db0 = main[hyp_cols::DIFF_B0];
            let db1 = main[hyp_cols::DIFF_B1];
            let db2 = main[hyp_cols::DIFF_B2];
            let db3 = main[hyp_cols::DIFF_B3];
            let var_ty = main[hyp_cols::VAR_TY];

            let has_hs_a = main[hyp_cols::HAS_HS_A];
            let has_hs_b = main[hyp_cols::HAS_HS_B];
            let has_hs_res = main[hyp_cols::HAS_HS_RES];
            let has_sub_op = main[hyp_cols::HAS_SUB_OP];
            let has_diff = main[hyp_cols::HAS_DIFF_RANGE];

            let is_node = is_empty + is_cons;
            let empty_e = E::from_u32(EMPTY_HYPS_ID);

            let res_head = c_sing * rhs + (c_u_eq + c_u_lt + c_r_rec) * ha + c_u_gt * hb;
            let res_tail = c_sing * empty_e + (c_u_eq + c_u_lt + c_u_gt + c_r_rec) * sub_res;

            let sub_lhs = (c_u_eq + c_u_lt + c_r_rec + c_nfv_cons) * ta + c_u_gt * lhs;
            let sub_rhs = (c_u_eq + c_u_gt) * tb + (c_u_lt + c_r_rec + c_nfv_cons) * rhs;
            let sub_res_arg = (c_u_eq + c_u_lt + c_u_gt + c_r_rec) * sub_res + c_nfv_cons * empty_e;

            slots.extend([
                // 0: PROVIDE HypDigest(set_id, d_self)
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[set_id, digs[0]], alpha, beta),
                    mult: dmult,
                    gate: is_node,
                },
                // 1: PROVIDE HypStruct(set_id, head_term, tail_set)
                SlotEval {
                    bus: BusId::HypStruct,
                    denom: rlc_tuple(BusId::HypStruct, &[set_id, head, tail], alpha, beta),
                    mult: smult,
                    gate: is_cons,
                },
                // 2: CONSUME TermDigest(head_term, d_head, TY_BOOL_ID)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(
                        BusId::TermDigest,
                        &[head, digs[1], E::from_u32(TY_BOOL_ID)],
                        alpha,
                        beta,
                    ),
                    mult: -is_cons,
                    gate: is_cons,
                },
                // 3: CONSUME HypDigest(tail_set, d_tail)
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[tail, digs[2]], alpha, beta),
                    mult: -is_cons,
                    gate: is_cons,
                },
                // 4: PROVIDE HypOp(op_tag, lhs_id, rhs_id, res_id, var_ty)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(BusId::HypOp, &[op_tag, lhs, rhs, res, var_ty], alpha, beta),
                    mult: omult,
                    gate: is_op,
                },
                // 5: CONSUME HypStruct(lhs_id, ha, ta)
                SlotEval {
                    bus: BusId::HypStruct,
                    denom: rlc_tuple(BusId::HypStruct, &[lhs, ha, ta], alpha, beta),
                    mult: -has_hs_a,
                    gate: has_hs_a,
                },
                // 6: CONSUME HypStruct(rhs_id, hb, tb)
                SlotEval {
                    bus: BusId::HypStruct,
                    denom: rlc_tuple(BusId::HypStruct, &[rhs, hb, tb], alpha, beta),
                    mult: -has_hs_b,
                    gate: has_hs_b,
                },
                // 7: CONSUME HypStruct(res_id, res_head, res_tail)
                SlotEval {
                    bus: BusId::HypStruct,
                    denom: rlc_tuple(BusId::HypStruct, &[res, res_head, res_tail], alpha, beta),
                    mult: -has_hs_res,
                    gate: has_hs_res,
                },
                // 8: CONSUME recursive HypOp(op_tag, sub_lhs, sub_rhs, sub_res_arg, var_ty)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[op_tag, sub_lhs, sub_rhs, sub_res_arg, var_ty],
                        alpha,
                        beta,
                    ),
                    mult: -has_sub_op,
                    gate: has_sub_op,
                },
                byte(db0, has_diff),
                byte(db1, has_diff),
                byte(db2, has_diff),
                byte(db3, has_diff),
                byte(db3 * E::from_u32(4), has_diff),
                // The typed variable is absent iff closing the head leaves it unchanged.
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[var_ty, E::from_u32(2), ha, ha, rhs, z],
                        alpha,
                        beta,
                    ),
                    mult: -c_nfv_cons,
                    gate: c_nfv_cons,
                },
            ]);
        }
        ChipKind::SortClassTable => {
            let active = main[sort_cols::ACTIVE];
            let wid = main[sort_cols::WITNESS_ID];
            let ty = main[sort_cols::TYPE_ID];
            let sid = main[sort_cols::SORT_ID];
            let bmult = main[sort_cols::BUS_MULT];
            slots.extend([
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[ty, digs[0]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::SortCheck,
                    denom: rlc_tuple(BusId::SortCheck, &[wid, ty, sid], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
            ]);
        }
        ChipKind::SubstTable => {
            let active = main[subst_cols::ACTIVE];
            let sid = main[subst_cols::SUBST_ID];
            let ktag = main[subst_cols::KIND_TAG];
            let src = main[subst_cols::SRC_TERM];
            let dst = main[subst_cols::DST_TERM];
            let aux = main[subst_cols::AUX_PARAM];
            let depth = main[subst_cols::DEPTH];
            let sty = main[subst_cols::SRC_TY];
            let dty = main[subst_cols::DST_TY];
            let bmult = main[subst_cols::BUS_MULT];

            let s_comb = main[subst_cols::S_COMB];
            let s_abs = main[subst_cols::S_ABS];
            let k_open = main[subst_cols::K_OPEN];
            let k_close = main[subst_cols::K_CLOSE];

            let src_tag = main[subst_cols::SRC_TAG];
            let src_a0 = main[subst_cols::SRC_A0];
            let src_a1 = main[subst_cols::SRC_A1];
            let dst_tag = main[subst_cols::DST_TAG];
            let dst_a0 = main[subst_cols::DST_A0];
            let dst_a1 = main[subst_cols::DST_A1];

            let has_dst_ts = main[subst_cols::HAS_DST_TS];
            let has_sub0 = main[subst_cols::HAS_SUB0];
            let has_sub1 = main[subst_cols::HAS_SUB1];

            // Sub-call 0: Comb -> (src_a0, dst_a0, depth); Abs -> (src_a1, dst_a1, depth + k_open + k_close)
            let sub0_src = s_comb * src_a0 + s_abs * src_a1;
            let sub0_dst = s_comb * dst_a0 + s_abs * dst_a1;
            let sub0_depth = depth + s_abs * (k_open + k_close);

            slots.extend([
                // 0: PROVIDE SubstRel(subst_id, kind_tag, src_term, dst_term, aux_param, depth)
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[sid, ktag, src, dst, aux, depth],
                        alpha,
                        beta,
                    ),
                    mult: bmult,
                    gate: active,
                },
                // 1: CONSUME TermDigest(src_term, d_src, src_ty)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[src, digs[0], sty], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // 2: CONSUME TermDigest(dst_term, d_dst, dst_ty)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[dst, digs[1], dty], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // 3: CONSUME TermStruct(src_term, src_tag, src_a0, src_a1)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[src, src_tag, src_a0, src_a1],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                // 4: CONSUME TermStruct(dst_term, dst_tag, dst_a0, dst_a1)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[dst, dst_tag, dst_a0, dst_a1],
                        alpha,
                        beta,
                    ),
                    mult: -has_dst_ts,
                    gate: has_dst_ts,
                },
                // 5: CONSUME recursive SubstRel #0 (Comb left child OR Abs body)
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[sid, ktag, sub0_src, sub0_dst, aux, sub0_depth],
                        alpha,
                        beta,
                    ),
                    mult: -has_sub0,
                    gate: has_sub0,
                },
                // 6: CONSUME recursive SubstRel #1 (Comb right child)
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[sid, ktag, src_a1, dst_a1, aux, depth],
                        alpha,
                        beta,
                    ),
                    mult: -has_sub1,
                    gate: has_sub1,
                },
                byte(main[subst_cols::DIFF_B0], main[subst_cols::HAS_DIFF]),
                byte(main[subst_cols::DIFF_B1], main[subst_cols::HAS_DIFF]),
            ]);
        }
        ChipKind::ComputeTable => {
            let tr = main[compute_cols::TRACE_ID];
            let cid = main[compute_cols::CALL_ID];
            let fid = main[compute_cols::FN_ID];
            let a0 = main[compute_cols::ARG0];
            let a1 = main[compute_cols::ARG1];
            let out = main[compute_cols::OUT];
            let aux0 = main[compute_cols::AUX0];
            let aux1 = main[compute_cols::AUX1];
            let is_top = main[compute_cols::IS_TOP_BRIDGE];
            let is_iret = main[compute_cols::IS_INTERNAL_RET];
            let is_csite = main[compute_cols::IS_CALLSITE];
            let bmult = main[compute_cols::BRIDGE_MULT];
            let has_rng = main[compute_cols::HAS_RANGE];
            let rb0 = main[compute_cols::RB0];
            let rb1 = main[compute_cols::RB1];
            let rb2 = main[compute_cols::RB2];
            let rb3 = main[compute_cols::RB3];

            let call_gate = is_iret + is_csite;
            slots.extend([
                // 0: PROVIDE ComputeBridge(trace_id, fn_id, aux0=lhs_term, aux1=rhs_term)
                SlotEval {
                    bus: BusId::ComputeBridge,
                    denom: rlc_tuple(BusId::ComputeBridge, &[tr, fid, aux0, aux1], alpha, beta),
                    mult: bmult,
                    gate: is_top,
                },
                // 1: ComputeCall(trace_id, call_id, fn_id, arg0, arg1, out) [CallRet: +1, CallSite: -1]
                SlotEval {
                    bus: BusId::ComputeCall,
                    denom: rlc_tuple(
                        BusId::ComputeCall,
                        &[tr, cid, fid, a0, a1, out],
                        alpha,
                        beta,
                    ),
                    mult: is_iret - is_csite,
                    gate: call_gate,
                },
                // Both rb3 and 4*rb3 must be bytes to enforce a six-bit high limb.
                byte(rb0, has_rng),
                byte(rb1, has_rng),
                byte(rb2, has_rng),
                byte(rb3, has_rng),
                byte(rb3 * E::from_u32(4), has_rng),
            ]);
        }
        ChipKind::ByteTable => {
            let active = main[byte_cols::ACTIVE];
            let val = main[byte_cols::VAL];
            let mult = main[byte_cols::MULT];
            slots.push(SlotEval {
                bus: BusId::Range8,
                denom: rlc_tuple(BusId::Range8, &[val], alpha, beta),
                mult,
                gate: active,
            });
        }
        ChipKind::ProofRuleTable => {
            let active = main[proof_cols::ACTIVE];
            let thm_id = main[proof_cols::THM_ID];
            let hyps_id = main[proof_cols::HYPS_ID];
            let concl_id = main[proof_cols::CONCL_ID];
            let concl_ty = main[proof_cols::CONCL_TY];

            let r_mk_comb = main[proof_cols::R_MK_COMB];
            let r_abs = main[proof_cols::R_ABS];
            let r_beta = main[proof_cols::R_BETA];
            let r_deduct = main[proof_cols::R_DEDUCT];
            let r_inst_type = main[proof_cols::R_INST_TYPE];
            let r_inst = main[proof_cols::R_INST];
            let r_axiom = main[proof_cols::R_AXIOM];
            let r_compute = main[proof_cols::R_COMPUTE];

            let p1_id = main[proof_cols::PREM1_ID];
            let p1_h = main[proof_cols::PREM1_H];
            let p1_c = main[proof_cols::PREM1_C];
            let p2_id = main[proof_cols::PREM2_ID];
            let p2_h = main[proof_cols::PREM2_H];
            let p2_c = main[proof_cols::PREM2_C];

            let eq_lhs = main[proof_cols::EQ_LHS];
            let eq_rhs = main[proof_cols::EQ_RHS];
            let p1_lhs = main[proof_cols::P1_LHS];
            let p1_rhs = main[proof_cols::P1_RHS];
            let p2_lhs = main[proof_cols::P2_LHS];
            let p2_rhs = main[proof_cols::P2_RHS];

            let aux1 = main[proof_cols::AUX1];
            let aux2 = main[proof_cols::AUX2];
            let aux3 = main[proof_cols::AUX3];
            let aux4 = main[proof_cols::AUX4];

            let hop_tag = main[proof_cols::HYP_OP_TAG];
            let hop_lhs = main[proof_cols::HYP_OP_LHS];
            let hop_rhs = main[proof_cols::HYP_OP_RHS];
            let hop_res = main[proof_cols::HYP_OP_RES];

            let thm_mult = main[proof_cols::THM_MULT];
            let is_exp = main[proof_cols::IS_EXPORTED];
            let has_p1 = main[proof_cols::HAS_PREM1];
            let has_p2 = main[proof_cols::HAS_PREM2];
            let has_ceq = main[proof_cols::HAS_CONCL_EQ];
            let has_p1eq = main[proof_cols::HAS_P1_EQ];
            let has_p2eq = main[proof_cols::HAS_P2_EQ];
            let has_hop1 = main[proof_cols::HAS_HYP_OP1];
            let has_hop2 = main[proof_cols::HAS_HYP_OP2];
            let has_ts1 = main[proof_cols::HAS_TS1];
            let has_ts2 = main[proof_cols::HAS_TS2];
            let has_subst = main[proof_cols::HAS_SUBST];

            let ts1_term = eq_lhs;
            let ts1_tag =
                (r_mk_comb + r_beta) * E::from_u32(TAG_COMB) + r_abs * E::from_u32(TAG_ABS);
            let ts1_a0 = r_mk_comb * p1_lhs + r_abs * aux2 + r_beta * aux3;
            let ts1_a1 = r_mk_comb * p2_lhs + r_abs * aux3 + r_beta * aux4;

            let ts2_term = (r_mk_comb + r_abs) * eq_rhs + r_beta * aux3;
            let ts2_tag =
                r_mk_comb * E::from_u32(TAG_COMB) + (r_abs + r_beta) * E::from_u32(TAG_ABS);
            let ts2_a0 = r_mk_comb * p1_rhs + r_abs * aux2 + r_beta * aux1;
            let ts2_a1 = r_mk_comb * p2_rhs + r_abs * aux4 + r_beta * p1_lhs;

            let sub_id = r_beta * aux2 + (r_inst_type + r_inst) * aux1;
            let sub_kind = r_beta * one + r_inst * E::from_u32(3) + r_inst_type * E::from_u32(4);
            let sub_src = r_beta * p1_lhs + (r_inst_type + r_inst) * p1_c;
            let sub_dst = r_beta * eq_rhs + (r_inst_type + r_inst) * concl_id;
            let sub_aux = r_beta * aux4 + (r_inst_type + r_inst) * aux3;

            slots.extend([
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[thm_id, hyps_id, concl_id], alpha, beta),
                    mult: thm_mult,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(
                        BusId::TermDigest,
                        &[concl_id, digs[1], concl_ty],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[hyps_id, digs[0]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[p1_id, p1_h, p1_c], alpha, beta),
                    mult: -has_p1,
                    gate: has_p1,
                },
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[p2_id, p2_h, p2_c], alpha, beta),
                    mult: -has_p2,
                    gate: has_p2,
                },
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[concl_id, eq_lhs, eq_rhs], alpha, beta),
                    mult: -has_ceq,
                    gate: has_ceq,
                },
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[p1_c, p1_lhs, p1_rhs], alpha, beta),
                    mult: -has_p1eq,
                    gate: has_p1eq,
                },
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[p2_c, p2_lhs, p2_rhs], alpha, beta),
                    mult: -has_p2eq,
                    gate: has_p2eq,
                },
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[hop_tag, hop_lhs, hop_rhs, hop_res, r_abs * aux2],
                        alpha,
                        beta,
                    ),
                    mult: -has_hop1,
                    gate: has_hop1,
                },
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[E::from_u32(3), p1_h, p2_c, aux1, z],
                        alpha,
                        beta,
                    ),
                    mult: -has_hop2,
                    gate: has_hop2,
                },
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[E::from_u32(3), p2_h, p1_c, aux2, z],
                        alpha,
                        beta,
                    ),
                    mult: -r_deduct,
                    gate: r_deduct,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[ts1_term, ts1_tag, ts1_a0, ts1_a1],
                        alpha,
                        beta,
                    ),
                    mult: -has_ts1,
                    gate: has_ts1,
                },
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[ts2_term, ts2_tag, ts2_a0, ts2_a1],
                        alpha,
                        beta,
                    ),
                    mult: -has_ts2,
                    gate: has_ts2,
                },
                // 13: CONSUME SubstRel at top-level depth = 0!
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[sub_id, sub_kind, sub_src, sub_dst, sub_aux, z],
                        alpha,
                        beta,
                    ),
                    mult: -has_subst,
                    gate: has_subst,
                },
                SlotEval {
                    bus: BusId::ComputeBridge,
                    denom: rlc_tuple(
                        BusId::ComputeBridge,
                        &[aux1, aux2, eq_lhs, eq_rhs],
                        alpha,
                        beta,
                    ),
                    mult: -r_compute,
                    gate: r_compute,
                },
                SlotEval {
                    bus: BusId::PublicExport,
                    denom: rlc_tuple(BusId::PublicExport, &[digs[0], digs[1]], alpha, beta),
                    mult: is_exp,
                    gate: is_exp,
                },
                SlotEval {
                    bus: BusId::PublicAxiom,
                    denom: rlc_tuple(BusId::PublicAxiom, &[digs[1]], alpha, beta),
                    mult: r_axiom,
                    gate: r_axiom,
                },
                // ABS closes both sides of the premise at depth zero.
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[aux2, E::from_u32(2), p1_lhs, aux3, aux1, z],
                        alpha,
                        beta,
                    ),
                    mult: -r_abs,
                    gate: r_abs,
                },
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[aux2, E::from_u32(2), p1_rhs, aux4, aux1, z],
                        alpha,
                        beta,
                    ),
                    mult: -r_abs,
                    gate: r_abs,
                },
            ]);
        }
        _ => {}
    }
    // These boundaries include challenge-dependent AST digests, unlike the
    // main-trace-only lookups used by the multiplicity planner.
    match chip {
        ChipKind::TermTable => {
            let gate = main[term_cols::IS_CONST];
            let bus = BusId::ConstantInstance;
            slots.push(SlotEval {
                bus,
                gate,
                mult: gate,
                denom: rlc_tuple(
                    bus,
                    &[
                        main[term_cols::ARG0],
                        main[term_cols::SYM_LO],
                        main[term_cols::SYM_HI],
                        digs[1],
                    ],
                    alpha,
                    beta,
                ),
            });
        }
        ChipKind::ProofRuleTable => {
            let td = main[proof_cols::R_DEF_TYPE];
            let gate = td + main[proof_cols::R_DEF_CONST];
            let bus = BusId::Definition;
            slots.push(SlotEval {
                bus,
                gate,
                mult: gate,
                denom: rlc_tuple(
                    bus,
                    &[
                        main[proof_cols::THM_ID],
                        main[proof_cols::AUX1],
                        td,
                        digs[1],
                        digs[2],
                    ],
                    alpha,
                    beta,
                ),
            });
            let bus = BusId::TermDigest;
            slots.push(SlotEval {
                bus,
                gate: td,
                mult: -td,
                denom: rlc_tuple(
                    bus,
                    &[main[proof_cols::PREM1_C], digs[2], E::from_u32(TY_BOOL_ID)],
                    alpha,
                    beta,
                ),
            });
        }
        _ => {}
    }
    crate::semantics::append(chip, main, digs, alpha, beta, slots);
}
