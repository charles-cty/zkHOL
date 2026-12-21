use crate::ast_hash::{TAG_ABS, TAG_COMB, TAG_CONST};
use crate::bus::{BusId, rlc_tuple};
use crate::tables::{
    ChipKind, compute_cols, eq_cols, hyp_cols, proof_cols, sort_cols, subst_cols, term_cols,
    type_cols,
};
use zkhol_field::Ext4;

/// Built-in canonical node IDs guaranteed by `TypeDag::new()`, `HypSetDag::new()`, and `TermDag::new()`.
pub const TY_BOOL_ID: u32 = 1;
pub const EMPTY_HYPS_ID: u32 = 1;
pub const CONST_EQ_ID: u32 = 0;

/// Single algebraically specified LogUp slot evaluated identically by:
///   1. `zkhol-zk/src/logup.rs` (when building the auxiliary trace)
///   2. `zkhol-zk/src/air.rs` (when checking AIR constraints on coset LDE and at OOD point `z`)
#[derive(Clone, Debug)]
pub struct SlotEval {
    pub bus: BusId,
    /// Compressed denominator `rlc(bus, values, alpha, beta) ∈ F_{p^4}`.
    pub denom: Ext4,
    /// Signed multiplicity `m ∈ F_{p^4}` (provide: `+mult`, consume: `-flag`).
    /// Degree <= 1 in trace columns!
    pub mult: Ext4,
    /// Boolean activation gate (`1` if slot may be non-zero, `0` forces `q == 0` unconditionally!).
    /// Prevents adaptive zero-divisor attacks on inactive slots.
    pub gate: Ext4,
}

/// Evaluate ALL in-row LogUp slots for `chip` from a single row's `main` and `aux_digests` values.
/// Guaranteed length == `chip.num_logup_slots()`.
pub fn eval_chip_logup_slots(
    chip: ChipKind,
    main: &[Ext4],
    digs: &[Ext4],
    alpha: Ext4,
    beta: Ext4,
) -> Vec<SlotEval> {
    let z = Ext4::ZERO;
    let one = Ext4::ONE;
    match chip {
        ChipKind::TypeTable => {
            // digs = [d_self, d_arg0, d_arg1]
            let active = main[type_cols::ACTIVE];
            let tid = main[type_cols::TYPE_ID];
            let is_fun = main[type_cols::IS_FUN];
            let a0 = main[type_cols::ARG0];
            let a1 = main[type_cols::ARG1];
            let has0 = main[type_cols::HAS_ARG0];
            let has1 = main[type_cols::HAS_ARG1];
            let bmult = main[type_cols::BUS_MULT];
            let fmult = main[type_cols::FUN_MULT];
            vec![
                // Slot 0: PROVIDE TypeDigest(type_id, d_self)
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[tid, digs[0]], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
                // Slot 1: PROVIDE FunType(type_id, arg0, arg1)
                SlotEval {
                    bus: BusId::FunType,
                    denom: rlc_tuple(BusId::FunType, &[tid, a0, a1], alpha, beta),
                    mult: fmult,
                    gate: is_fun,
                },
                // Slot 2: CONSUME TypeDigest(arg0, d_arg0)
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a0, digs[1]], alpha, beta),
                    mult: -has0,
                    gate: has0,
                },
                // Slot 3: CONSUME TypeDigest(arg1, d_arg1)
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a1, digs[2]], alpha, beta),
                    mult: -has1,
                    gate: has1,
                },
            ]
        }
        ChipKind::TermTable => {
            // digs = [d_self, d_ty, d_arg0, d_arg1]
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

            // For Comb: FunType(func_ty, arg_ty, res_ty). For Abs: FunType(res_ty, binder_ty, body_ty).
            // Since is_comb and is_abs are mutually exclusive, we select cleanly at degree <= 2?
            // Keep slot denominators degree <= 1 by using two dedicated FunType slots (5 & 6)
            // or splitting child slots:
            // Wait: we have 7 slots:
            //   0: PROVIDE TermDigest(term_id, d_self, ty_id)
            //   1: PROVIDE TermStruct(term_id, tag_num, arg0, arg1)
            //   2: CONSUME TypeDigest(ty_id, d_ty) [gate: active]
            //   3: CONSUME TermDigest(arg0, d_arg0, func_ty) [gate: is_comb]
            //   4: CONSUME TermDigest(arg1, d_arg1, child1_ty) [gate: is_comb + is_abs]
            //      Wait: for Comb arg1 has type arg_ty; for Abs arg1 is body with type func_or_body_ty!
            //      Look! In TermTable, store `child1_ty` = `arg_ty` for Comb and `body_ty` for Abs!
            //      Then `arg_ty` column IS ALWAYS `type_of(arg1)` for BOTH Comb and Abs!
            //      Let's check:
            //      - Comb: func_or_body_ty = func_ty, arg_ty = type(arg1) = arg_ty, ty_id = res_ty -> FunType(func_or_body_ty, arg_ty, ty_id)!
            //      - Abs:  arg0 = binder_ty, arg_ty = type(arg1) = body_ty, ty_id = res_ty -> FunType(ty_id, arg0, arg_ty)!
            //   5: CONSUME TypeDigest(arg0, d_arg0) [gate: is_abs]  (binder_ty digest!)
            //   6: CONSUME FunType(ft_id, ft_dom, ft_cod) -> wait: if we need Comb and Abs separate for degree 1,
            //      let's check! In Comb: ft_id=fb_ty, ft_dom=arg_ty, ft_cod=ty; in Abs: ft_id=ty, ft_dom=a0, ft_cod=arg_ty.
            //      Wait: is_comb * fb_ty + is_abs * ty has degree 2, and q * denom would be degree 3!
            //      Degree 3 IS <= 3 and fits in NUM_QUOTIENT_CHUNKS = 3!
            //      Let's verify: q has degree 1, denom has degree 2 -> q * denom has degree 3!
            //      YES! Quotient degree <= 3*N - N = 2*N < 3*N!
            let is_comb_or_abs = is_comb + is_abs;
            let ft_id = is_comb * fb_ty + is_abs * ty;
            let ft_dom = is_comb * arg_ty + is_abs * a0;
            let ft_cod = is_comb * ty + is_abs * arg_ty;

            vec![
                // Slot 0: PROVIDE TermDigest(term_id, d_self, ty_id)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[tid, digs[0], ty], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
                // Slot 1: PROVIDE TermStruct(term_id, tag_num, arg0, arg1)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(BusId::TermStruct, &[tid, tag, a0, a1], alpha, beta),
                    mult: smult,
                    gate: active,
                },
                // Slot 2: CONSUME TypeDigest(ty_id, d_ty)
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[ty, digs[1]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // Slot 3: CONSUME TermDigest(arg0, d_arg0, func_ty) [Comb only]
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[a0, digs[2], fb_ty], alpha, beta),
                    mult: -is_comb,
                    gate: is_comb,
                },
                // Slot 4: CONSUME TermDigest(arg1, d_arg1, arg_ty) [Comb: arg; Abs: body]
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[a1, digs[3], arg_ty], alpha, beta),
                    mult: -is_comb_or_abs,
                    gate: is_comb_or_abs,
                },
                // Slot 5: CONSUME TypeDigest(arg0, d_arg0) [Abs only: binder_ty]
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[a0, digs[2]], alpha, beta),
                    mult: -is_abs,
                    gate: is_abs,
                },
                // Slot 6: CONSUME FunType [Comb: func_ty == Fun(arg_ty, res_ty); Abs: res_ty == Fun(binder_ty, body_ty)]
                SlotEval {
                    bus: BusId::FunType,
                    denom: rlc_tuple(BusId::FunType, &[ft_id, ft_dom, ft_cod], alpha, beta),
                    mult: -is_comb_or_abs,
                    gate: is_comb_or_abs,
                },
            ]
        }
        ChipKind::EqTable => {
            let active = main[eq_cols::ACTIVE];
            let eq_id = main[eq_cols::EQ_TERM_ID];
            let app_id = main[eq_cols::EQ_APP_ID];
            let eqc_id = main[eq_cols::EQ_CONST_ID];
            let lhs = main[eq_cols::LHS_ID];
            let rhs = main[eq_cols::RHS_ID];
            let emult = main[eq_cols::EQ_MULT];
            vec![
                // Slot 0: PROVIDE EqTerm(eq_term_id, lhs_id, rhs_id)
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[eq_id, lhs, rhs], alpha, beta),
                    mult: emult,
                    gate: active,
                },
                // Slot 1: CONSUME TermStruct(eq_term_id, TAG_COMB, eq_app_id, rhs_id)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[eq_id, Ext4::from_u32(TAG_COMB), app_id, rhs],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                // Slot 2: CONSUME TermStruct(eq_app_id, TAG_COMB, eq_const_id, lhs_id)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[app_id, Ext4::from_u32(TAG_COMB), eqc_id, lhs],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
                // Slot 3: CONSUME TermStruct(eq_const_id, TAG_CONST, CONST_EQ_ID, 0)
                SlotEval {
                    bus: BusId::TermStruct,
                    denom: rlc_tuple(
                        BusId::TermStruct,
                        &[
                            eqc_id,
                            Ext4::from_u32(TAG_CONST),
                            Ext4::from_u32(CONST_EQ_ID),
                            z,
                        ],
                        alpha,
                        beta,
                    ),
                    mult: -active,
                    gate: active,
                },
            ]
        }
        ChipKind::HypSetTable => {
            // digs = [d_self, d_head, d_tail]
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
            let omult = main[hyp_cols::OP_MULT];
            let is_node = is_empty + is_cons;
            vec![
                // Slot 0: PROVIDE HypDigest(set_id, d_self)
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[set_id, digs[0]], alpha, beta),
                    mult: dmult,
                    gate: is_node,
                },
                // Slot 1: CONSUME TermDigest(head_term, d_head, TY_BOOL_ID) [every hypothesis is bool!]
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(
                        BusId::TermDigest,
                        &[head, digs[1], Ext4::from_u32(TY_BOOL_ID)],
                        alpha,
                        beta,
                    ),
                    mult: -is_cons,
                    gate: is_cons,
                },
                // Slot 2: CONSUME HypDigest(tail_set, d_tail)
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[tail, digs[2]], alpha, beta),
                    mult: -is_cons,
                    gate: is_cons,
                },
                // Slot 3: PROVIDE HypOp(op_tag, lhs_id, rhs_id, res_id)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(BusId::HypOp, &[op_tag, lhs, rhs, res], alpha, beta),
                    mult: omult,
                    gate: is_op,
                },
            ]
        }
        ChipKind::SortClassTable => {
            // digs = [d_ty]
            let active = main[sort_cols::ACTIVE];
            let wid = main[sort_cols::WITNESS_ID];
            let ty = main[sort_cols::TYPE_ID];
            let sid = main[sort_cols::SORT_ID];
            let bmult = main[sort_cols::BUS_MULT];
            vec![
                // Slot 0: CONSUME TypeDigest(type_id, d_ty)
                SlotEval {
                    bus: BusId::TypeDigest,
                    denom: rlc_tuple(BusId::TypeDigest, &[ty, digs[0]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // Slot 1: PROVIDE SortCheck(witness_id, type_id, sort_id)
                SlotEval {
                    bus: BusId::SortCheck,
                    denom: rlc_tuple(BusId::SortCheck, &[wid, ty, sid], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
            ]
        }
        ChipKind::SubstTable => {
            // digs = [d_src, d_dst]
            let active = main[subst_cols::ACTIVE];
            let sid = main[subst_cols::SUBST_ID];
            let ktag = main[subst_cols::KIND_TAG];
            let src = main[subst_cols::SRC_TERM];
            let dst = main[subst_cols::DST_TERM];
            let aux = main[subst_cols::AUX_PARAM];
            let sty = main[subst_cols::SRC_TY];
            let dty = main[subst_cols::DST_TY];
            let bmult = main[subst_cols::BUS_MULT];
            vec![
                // Slot 0: PROVIDE SubstRel(subst_id, kind_tag, src_term, dst_term, aux_param)
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(BusId::SubstRel, &[sid, ktag, src, dst, aux], alpha, beta),
                    mult: bmult,
                    gate: active,
                },
                // Slot 1: CONSUME TermDigest(src_term, d_src, src_ty)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[src, digs[0], sty], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // Slot 2: CONSUME TermDigest(dst_term, d_dst, dst_ty)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[dst, digs[1], dty], alpha, beta),
                    mult: -active,
                    gate: active,
                },
            ]
        }
        ChipKind::ComputeTable => {
            let is_cr = main[compute_cols::IS_CALLRET];
            let tr = main[compute_cols::TRACE_ID];
            let fid = main[compute_cols::FN_ID];
            let lhs = main[compute_cols::AUX0];
            let rhs = main[compute_cols::AUX1];
            let bmult = main[compute_cols::BRIDGE_MULT];
            vec![
                // Slot 0: PROVIDE ComputeBridge(trace_id, fn_id, lhs_term_id, rhs_term_id)
                SlotEval {
                    bus: BusId::ComputeBridge,
                    denom: rlc_tuple(BusId::ComputeBridge, &[tr, fid, lhs, rhs], alpha, beta),
                    mult: bmult,
                    gate: is_cr,
                },
            ]
        }
        ChipKind::ProofRuleTable => {
            // digs = [d_hyps, d_concl]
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

            // Structural TermStruct slot 1 (MK_COMB: eq_lhs = COMB(p1_lhs, p2_lhs);
            //                               ABS:     eq_lhs = ABS(aux2 /*var_ty*/, aux3 /*closed_lhs*/);
            //                               BETA:    eq_lhs = COMB(aux3 /*lam*/, aux4 /*arg*/))
            let ts1_term = eq_lhs;
            let ts1_tag = (r_mk_comb + r_beta) * Ext4::from_u32(TAG_COMB)
                + r_abs * Ext4::from_u32(TAG_ABS);
            let ts1_a0 = r_mk_comb * p1_lhs + r_abs * aux2 + r_beta * aux3;
            let ts1_a1 = r_mk_comb * p2_lhs + r_abs * aux3 + r_beta * aux4;

            // Structural TermStruct slot 2 (MK_COMB: eq_rhs = COMB(p1_rhs, p2_rhs);
            //                               ABS:     eq_rhs = ABS(aux2 /*var_ty*/, aux4 /*closed_rhs*/);
            //                               BETA:    aux3 /*lam*/ = ABS(aux1 /*binder_ty*/, p1_lhs /*body*/))
            let ts2_term = (r_mk_comb + r_abs) * eq_rhs + r_beta * aux3;
            let ts2_tag = r_mk_comb * Ext4::from_u32(TAG_COMB)
                + (r_abs + r_beta) * Ext4::from_u32(TAG_ABS);
            let ts2_a0 = r_mk_comb * p1_rhs + r_abs * aux2 + r_beta * aux1;
            let ts2_a1 = r_mk_comb * p2_rhs + r_abs * aux4 + r_beta * p1_lhs;

            // SubstRel slot (BETA: OpenBVar(body=p1_lhs, dst=eq_rhs, arg=aux4);
            //                INST_TYPE: TypeInst(src=p1_c, dst=concl_id, aux=aux3);
            //                INST: TermSubst(src=p1_c, dst=concl_id, aux=aux3))
            let sub_id = r_beta * aux2 + (r_inst_type + r_inst) * aux1;
            let sub_kind = r_beta * one
                + r_inst * Ext4::from_u32(3)
                + r_inst_type * Ext4::from_u32(4);
            let sub_src = r_beta * p1_lhs + (r_inst_type + r_inst) * p1_c;
            let sub_dst = r_beta * eq_rhs + (r_inst_type + r_inst) * concl_id;
            let sub_aux = r_beta * aux4 + (r_inst_type + r_inst) * aux3;

            // Secondary HypOp slot (for DEDUCT_ANTISYM's 2 removals: Remove(p1_h, p2_c) = aux1,
            //                       or Remove(p2_h, p1_c) = aux2):
            // Slot 8 covers primary HypOp (Union/Singleton/NotFv);
            // Slot 9 covers Remove(p1_h, p2_c, aux1) for DEDUCT_ANTISYM;
            // Slot 10 covers Remove(p2_h, p1_c, aux2) for DEDUCT_ANTISYM!
            // Let's keep 16 slots cleanly:
            vec![
                // 0: PROVIDE Theorem(thm_id, hyps_id, concl_id)
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[thm_id, hyps_id, concl_id], alpha, beta),
                    mult: thm_mult,
                    gate: active,
                },
                // 1: CONSUME TermDigest(concl_id, d_concl, concl_ty)
                SlotEval {
                    bus: BusId::TermDigest,
                    denom: rlc_tuple(BusId::TermDigest, &[concl_id, digs[1], concl_ty], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // 2: CONSUME HypDigest(hyps_id, d_hyps)
                SlotEval {
                    bus: BusId::HypDigest,
                    denom: rlc_tuple(BusId::HypDigest, &[hyps_id, digs[0]], alpha, beta),
                    mult: -active,
                    gate: active,
                },
                // 3: CONSUME Theorem(prem1_id, prem1_h, prem1_c)
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[p1_id, p1_h, p1_c], alpha, beta),
                    mult: -has_p1,
                    gate: has_p1,
                },
                // 4: CONSUME Theorem(prem2_id, prem2_h, prem2_c)
                SlotEval {
                    bus: BusId::Theorem,
                    denom: rlc_tuple(BusId::Theorem, &[p2_id, p2_h, p2_c], alpha, beta),
                    mult: -has_p2,
                    gate: has_p2,
                },
                // 5: CONSUME EqTerm(concl_id, eq_lhs, eq_rhs)
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[concl_id, eq_lhs, eq_rhs], alpha, beta),
                    mult: -has_ceq,
                    gate: has_ceq,
                },
                // 6: CONSUME EqTerm(prem1_c, p1_lhs, p1_rhs)
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[p1_c, p1_lhs, p1_rhs], alpha, beta),
                    mult: -has_p1eq,
                    gate: has_p1eq,
                },
                // 7: CONSUME EqTerm(prem2_c, p2_lhs, p2_rhs)
                SlotEval {
                    bus: BusId::EqTerm,
                    denom: rlc_tuple(BusId::EqTerm, &[p2_c, p2_lhs, p2_rhs], alpha, beta),
                    mult: -has_p2eq,
                    gate: has_p2eq,
                },
                // 8: CONSUME HypOp #1 (Union / Singleton / NotFv)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[hop_tag, hop_lhs, hop_rhs, hop_res],
                        alpha,
                        beta,
                    ),
                    mult: -has_hop1,
                    gate: has_hop1,
                },
                // 9: CONSUME HypOp #2 (DEDUCT_ANTISYM Remove(p1_h, p2_c) -> aux1)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[Ext4::from_u32(3), p1_h, p2_c, aux1],
                        alpha,
                        beta,
                    ),
                    mult: -has_hop2,
                    gate: has_hop2,
                },
                // 10: CONSUME HypOp #3 (DEDUCT_ANTISYM Remove(p2_h, p1_c) -> aux2)
                SlotEval {
                    bus: BusId::HypOp,
                    denom: rlc_tuple(
                        BusId::HypOp,
                        &[Ext4::from_u32(3), p2_h, p1_c, aux2],
                        alpha,
                        beta,
                    ),
                    mult: -r_deduct,
                    gate: r_deduct,
                },
                // 11: CONSUME TermStruct #1 (MK_COMB / ABS / BETA)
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
                // 12: CONSUME TermStruct #2 (MK_COMB / ABS / BETA)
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
                // 13: CONSUME SubstRel (BETA / INST_TYPE / INST)
                SlotEval {
                    bus: BusId::SubstRel,
                    denom: rlc_tuple(
                        BusId::SubstRel,
                        &[sub_id, sub_kind, sub_src, sub_dst, sub_aux],
                        alpha,
                        beta,
                    ),
                    mult: -has_subst,
                    gate: has_subst,
                },
                // 14: CONSUME ComputeBridge(trace_id=aux1, fn_id=aux2, eq_lhs, eq_rhs) [COMPUTE_EVAL]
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
                // 15: PROVIDE PublicExport(d_hyps, d_concl) OR PublicAxiom(d_concl)!
                // Wait: what if a step is BOTH an AXIOM AND exported?!
                // Good catch! Let's NOT share slot 15 between PublicExport and PublicAxiom;
                // let's make ProofRuleTable have 17 slots (15 = PublicExport, 16 = PublicAxiom)!
                SlotEval {
                    bus: BusId::PublicExport,
                    denom: rlc_tuple(BusId::PublicExport, &[digs[0], digs[1]], alpha, beta),
                    mult: is_exp,
                    gate: is_exp,
                },
                // 16: PROVIDE PublicAxiom(d_concl) [MANDATORY on EVERY r_axiom == 1 row!]
                SlotEval {
                    bus: BusId::PublicAxiom,
                    denom: rlc_tuple(BusId::PublicAxiom, &[digs[1]], alpha, beta),
                    mult: r_axiom,
                    gate: r_axiom,
                },
            ]
        }
    }
}
