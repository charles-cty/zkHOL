mod relations;

use zkhol_field::{AirField, BabyBear, Ext4};
use crate::{
    ChipKind, EMPTY_HYPS_ID, SlotEval, TAG_ABS, TAG_BVAR, TAG_COMB, TAG_CONST, TAG_FVAR,
    TY_BOOL_ID, byte_cols, compute_cols, eq_cols, eval_chip_logup_slots_into, hash_abs_fields,
    hash_bvar_fields, hash_comb_fields, hash_const_fields, hash_fvar_fields, hash_hyp_cons_fields,
    hash_hyp_empty, hash_tcon_fields, hash_tvar_fields, hyp_cols, proof_cols, sort_cols,
    subst_cols, symbol_fingerprint, term_cols, type_cols,
};

/// Maximum quotient polynomial degree multiple: Q(X) = Q_0(X) + X^n Q_1(X) + X^{2n} Q_2(X).
/// Supports all-row constraints up to degree 3 and transition constraints up to degree 2.
pub const NUM_QUOTIENT_CHUNKS: usize = 3;

/// Evaluation context for algebraic constraints at a single point `x ∈ F_{p^4}`
/// (either a coset LDE point during proving or the out-of-domain point `z` during verification).
pub struct ConstraintFolder<E = Ext4> {
    pub x: E,
    pub g_last: E,
    pub inv_zh: E,
    pub inv_first: E,
    pub inv_last: E,
    pub lambda: E,
    pub lambda_pow: E,
    pub acc: E,
}

impl ConstraintFolder {
    pub fn new(x: Ext4, n: usize, g_last: BabyBear, lambda: Ext4) -> Self {
        let g_last_ext = Ext4::from_base(g_last);
        let zh = x.pow(n as u64) - Ext4::ONE;
        Self {
            x,
            g_last: g_last_ext,
            inv_zh: zh.inv(),
            inv_first: (x - Ext4::ONE).inv(),
            inv_last: (x - g_last_ext).inv(),
            lambda,
            lambda_pow: Ext4::ONE,
            acc: Ext4::ZERO,
        }
    }
}

impl<E: AirField> ConstraintFolder<E> {
    #[inline]
    fn push_term(&mut self, term: E) {
        self.acc += self.lambda_pow * term;
        self.lambda_pow *= self.lambda;
    }

    /// Constraint that must vanish on ALL rows `i ∈ 0..n` (degree <= 3).
    #[inline]
    pub fn assert_zero_everywhere(&mut self, c: E) {
        self.push_term(c * self.inv_zh);
    }

    /// Constraint that must vanish on all transition rows `i ∈ 0..n-1` (degree <= 2).
    #[inline]
    pub fn assert_zero_transition(&mut self, c: E) {
        let term = c * (self.x - self.g_last) * self.inv_zh;
        self.push_term(term);
    }

    /// Constraint that must vanish on the FIRST row `x = 1` (degree <= 2).
    #[inline]
    pub fn assert_zero_first_row(&mut self, c: E) {
        self.push_term(c * self.inv_first);
    }

    /// Constraint that must vanish on the LAST row `x = g^{n-1}` (degree <= 2).
    #[inline]
    pub fn assert_zero_last_row(&mut self, c: E) {
        self.push_term(c * self.inv_last);
    }

    #[inline]
    pub fn assert_bool(&mut self, v: E) {
        self.assert_zero_everywhere(v * (v - E::from_u32(1)));
    }
}

/// Pack 4 base-column openings at `x ∈ F_{p^4}` into a single `F_{p^4}` evaluation.
#[inline]
fn pack_ext4(s: &[Ext4], off: usize) -> Ext4 {
    let x1 = Ext4::new(
        BabyBear::ZERO,
        BabyBear::ONE,
        BabyBear::ZERO,
        BabyBear::ZERO,
    );
    let x2 = Ext4::new(
        BabyBear::ZERO,
        BabyBear::ZERO,
        BabyBear::ONE,
        BabyBear::ZERO,
    );
    let x3 = Ext4::new(
        BabyBear::ZERO,
        BabyBear::ZERO,
        BabyBear::ZERO,
        BabyBear::ONE,
    );
    s[off] + s[off + 1] * x1 + s[off + 2] * x2 + s[off + 3] * x3
}

/// Evaluate ALL main-trace AIR constraints, bottom-up canonical AST digest constraints (`H_zeta`),
/// AND in-row algebraically bound LogUp constraints for `chip` at `(cur, next)`!
#[allow(clippy::too_many_arguments)]
pub fn eval_chip_full_air(
    chip: ChipKind,
    cur_main: &[Ext4],
    next_main: &[Ext4],
    cur_aux: &[Ext4],
    next_aux: &[Ext4],
    claimed_sum: Ext4,
    zeta: Ext4,
    alpha: Ext4,
    beta: Ext4,
    f: &mut ConstraintFolder,
) {
    let aux: Vec<_> = (0..chip.num_aux_cols())
        .step_by(4)
        .map(|i| pack_ext4(cur_aux, i))
        .collect();
    let next_phi = pack_ext4(next_aux, chip.num_aux_cols() - 4);
    let mut slots = Vec::with_capacity(chip.num_logup_slots());
    eval_air_with_buf(
        chip,
        cur_main,
        next_main,
        &aux,
        next_phi,
        claimed_sum,
        zeta,
        alpha,
        beta,
        f,
        &mut slots,
    );
}

/// Shared by the scalar verifier and SIMD prover. The auxiliary columns have
/// already been assembled into extension elements in digest/slot/phi order.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn eval_air_with_buf<E: AirField>(
    chip: ChipKind,
    cur_main: &[E],
    next_main: &[E],
    aux: &[E],
    next_phi: E,
    claimed_sum: E,
    zeta: E,
    alpha: E,
    beta: E,
    f: &mut ConstraintFolder<E>,
    slots: &mut Vec<SlotEval<E>>,
) {
    let num_digs = chip.num_aux_digests();
    let num_slots = chip.num_logup_slots();
    // Keep the terminal boundary at weight one. The hiding prover adds
    // its polynomial correction after the shared AIR interpolation.
    let phi = aux[num_digs + num_slots];
    let row_q_sum: E = aux[num_digs..num_digs + num_slots].iter().copied().sum();
    f.assert_zero_last_row(claimed_sum - phi - row_q_sum);
    let cur_digs = &aux[..num_digs];
    eval_chip_main_and_ast_air(chip, cur_main, next_main, cur_digs, zeta, f);

    // 2. In-row LogUp slot binding & running-sum transition constraints:
    //    For every slot j:
    //      - q_j(x) * denom_j(cur_main, cur_digs) - mult_j(cur_main) == 0   (degree <= 3)
    //      - (1 - gate_j(cur_main)) * q_j(x) == 0                           (blocks zero-divisor cheating!)
    //    Running sum phi:
    //      - First row: phi(1) == 0
    //      - Transition rows: phi(g*x) - phi(x) - sum_j q_j(x) == 0
    //      - Last row: claimed_sum - phi(g^{n-1}) - sum_j q_j(g^{n-1}) == 0
    eval_chip_logup_slots_into(chip, cur_main, cur_digs, alpha, beta, slots);
    debug_assert_eq!(slots.len(), num_slots);

    let one = E::from_u32(1);
    for (s_idx, slot) in slots.iter().enumerate() {
        let q = aux[num_digs + s_idx];
        f.assert_zero_everywhere(q * slot.denom - slot.mult);
        f.assert_zero_everywhere((one - slot.gate) * q);
    }

    f.assert_zero_first_row(phi);
    f.assert_zero_transition(next_phi - phi - row_q_sum);
}

#[inline(always)]
fn eval_chip_main_and_ast_air<E: AirField>(
    chip: ChipKind,
    cur: &[E],
    next: &[E],
    digs: &[E],
    zeta: E,
    f: &mut ConstraintFolder<E>,
) {
    let one = E::from_u32(1);
    crate::semantics::constrain(chip, cur, next, f);
    match chip {
        ChipKind::TypeTable => {
            let active = cur[type_cols::ACTIVE];
            let next_active = next[type_cols::ACTIVE];
            let tid = cur[type_cols::TYPE_ID];
            let is_tvar = cur[type_cols::IS_TVAR];
            let is_tcon = cur[type_cols::IS_TCON];
            let is_fun = cur[type_cols::IS_FUN];
            let sym_lo = cur[type_cols::SYM_LO];
            let sym_hi = cur[type_cols::SYM_HI];
            let sort_lo = cur[type_cols::SORT_LO];
            let sort_hi = cur[type_cols::SORT_HI];
            let arity = cur[type_cols::ARITY];
            let has0 = cur[type_cols::HAS_ARG0];
            let has1 = cur[type_cols::HAS_ARG1];
            let bmult = cur[type_cols::BUS_MULT];
            let fmult = cur[type_cols::FUN_MULT];

            let (d_self, d_arg0, d_arg1) = (digs[0], digs[1], digs[2]);

            f.assert_bool(active);
            f.assert_bool(is_tvar);
            f.assert_bool(is_tcon);
            f.assert_bool(is_fun);
            f.assert_bool(has0);
            f.assert_bool(has1);

            // Exact one-hot on active rows, zero on padding rows
            f.assert_zero_everywhere(is_tvar + is_tcon - active);
            f.assert_zero_everywhere((one - active) * tid);
            f.assert_zero_everywhere((one - active) * bmult);
            f.assert_zero_everywhere((one - is_fun) * fmult);
            f.assert_zero_everywhere((one - is_tcon) * is_fun);
            f.assert_zero_everywhere((one - is_tcon) * has0);
            f.assert_zero_everywhere((one - is_tcon) * has1);
            f.assert_zero_transition((one - active) * next_active);

            // `is_fun == 1` MUST genuinely be the 2-ary "fun" type constructor!
            let (fun_lo, fun_hi) = symbol_fingerprint("fun");
            f.assert_zero_everywhere(is_fun * (sym_lo - E::from_base(fun_lo)));
            f.assert_zero_everywhere(is_fun * (sym_hi - E::from_base(fun_hi)));
            f.assert_zero_everywhere(is_fun * (arity - E::from_u32(2)));
            f.assert_zero_everywhere(is_fun * (has0 - one));
            f.assert_zero_everywhere(is_fun * (has1 - one));

            // Unused arg digests must be zero so TCon hash is unambiguous
            f.assert_zero_everywhere((one - has0) * d_arg0);
            f.assert_zero_everywhere((one - has1) * d_arg1);

            // Bottom-up Schwartz-Zippel AST hash recurrence `H_zeta(type)` (degree 2!)
            let expected_tvar = hash_tvar_fields(sym_lo, sym_hi, sort_lo, sort_hi, zeta);
            let expected_tcon = hash_tcon_fields(sym_lo, sym_hi, arity, d_arg0, d_arg1, zeta);
            f.assert_zero_everywhere(is_tvar * (d_self - expected_tvar));
            f.assert_zero_everywhere(is_tcon * (d_self - expected_tcon));
            f.assert_zero_everywhere((one - active) * d_self);
        }
        ChipKind::TermTable => {
            let active = cur[term_cols::ACTIVE];
            let next_active = next[term_cols::ACTIVE];
            let tid = cur[term_cols::TERM_ID];
            let b = cur[term_cols::IS_BVAR];
            let fv = cur[term_cols::IS_FVAR];
            let c = cur[term_cols::IS_CONST];
            let cb = cur[term_cols::IS_COMB];
            let ab = cur[term_cols::IS_ABS];
            let tag = cur[term_cols::TAG_NUM];
            let sym_lo = cur[term_cols::SYM_LO];
            let sym_hi = cur[term_cols::SYM_HI];
            let a0 = cur[term_cols::ARG0];
            let bmult = cur[term_cols::BUS_MULT];
            let smult = cur[term_cols::STRUCT_MULT];

            let (d_self, d_ty, d_arg0, d_arg1) = (digs[0], digs[1], digs[2], digs[3]);

            f.assert_bool(active);
            f.assert_bool(b);
            f.assert_bool(fv);
            f.assert_bool(c);
            f.assert_bool(cb);
            f.assert_bool(ab);

            // Exact one-hot on active rows, zero on padding rows
            f.assert_zero_everywhere(b + fv + c + cb + ab - active);
            f.assert_zero_everywhere((one - active) * tid);
            f.assert_zero_everywhere((one - active) * bmult);
            f.assert_zero_everywhere((one - active) * smult);
            f.assert_zero_transition((one - active) * next_active);

            // Bind `tag_num` to one-hot selectors so TermStruct bus tags cannot be spoofed!
            let expected_tag = b * E::from_u32(TAG_BVAR)
                + fv * E::from_u32(TAG_FVAR)
                + c * E::from_u32(TAG_CONST)
                + cb * E::from_u32(TAG_COMB)
                + ab * E::from_u32(TAG_ABS);
            f.assert_zero_everywhere(tag - expected_tag);

            // Bottom-up Schwartz-Zippel AST hash recurrence `H_zeta(term)` (degree 2!)
            f.assert_zero_everywhere(b * (d_self - hash_bvar_fields(d_ty, a0, zeta)));
            f.assert_zero_everywhere(fv * (d_self - hash_fvar_fields(d_ty, sym_lo, sym_hi, zeta)));
            f.assert_zero_everywhere(c * (d_self - hash_const_fields(d_ty, sym_lo, sym_hi, zeta)));
            f.assert_zero_everywhere(cb * (d_self - hash_comb_fields(d_ty, d_arg0, d_arg1, zeta)));
            f.assert_zero_everywhere(ab * (d_self - hash_abs_fields(d_ty, d_arg0, d_arg1, zeta)));
            f.assert_zero_everywhere((one - active) * d_self);
        }
        ChipKind::EqTable => {
            let active = cur[eq_cols::ACTIVE];
            let next_active = next[eq_cols::ACTIVE];
            let eq_id = cur[eq_cols::EQ_TERM_ID];
            let emult = cur[eq_cols::EQ_MULT];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * eq_id);
            f.assert_zero_everywhere((one - active) * emult);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::HypSetTable => {
            let active = cur[hyp_cols::ACTIVE];
            let next_active = next[hyp_cols::ACTIVE];
            let is_empty = cur[hyp_cols::IS_EMPTY];
            let is_cons = cur[hyp_cols::IS_CONS];
            let is_op = cur[hyp_cols::IS_OP];
            let set_id = cur[hyp_cols::SET_ID];
            let dmult = cur[hyp_cols::DIG_MULT];
            let omult = cur[hyp_cols::OP_MULT];

            let (d_self, d_head, d_tail) = (digs[0], digs[1], digs[2]);

            f.assert_bool(active);
            f.assert_bool(is_empty);
            f.assert_bool(is_cons);
            f.assert_bool(is_op);

            // One-hot across {is_empty, is_cons, is_op} on active rows
            f.assert_zero_everywhere(is_empty + is_cons + is_op - active);
            f.assert_zero_everywhere((one - active) * set_id);
            f.assert_zero_everywhere((one - is_empty - is_cons) * dmult);
            f.assert_zero_everywhere((one - is_op) * omult);
            f.assert_zero_transition((one - active) * next_active);

            // Empty set canonical ID check
            f.assert_zero_everywhere(is_empty * (set_id - E::from_u32(EMPTY_HYPS_ID)));

            // Bottom-up Schwartz-Zippel AST hash recurrence `H_zeta(hyps)` (degree 2!)
            f.assert_zero_everywhere(is_empty * (d_self - E::from_ext(hash_hyp_empty())));
            f.assert_zero_everywhere(
                is_cons * (d_self - hash_hyp_cons_fields(d_head, d_tail, zeta)),
            );
            f.assert_zero_everywhere((one - is_empty - is_cons) * d_self);
            relations::hypothesis(cur, next, f);
        }
        ChipKind::SortClassTable => {
            let active = cur[sort_cols::ACTIVE];
            let next_active = next[sort_cols::ACTIVE];
            relations::sort(cur, f);
            let wid = cur[sort_cols::WITNESS_ID];
            let bmult = cur[sort_cols::BUS_MULT];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * wid);
            f.assert_zero_everywhere((one - active) * bmult);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::SubstTable => {
            let active = cur[subst_cols::ACTIVE];
            let next_active = next[subst_cols::ACTIVE];
            relations::substitution(cur, f);
            let sid = cur[subst_cols::SUBST_ID];
            let bmult = cur[subst_cols::BUS_MULT];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * sid);
            f.assert_zero_everywhere((one - active) * bmult);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::ProofRuleTable => {
            let active = cur[proof_cols::ACTIVE];
            let next_active = next[proof_cols::ACTIVE];
            let thm_id = cur[proof_cols::THM_ID];
            let hyps_id = cur[proof_cols::HYPS_ID];
            let concl_id = cur[proof_cols::CONCL_ID];
            let concl_ty = cur[proof_cols::CONCL_TY];

            let r_refl = cur[proof_cols::R_REFL];
            let r_trans = cur[proof_cols::R_TRANS];
            let r_mk_comb = cur[proof_cols::R_MK_COMB];
            let r_abs = cur[proof_cols::R_ABS];
            let r_beta = cur[proof_cols::R_BETA];
            let r_assume = cur[proof_cols::R_ASSUME];
            let r_eqmp = cur[proof_cols::R_EQMP];
            let r_deduct = cur[proof_cols::R_DEDUCT];
            let r_inst_type = cur[proof_cols::R_INST_TYPE];
            let r_inst = cur[proof_cols::R_INST];
            let r_def_const = cur[proof_cols::R_DEF_CONST];
            let r_def_type = cur[proof_cols::R_DEF_TYPE];
            let r_axiom = cur[proof_cols::R_AXIOM];
            let r_compute = cur[proof_cols::R_COMPUTE];

            let p1_h = cur[proof_cols::PREM1_H];
            let p1_c = cur[proof_cols::PREM1_C];
            let p2_h = cur[proof_cols::PREM2_H];
            let p2_c = cur[proof_cols::PREM2_C];

            let eq_lhs = cur[proof_cols::EQ_LHS];
            let eq_rhs = cur[proof_cols::EQ_RHS];
            let p1_lhs = cur[proof_cols::P1_LHS];
            let p1_rhs = cur[proof_cols::P1_RHS];
            let p2_lhs = cur[proof_cols::P2_LHS];
            let p2_rhs = cur[proof_cols::P2_RHS];

            let aux1 = cur[proof_cols::AUX1];
            let aux2 = cur[proof_cols::AUX2];

            let hop_tag = cur[proof_cols::HYP_OP_TAG];
            let hop_lhs = cur[proof_cols::HYP_OP_LHS];
            let hop_rhs = cur[proof_cols::HYP_OP_RHS];
            let hop_res = cur[proof_cols::HYP_OP_RES];

            let thm_mult = cur[proof_cols::THM_MULT];
            let is_exp = cur[proof_cols::IS_EXPORTED];
            let has_p1 = cur[proof_cols::HAS_PREM1];
            let has_p2 = cur[proof_cols::HAS_PREM2];
            let has_ceq = cur[proof_cols::HAS_CONCL_EQ];
            let has_p1eq = cur[proof_cols::HAS_P1_EQ];
            let has_p2eq = cur[proof_cols::HAS_P2_EQ];
            let has_hop1 = cur[proof_cols::HAS_HYP_OP1];
            let has_hop2 = cur[proof_cols::HAS_HYP_OP2];
            let has_ts1 = cur[proof_cols::HAS_TS1];
            let has_ts2 = cur[proof_cols::HAS_TS2];
            let has_subst = cur[proof_cols::HAS_SUBST];

            let empty_h = E::from_u32(EMPTY_HYPS_ID);
            let ty_bool = E::from_u32(TY_BOOL_ID);

            f.assert_bool(active);
            f.assert_bool(is_exp);
            for r in [
                r_refl,
                r_trans,
                r_mk_comb,
                r_abs,
                r_beta,
                r_assume,
                r_eqmp,
                r_deduct,
                r_inst_type,
                r_inst,
                r_def_const,
                r_def_type,
                r_axiom,
                r_compute,
            ] {
                f.assert_bool(r);
            }

            // One-hot rule selector on active rows
            let rule_sum = r_refl
                + r_trans
                + r_mk_comb
                + r_abs
                + r_beta
                + r_assume
                + r_eqmp
                + r_deduct
                + r_inst_type
                + r_inst
                + r_def_const
                + r_def_type
                + r_axiom
                + r_compute;
            f.assert_zero_everywhere(rule_sum - active);

            // Padding safety
            f.assert_zero_everywhere((one - active) * thm_id);
            f.assert_zero_transition(next_active * (next[proof_cols::THM_ID] - thm_id - one));
            f.assert_zero_everywhere((one - active) * thm_mult);
            f.assert_zero_everywhere((one - active) * is_exp);
            f.assert_zero_transition((one - active) * next_active);

            // Every theorem's conclusion must have type `bool`!
            f.assert_zero_everywhere(active * (concl_ty - ty_bool));

            // Exact algebraic binding of every slot activation flag to the rule selectors!
            // Prover CANNOT turn off a premise/equality/HypOp/TermStruct/Subst lookup!
            f.assert_zero_everywhere(
                has_p1
                    - (r_trans
                        + r_mk_comb
                        + r_abs
                        + r_eqmp
                        + r_deduct
                        + r_inst_type
                        + r_inst
                        + r_def_type),
            );
            f.assert_zero_everywhere(has_p2 - (r_trans + r_mk_comb + r_eqmp + r_deduct));
            f.assert_zero_everywhere(
                has_ceq
                    - (r_refl
                        + r_trans
                        + r_mk_comb
                        + r_abs
                        + r_beta
                        + r_deduct
                        + r_def_const
                        + r_def_type
                        + r_compute),
            );
            f.assert_zero_everywhere(has_p1eq - (r_trans + r_mk_comb + r_abs + r_eqmp));
            f.assert_zero_everywhere(has_p2eq - (r_trans + r_mk_comb));
            f.assert_zero_everywhere(
                has_hop1 - (r_trans + r_mk_comb + r_abs + r_assume + r_eqmp + r_deduct),
            );
            f.assert_zero_everywhere(has_hop2 - r_deduct);
            f.assert_zero_everywhere(has_ts1 - (r_mk_comb + r_abs + r_beta));
            f.assert_zero_everywhere(has_ts2 - (r_mk_comb + r_abs + r_beta));
            f.assert_zero_everywhere(has_subst - (r_beta + r_inst_type + r_inst));

            // ---- Rule-specific algebraic soundness constraints (all degree <= 2!) ----

            // 1. REFL: `|- t = t` with empty hyps
            f.assert_zero_everywhere(r_refl * (hyps_id - empty_h));
            f.assert_zero_everywhere(r_refl * (eq_lhs - eq_rhs));

            // 2. TRANS: `G1 |- s = t`, `G2 |- t = u` ==> `G1 U G2 |- s = u`
            f.assert_zero_everywhere(r_trans * (p1_rhs - p2_lhs));
            f.assert_zero_everywhere(r_trans * (eq_lhs - p1_lhs));
            f.assert_zero_everywhere(r_trans * (eq_rhs - p2_rhs));

            // 3. MK_COMB: `G1 |- f = g`, `G2 |- x = y` ==> `G1 U G2 |- f x = g y`
            // (eq_lhs = COMB(p1_lhs, p2_lhs) and eq_rhs = COMB(p1_rhs, p2_rhs) enforced via TermStruct slots 11 & 12!)

            // 4. ABS: `G |- s = t` (v not free in G) ==> `G |- (\v. s) = (\v. t)`
            f.assert_zero_everywhere(r_abs * (hyps_id - p1_h));
            f.assert_zero_everywhere(r_abs * (hop_tag - E::from_u32(4))); // NotFv
            f.assert_zero_everywhere(r_abs * (hop_lhs - p1_h));
            f.assert_zero_everywhere(r_abs * (hop_rhs - aux1));
            f.assert_zero_everywhere(r_abs * (hop_res - empty_h));

            // 5. BETA: `|- (\x. body) arg = body[arg/0]` with empty hyps
            // (eq_lhs = COMB(lam, arg), lam = ABS(bty, body), OpenBVar(body, eq_rhs, arg) enforced via slots 11, 12, 13!)
            f.assert_zero_everywhere(r_beta * (hyps_id - empty_h));

            // 6. ASSUME: `{p} |- p`
            f.assert_zero_everywhere(r_assume * (hop_tag - E::from_u32(1))); // Singleton
            f.assert_zero_everywhere(r_assume * (hop_lhs - empty_h));
            f.assert_zero_everywhere(r_assume * (hop_rhs - concl_id));
            f.assert_zero_everywhere(r_assume * (hop_res - hyps_id));

            // 7. EQ_MP: `G1 |- p = q`, `G2 |- p` ==> `G1 U G2 |- q`
            f.assert_zero_everywhere(r_eqmp * (p1_lhs - p2_c));
            f.assert_zero_everywhere(r_eqmp * (concl_id - p1_rhs));

            // 8. DEDUCT_ANTISYM: `G1 |- p`, `G2 |- q` ==> `(G1 \ {q}) U (G2 \ {p}) |- p = q`
            f.assert_zero_everywhere(r_deduct * (eq_lhs - p1_c));
            f.assert_zero_everywhere(r_deduct * (eq_rhs - p2_c));
            f.assert_zero_everywhere(r_deduct * (hop_tag - E::from_u32(2))); // Union
            f.assert_zero_everywhere(r_deduct * (hop_lhs - aux1));
            f.assert_zero_everywhere(r_deduct * (hop_rhs - aux2));
            f.assert_zero_everywhere(r_deduct * (hop_res - hyps_id));

            // Common Union HypOp binding for TRANS / MK_COMB / EQ_MP
            let is_bin_union = r_trans + r_mk_comb + r_eqmp;
            f.assert_zero_everywhere(is_bin_union * (hop_tag - E::from_u32(2)));
            f.assert_zero_everywhere(is_bin_union * (hop_lhs - p1_h));
            f.assert_zero_everywhere(is_bin_union * (hop_rhs - p2_h));
            f.assert_zero_everywhere(is_bin_union * (hop_res - hyps_id));

            // 9. Empty-hyp rules: DEF_CONST, DEF_TYPE, AXIOM, COMPUTE_EVAL
            let is_empty_hyp_ext = r_def_const + r_def_type + r_axiom + r_compute;
            f.assert_zero_everywhere(is_empty_hyp_ext * (hyps_id - empty_h));
            f.assert_zero_everywhere(r_def_type * (p1_h - empty_h));
            f.assert_zero_everywhere((one - r_def_type) * digs[2]);
        }
        ChipKind::ComputeTable => {
            let active = cur[compute_cols::ACTIVE];
            let next_active = next[compute_cols::ACTIVE];
            let trace_id = cur[compute_cols::TRACE_ID];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * trace_id);
            f.assert_zero_transition((one - active) * next_active);
            relations::compute(cur, f);
        }
        ChipKind::ByteTable => {
            let val = cur[byte_cols::VAL];
            let active = cur[byte_cols::ACTIVE];
            let next_active = next[byte_cols::ACTIVE];
            let end = val - E::from_u32(255);
            f.assert_bool(active);
            f.assert_zero_first_row(active - one);
            f.assert_zero_first_row(val);
            f.assert_zero_transition((one - active) * next_active);
            f.assert_zero_transition(next_active * (next[byte_cols::VAL] - val - one));
            f.assert_zero_transition((active - next_active) * end);
            f.assert_zero_last_row(active * end);
            f.assert_zero_everywhere((one - active) * val);
            f.assert_zero_everywhere((one - active) * cur[byte_cols::MULT]);
        }
        _ => {}
    }
}

impl<E: AirField> crate::semantics::Check<E> for ConstraintFolder<E> {
    fn zero(&mut self, x: E) {
        self.assert_zero_everywhere(x);
    }
    fn first(&mut self, x: E) {
        self.assert_zero_first_row(x);
    }
    fn last(&mut self, x: E) {
        self.assert_zero_last_row(x);
    }
    fn transition(&mut self, x: E) {
        self.assert_zero_transition(x);
    }
}
