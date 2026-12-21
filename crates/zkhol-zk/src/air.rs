use zkhol_field::{BabyBear, Ext4};
use zkhol_ir::{
    ChipKind, compute_cols, hyp_cols, proof_cols, sort_cols, subst_cols, term_cols, type_cols,
};

/// Maximum quotient polynomial degree multiple: Q(X) = Q_0(X) + X^n Q_1(X) + X^{2n} Q_2(X).
/// Supports all-row constraints up to degree 3 and transition constraints up to degree 2.
pub const NUM_QUOTIENT_CHUNKS: usize = 3;

/// Number of BabyBear columns in the LogUp auxiliary trace:
///   - cols 0..4: `num(x) ∈ F_{p^4}` (signed multiplicity)
///   - cols 4..8: `den(x) ∈ F_{p^4}` (RLC denominator, 1 on padding rows)
///   - cols 8..12: `phi(x) ∈ F_{p^4}` (running partial sum)
pub const LOGUP_AUX_COLS: usize = 12;

/// Evaluation context for algebraic constraints at a single point `x ∈ F_{p^4}`
/// (either a coset LDE point during proving or the out-of-domain point `z` during verification).
pub struct ConstraintFolder {
    pub x: Ext4,
    pub g_last: Ext4,
    pub inv_zh: Ext4,
    pub inv_first: Ext4,
    pub inv_last: Ext4,
    pub lambda: Ext4,
    pub lambda_pow: Ext4,
    pub acc: Ext4,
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

    #[inline]
    fn push_term(&mut self, term: Ext4) {
        self.acc += self.lambda_pow * term;
        self.lambda_pow *= self.lambda;
    }

    /// Constraint that must vanish on ALL rows `i ∈ 0..n` (degree <= 3).
    #[inline]
    pub fn assert_zero_everywhere(&mut self, c: Ext4) {
        self.push_term(c * self.inv_zh);
    }

    /// Constraint that must vanish on all transition rows `i ∈ 0..n-1` (degree <= 2).
    #[inline]
    pub fn assert_zero_transition(&mut self, c: Ext4) {
        let term = c * (self.x - self.g_last) * self.inv_zh;
        self.push_term(term);
    }

    /// Constraint that must vanish on the FIRST row `x = 1` (degree <= 2).
    #[inline]
    pub fn assert_zero_first_row(&mut self, c: Ext4) {
        self.push_term(c * self.inv_first);
    }

    /// Constraint that must vanish on the LAST row `x = g^{n-1}` (degree <= 2).
    #[inline]
    pub fn assert_zero_last_row(&mut self, c: Ext4) {
        self.push_term(c * self.inv_last);
    }

    #[inline]
    pub fn assert_bool(&mut self, v: Ext4) {
        self.assert_zero_everywhere(v * (v - Ext4::ONE));
    }
}

/// Evaluate all main-trace AIR constraints for a given `ChipKind` at `(cur, next)`.
pub fn eval_chip_air(
    chip: ChipKind,
    cur: &[Ext4],
    next: &[Ext4],
    f: &mut ConstraintFolder,
) {
    let one = Ext4::ONE;
    match chip {
        ChipKind::TypeTable => {
            let active = cur[type_cols::ACTIVE];
            let next_active = next[type_cols::ACTIVE];
            let type_id = cur[type_cols::TYPE_ID];
            let is_tvar = cur[type_cols::IS_TVAR];
            let is_tcon = cur[type_cols::IS_TCON];

            f.assert_bool(active);
            f.assert_bool(is_tvar);
            f.assert_bool(is_tcon);
            // Active rows must be exactly TVar or TCon
            f.assert_zero_everywhere(active * (is_tvar + is_tcon - one));
            // Inactive padding rows have zero type_id and stay inactive
            f.assert_zero_everywhere((one - active) * type_id);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::TermTable => {
            let active = cur[term_cols::ACTIVE];
            let next_active = next[term_cols::ACTIVE];
            let term_id = cur[term_cols::TERM_ID];
            let b = cur[term_cols::IS_BVAR];
            let fv = cur[term_cols::IS_FVAR];
            let c = cur[term_cols::IS_CONST];
            let cb = cur[term_cols::IS_COMB];
            let ab = cur[term_cols::IS_ABS];

            f.assert_bool(active);
            f.assert_bool(b);
            f.assert_bool(fv);
            f.assert_bool(c);
            f.assert_bool(cb);
            f.assert_bool(ab);
            // One-hot term constructor tag on active rows
            f.assert_zero_everywhere(active * (b + fv + c + cb + ab - one));
            f.assert_zero_everywhere((one - active) * term_id);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::HypSetTable => {
            let active = cur[hyp_cols::ACTIVE];
            let next_active = next[hyp_cols::ACTIVE];
            let set_id = cur[hyp_cols::SET_ID];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * set_id);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::SortClassTable => {
            let active = cur[sort_cols::ACTIVE];
            let next_active = next[sort_cols::ACTIVE];
            let wid = cur[sort_cols::WITNESS_ID];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * wid);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::SubstTable => {
            let active = cur[subst_cols::ACTIVE];
            let next_active = next[subst_cols::ACTIVE];
            let sid = cur[subst_cols::SUBST_ID];
            f.assert_bool(active);
            f.assert_zero_everywhere((one - active) * sid);
            f.assert_zero_transition((one - active) * next_active);
        }
        ChipKind::ProofRuleTable => {
            let active = cur[proof_cols::ACTIVE];
            let next_active = next[proof_cols::ACTIVE];
            let thm_id = cur[proof_cols::THM_ID];
            let concl_id = cur[proof_cols::CONCL_ID];
            let prem2_c = cur[proof_cols::PREM2_C];
            let eq_lhs = cur[proof_cols::EQ_LHS];
            let eq_rhs = cur[proof_cols::EQ_RHS];
            let aux1 = cur[proof_cols::AUX1];
            let aux2 = cur[proof_cols::AUX2];
            let thm_mult = cur[proof_cols::THM_MULT];
            let is_exp = cur[proof_cols::IS_EXPORTED];
            let is_refl = cur[proof_cols::IS_REFL];
            let is_eqmp = cur[proof_cols::IS_EQMP];

            f.assert_bool(active);
            f.assert_bool(is_exp);
            f.assert_bool(is_refl);
            f.assert_bool(is_eqmp);
            // Padding safety
            f.assert_zero_everywhere((one - active) * thm_id);
            f.assert_zero_everywhere((one - active) * is_exp);
            f.assert_zero_everywhere((one - active) * thm_mult);
            f.assert_zero_transition((one - active) * next_active);
            // REFL algebraic invariants: `|- t = t`
            f.assert_zero_everywhere(is_refl * (eq_lhs - eq_rhs));
            f.assert_zero_everywhere(is_refl * (eq_lhs - aux1));
            // EQ_MP algebraic invariants: prem2 conclusion == LHS of prem1, concl == RHS
            f.assert_zero_everywhere(is_eqmp * (prem2_c - aux1));
            f.assert_zero_everywhere(is_eqmp * (concl_id - aux2));
        }
        ChipKind::ComputeTable => {
            let active = cur[compute_cols::ACTIVE];
            let next_active = next[compute_cols::ACTIVE];
            let trace_id = cur[compute_cols::TRACE_ID];
            let arg0 = cur[compute_cols::ARG0];
            let arg1 = cur[compute_cols::ARG1];
            let out = cur[compute_cols::OUT];
            let aux0 = cur[compute_cols::AUX0];
            let aux1 = cur[compute_cols::AUX1];
            let is_cr = cur[compute_cols::IS_CALLRET];
            let is_add = cur[compute_cols::IS_ADD];
            let is_sub = cur[compute_cols::IS_SUB];
            let is_mul = cur[compute_cols::IS_MUL];
            let is_divmod = cur[compute_cols::IS_DIVMOD];
            let is_eq = cur[compute_cols::IS_EQ];

            f.assert_bool(active);
            f.assert_bool(is_cr);
            f.assert_bool(is_add);
            f.assert_bool(is_sub);
            f.assert_bool(is_mul);
            f.assert_bool(is_divmod);
            f.assert_bool(is_eq);
            f.assert_zero_everywhere((one - active) * trace_id);
            f.assert_zero_transition((one - active) * next_active);

            // Coprocessor arithmetic soundness (all degree <= 3!):
            // Add: arg0 + arg1 == out
            f.assert_zero_everywhere(is_add * (arg0 + arg1 - out));
            // Mul: arg0 * arg1 == out
            f.assert_zero_everywhere(is_mul * (arg0 * arg1 - out));
            // Sub (HOL monus): aux0 is borrow bit in {0, 1};
            //   if borrow == 0: arg0 - arg1 == out
            //   if borrow == 1: out == 0
            f.assert_zero_everywhere(is_sub * aux0 * (aux0 - one));
            f.assert_zero_everywhere(is_sub * (one - aux0) * (arg0 - arg1 - out));
            f.assert_zero_everywhere(is_sub * aux0 * out);
            // Div / Mod: arg0 == quot(aux0) * arg1 + rem(aux1)
            f.assert_zero_everywhere(is_divmod * (aux0 * arg1 + aux1 - arg0));
            // Eq: out ∈ {0, 1}, out * (arg0 - arg1) == 0, and (arg0 - arg1)*aux0 + out == 1
            f.assert_zero_everywhere(is_eq * out * (out - one));
            f.assert_zero_everywhere(is_eq * out * (arg0 - arg1));
            f.assert_zero_everywhere(is_eq * ((arg0 - arg1) * aux0 + out - one));
        }
    }
}

/// Evaluate LogUp running-sum auxiliary trace constraints (degree 2):
///   - First row: `phi(1) == 0`
///   - Transition rows `0..n-1`: `(phi(g*x) - phi(x)) * den(x) - num(x) == 0`
///   - Last row `x = g^{n-1}`: `(claimed_sum - phi(x)) * den(x) - num(x) == 0`
pub fn eval_logup_air(
    cur_aux: &[Ext4],
    next_aux: &[Ext4],
    claimed_sum: Ext4,
    f: &mut ConstraintFolder,
) {
    let pack = |s: &[Ext4], off: usize| -> Ext4 {
        // Reconstruct F_{p^4} element from 4 base-column openings evaluated at x ∈ F_{p^4}:
        //   E(x) = c0(x) + c1(x)*X + c2(x)*X^2 + c3(x)*X^3
        // Note: basis elements of F_{p^4} are 1, X, X^2, X^3:
        let x1 = Ext4::new(BabyBear::ZERO, BabyBear::ONE, BabyBear::ZERO, BabyBear::ZERO);
        let x2 = Ext4::new(BabyBear::ZERO, BabyBear::ZERO, BabyBear::ONE, BabyBear::ZERO);
        let x3 = Ext4::new(BabyBear::ZERO, BabyBear::ZERO, BabyBear::ZERO, BabyBear::ONE);
        s[off] + s[off + 1] * x1 + s[off + 2] * x2 + s[off + 3] * x3
    };

    let num = pack(cur_aux, 0);
    let den = pack(cur_aux, 4);
    let phi = pack(cur_aux, 8);
    let next_phi = pack(next_aux, 8);

    f.assert_zero_first_row(phi);
    f.assert_zero_transition((next_phi - phi) * den - num);
    f.assert_zero_last_row((claimed_sum - phi) * den - num);
}
