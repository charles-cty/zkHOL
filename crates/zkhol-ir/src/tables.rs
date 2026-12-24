use serde::{Deserialize, Serialize};

/// Specialized relational SSA chips.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum ChipKind {
    TypeTable = 0,
    TermTable = 1,
    EqTable = 2,
    HypSetTable = 3,
    SortClassTable = 4,
    SubstTable = 5,
    ProofRuleTable = 6,
    ComputeTable = 7,
    ByteTable = 8,
    Rom, Binding, Resolve, TypeImage, HypImage, SortPart, Execution, NatEquation,
    Permutation, FriVerifier, VerifierCode, VerifierGate, VerifierHash,
}

impl ChipKind {
    /// Only these chips have domains in a HOL statement.
    pub const PROGRAM: &'static [Self] = Self::ALL.split_at(Self::Permutation as usize).0;

    pub const ALL: [ChipKind; 22] = [
        ChipKind::TypeTable,
        ChipKind::TermTable,
        ChipKind::EqTable,
        ChipKind::HypSetTable,
        ChipKind::SortClassTable,
        ChipKind::SubstTable,
        ChipKind::ProofRuleTable,
        ChipKind::ComputeTable,
        ChipKind::ByteTable,
        Self::Rom, Self::Binding, Self::Resolve, Self::TypeImage, Self::HypImage,
        Self::SortPart, Self::Execution, Self::NatEquation, Self::Permutation, Self::FriVerifier,
        Self::VerifierCode, Self::VerifierGate, Self::VerifierHash,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ChipKind::TypeTable => "TypeTable",
            ChipKind::TermTable => "TermTable",
            ChipKind::EqTable => "EqTable",
            ChipKind::HypSetTable => "HypSetTable",
            ChipKind::SortClassTable => "SortClassTable",
            ChipKind::SubstTable => "SubstTable",
            ChipKind::ProofRuleTable => "ProofRuleTable",
            ChipKind::ComputeTable => "ComputeTable",
            ChipKind::ByteTable => "ByteTable",
            Self::Rom => "Rom", Self::Binding => "Binding", Self::Resolve => "Resolve",
            Self::TypeImage => "TypeImage", Self::HypImage => "HypImage", Self::SortPart => "SortPart",
            Self::Execution => "Execution", Self::NatEquation => "NatEquation",
            Self::Permutation => "Permutation",
            Self::FriVerifier => "FriVerifier",
            Self::VerifierCode => "VerifierCode",
            Self::VerifierGate => "VerifierGate",
            Self::VerifierHash => "VerifierHash",
        }
    }

    /// Number of F_{p^4} AST digest columns stored in the auxiliary trace for this chip.
    pub const fn num_aux_digests(self) -> usize {
        match self {
            ChipKind::TypeTable => 3,      // d_self, d_arg0, d_arg1
            ChipKind::TermTable => 4,      // d_self, d_ty, d_arg0, d_arg1
            ChipKind::EqTable => 0,        // pure structural TermStruct -> EqTerm
            ChipKind::HypSetTable => 3,    // d_self, d_head, d_tail
            ChipKind::SortClassTable => 1, // d_ty
            ChipKind::SubstTable => 2,     // d_src, d_dst
            ChipKind::ProofRuleTable => 3, // d_hyps, d_concl, d_typedef_premise
            ChipKind::ComputeTable => 0,   // arithmetic + Range8 + ComputeCall + ComputeBridge
            ChipKind::ByteTable => 0,
            _ => 0,
        }
    }

    /// Number of in-row algebraically bound LogUp quotient slots `q_0 .. q_{K-1} ∈ F_{p^4}`.
    pub fn num_logup_slots(self) -> usize {
        let base = match self {
            ChipKind::TypeTable => 4,
            ChipKind::TermTable => 8,
            ChipKind::EqTable => 4,
            ChipKind::HypSetTable => 15,
            ChipKind::SortClassTable => 2,
            ChipKind::SubstTable => 9,
            ChipKind::ProofRuleTable => 21,
            ChipKind::ComputeTable => 7,
            ChipKind::ByteTable => 1,
            _ => 0,
        };
        base + crate::semantics::slot_count(self)
    }

    /// Total BabyBear columns in the auxiliary trace:
    ///   `4 * (num_aux_digests + num_logup_slots + 1 /* phi running sum */)`
    pub fn num_aux_cols(self) -> usize {
        4 * (self.num_aux_digests() + self.num_logup_slots() + 1)
    }

    pub fn col_names(self) -> Vec<String> {
        let names: &[&str] = match self {
            ChipKind::TypeTable => &[
                "active", "type_id", "is_tvar", "is_tcon", "is_fun", "sym_lo", "sym_hi",
                "sort_lo", "sort_hi", "arity", "arg0", "arg1", "has_arg0", "has_arg1",
                "bus_mult", "fun_mult", "sort_id", "shape_mult", "con_id",
            ],
            ChipKind::TermTable => &[
                "active", "term_id", "is_bvar", "is_fvar", "is_const", "is_comb", "is_abs",
                "tag_num", "ty_id", "sym_lo", "sym_hi", "arg0", "arg1", "func_or_body_ty",
                "arg_ty", "fv_fp", "bus_mult", "struct_mult", "variable_mult", "symbol_mult",
            ],
            ChipKind::EqTable => &[
                "active", "eq_term_id", "eq_app_id", "eq_const_id", "lhs_id", "rhs_id", "eq_mult",
            ],
            ChipKind::HypSetTable => &[
                "active", "is_empty", "is_cons", "is_op", "op_tag", "set_id", "head_term",
                "tail_set", "lhs_id", "rhs_id", "res_id", "dig_mult", "struct_mult", "op_mult",
                // Inductive HypOp case selectors (12 mutually exclusive cases)
                "c_sing", "c_u_empty_l", "c_u_empty_r_eq", "c_u_eq", "c_u_lt", "c_u_gt",
                "c_r_empty", "c_r_hit", "c_r_past", "c_r_rec", "c_nfv_empty", "c_nfv_cons",
                // Inductive structural decomposition & byte-range witness columns
                "ha", "ta", "hb", "tb", "sub_res", "diff_b0", "diff_b1",
                "has_hs_a", "has_hs_b", "has_hs_res", "has_sub_op", "has_diff_range",
                "diff_b2", "diff_b3", "var_ty",
            ],
            ChipKind::SortClassTable => &[
                "active", "witness_id", "type_id", "sort_id", "kind_tag",
                "k_top", "k_tvar", "k_arity", "k_conj", "arg0", "arg1", "bus_mult",
                "sym_lo", "sym_hi", "has0", "has1", "ty0", "ty1", "req0", "req1", "w0", "w1", "class", "arity_id",
            ],
            ChipKind::SubstTable => &[
                "active", "subst_id", "kind_tag", "src_term", "dst_term", "aux_param", "depth",
                "src_ty", "dst_ty", "bus_mult",
                // Structural induction selectors: leaf / comb / abs
                "s_leaf", "s_comb", "s_abs",
                // Kind booleans: open_bvar / close_fvar / term_subst / type_inst
                "k_open", "k_close", "k_tsub", "k_tinst",
                // Leaf sub-cases (for OpenBVar / CloseFVar): hit / dec / id
                "leaf_hit", "leaf_dec", "leaf_id",
                // Structural TermStruct witnesses for src & dst
                "src_tag", "src_a0", "src_a1", "dst_tag", "dst_a0", "dst_a1",
                "has_dst_ts", "has_sub0", "has_sub1",
                "src_bvar", "src_fvar", "name_inv", "type_inv", "diff_b0", "diff_b1", "has_diff", "sym_lo", "sym_hi",
            ],
            ChipKind::ProofRuleTable => &[
                "active", "thm_id", "hyps_id", "concl_id", "concl_ty",
                "r_refl", "r_trans", "r_mk_comb", "r_abs", "r_beta", "r_assume", "r_eqmp",
                "r_deduct", "r_inst_type", "r_inst", "r_def_const", "r_def_type", "r_axiom",
                "r_compute",
                "prem1_id", "prem1_h", "prem1_c", "prem2_id", "prem2_h", "prem2_c",
                "eq_lhs", "eq_rhs", "p1_lhs", "p1_rhs", "p2_lhs", "p2_rhs",
                "aux1", "aux2", "aux3", "aux4",
                "hyp_op_tag", "hyp_op_lhs", "hyp_op_rhs", "hyp_op_res",
                "thm_mult", "is_exported", "has_prem1", "has_prem2", "has_concl_eq",
                "has_p1_eq", "has_p2_eq", "has_hyp_op1", "has_hyp_op2", "has_ts1",
                "has_ts2", "has_subst",
                "gap1_0", "gap1_1", "gap1_2", "gap1_3", "gap2_0", "gap2_1", "gap2_2", "gap2_3",
            ],
            ChipKind::ComputeTable => &[
                "active", "trace_id", "step", "call_id", "fn_id", "op_tag",
                "arg0", "arg1", "out", "aux0", "aux1",
                "is_top_bridge", "is_internal_ret", "is_callsite", "bridge_mult",
                "is_add", "is_sub", "is_mul", "is_divmod", "is_div_nz", "is_eq", "is_lt",
                "has_range", "range_val", "rb0", "rb1", "rb2", "rb3",
                "is_mod", "div_inv", "is_const", "is_pair", "is_fst", "is_snd", "is_pair_test",
            ],
            ChipKind::ByteTable => &["active", "val", "mult"],
            Self::VerifierCode | Self::VerifierGate | Self::VerifierHash => {
                return (0..self.num_cols()).map(|i| format!("{}_{}", self.name(), i)).collect();
            }
            Self::Permutation => return crate::semantics::hash::names(),
            Self::FriVerifier => return crate::semantics::fri::names(),
            _ => crate::semantics::names(self),
        };
        names.iter().map(|s| (*s).to_string()).collect()
    }

    pub fn num_cols(self) -> usize {
        match self {
            Self::VerifierCode => return crate::semantics::circuit::CODE,
            Self::VerifierGate => return crate::semantics::circuit::WIDTH,
            Self::VerifierHash => return crate::semantics::circuit::HASH,
            _ => {}
        }
        if self == Self::Permutation {
            return crate::semantics::hash::COLUMNS;
        }
        if self == Self::FriVerifier {
            return crate::semantics::fri::COLUMNS;
        }
        self.col_names().len()
    }
}

/// Column index constants for `TypeTable`.
pub mod type_cols {
    pub const ACTIVE: usize = 0;
    pub const TYPE_ID: usize = 1;
    pub const IS_TVAR: usize = 2;
    pub const IS_TCON: usize = 3;
    pub const IS_FUN: usize = 4;
    pub const SYM_LO: usize = 5;
    pub const SYM_HI: usize = 6;
    pub const SORT_LO: usize = 7;
    pub const SORT_HI: usize = 8;
    pub const ARITY: usize = 9;
    pub const ARG0: usize = 10;
    pub const ARG1: usize = 11;
    pub const HAS_ARG0: usize = 12;
    pub const HAS_ARG1: usize = 13;
    pub const BUS_MULT: usize = 14;
    pub const FUN_MULT: usize = 15;
    pub const SORT_ID: usize = 16;
    pub const SHAPE_MULT: usize = 17;
    pub const CON_ID: usize = 18;
}

/// Column index constants for `TermTable`.
pub mod term_cols {
    pub const ACTIVE: usize = 0;
    pub const TERM_ID: usize = 1;
    pub const IS_BVAR: usize = 2;
    pub const IS_FVAR: usize = 3;
    pub const IS_CONST: usize = 4;
    pub const IS_COMB: usize = 5;
    pub const IS_ABS: usize = 6;
    pub const TAG_NUM: usize = 7;
    pub const TY_ID: usize = 8;
    pub const SYM_LO: usize = 9;
    pub const SYM_HI: usize = 10;
    pub const ARG0: usize = 11;
    pub const ARG1: usize = 12;
    pub const FUNC_OR_BODY_TY: usize = 13;
    pub const ARG_TY: usize = 14;
    pub const FV_FP: usize = 15;
    pub const BUS_MULT: usize = 16;
    pub const STRUCT_MULT: usize = 17;
    pub const VARIABLE_MULT: usize = 18;
    pub const SYMBOL_MULT: usize = 19;
}

/// Column index constants for `EqTable` (7 columns).
pub mod eq_cols {
    pub const ACTIVE: usize = 0;
    pub const EQ_TERM_ID: usize = 1;
    pub const EQ_APP_ID: usize = 2;
    pub const EQ_CONST_ID: usize = 3;
    pub const LHS_ID: usize = 4;
    pub const RHS_ID: usize = 5;
    pub const EQ_MULT: usize = 6;
}

/// Column index constants for `HypSetTable`.
pub mod hyp_cols {
    pub const ACTIVE: usize = 0;
    pub const IS_EMPTY: usize = 1;
    pub const IS_CONS: usize = 2;
    pub const IS_OP: usize = 3;
    pub const OP_TAG: usize = 4;
    pub const SET_ID: usize = 5;
    pub const HEAD_TERM: usize = 6;
    pub const TAIL_SET: usize = 7;
    pub const LHS_ID: usize = 8;
    pub const RHS_ID: usize = 9;
    pub const RES_ID: usize = 10;
    pub const DIG_MULT: usize = 11;
    pub const STRUCT_MULT: usize = 12;
    pub const OP_MULT: usize = 13;
    pub const C_SING: usize = 14;
    pub const C_U_EMPTY_L: usize = 15;
    pub const C_U_EMPTY_R_EQ: usize = 16;
    pub const C_U_EQ: usize = 17;
    pub const C_U_LT: usize = 18;
    pub const C_U_GT: usize = 19;
    pub const C_R_EMPTY: usize = 20;
    pub const C_R_HIT: usize = 21;
    pub const C_R_PAST: usize = 22;
    pub const C_R_REC: usize = 23;
    pub const C_NFV_EMPTY: usize = 24;
    pub const C_NFV_CONS: usize = 25;
    pub const HA: usize = 26;
    pub const TA: usize = 27;
    pub const HB: usize = 28;
    pub const TB: usize = 29;
    pub const SUB_RES: usize = 30;
    pub const DIFF_B0: usize = 31;
    pub const DIFF_B1: usize = 32;
    pub const HAS_HS_A: usize = 33;
    pub const HAS_HS_B: usize = 34;
    pub const HAS_HS_RES: usize = 35;
    pub const HAS_SUB_OP: usize = 36;
    pub const HAS_DIFF_RANGE: usize = 37;
    pub const DIFF_B2: usize = 38;
    pub const DIFF_B3: usize = 39;
    pub const VAR_TY: usize = 40;
    pub const WIDTH: usize = VAR_TY + 1;
}

/// Column index constants for `SortClassTable`.
pub mod sort_cols {
    pub const ACTIVE: usize = 0;
    pub const WITNESS_ID: usize = 1;
    pub const TYPE_ID: usize = 2;
    pub const SORT_ID: usize = 3;
    pub const KIND_TAG: usize = 4;
    pub const K_TOP: usize = 5;
    pub const K_TVAR: usize = 6;
    pub const K_ARITY: usize = 7;
    pub const K_CONJ: usize = 8;
    pub const ARG0: usize = 9;
    pub const ARG1: usize = 10;
    pub const BUS_MULT: usize = 11;
    pub const LO: usize = 12;
    pub const HI: usize = 13;
    pub const HAS0: usize = 14;
    pub const HAS1: usize = 15;
    pub const TY0: usize = 16;
    pub const TY1: usize = 17;
    pub const REQ0: usize = 18;
    pub const REQ1: usize = 19;
    pub const W0: usize = 20;
    pub const W1: usize = 21;
    pub const CLASS: usize = 22;
    pub const ARITY_ID: usize = 23;
}

/// Column index constants for `SubstTable`.
pub mod subst_cols {
    pub const ACTIVE: usize = 0;
    pub const SUBST_ID: usize = 1;
    pub const KIND_TAG: usize = 2;
    pub const SRC_TERM: usize = 3;
    pub const DST_TERM: usize = 4;
    pub const AUX_PARAM: usize = 5;
    pub const DEPTH: usize = 6;
    pub const SRC_TY: usize = 7;
    pub const DST_TY: usize = 8;
    pub const BUS_MULT: usize = 9;
    pub const S_LEAF: usize = 10;
    pub const S_COMB: usize = 11;
    pub const S_ABS: usize = 12;
    pub const K_OPEN: usize = 13;
    pub const K_CLOSE: usize = 14;
    pub const K_TSUB: usize = 15;
    pub const K_TINST: usize = 16;
    pub const LEAF_HIT: usize = 17;
    pub const LEAF_DEC: usize = 18;
    pub const LEAF_ID: usize = 19;
    pub const SRC_TAG: usize = 20;
    pub const SRC_A0: usize = 21;
    pub const SRC_A1: usize = 22;
    pub const DST_TAG: usize = 23;
    pub const DST_A0: usize = 24;
    pub const DST_A1: usize = 25;
    pub const HAS_DST_TS: usize = 26;
    pub const HAS_SUB0: usize = 27;
    pub const HAS_SUB1: usize = 28;
    pub const SRC_BVAR: usize = 29;
    pub const SRC_FVAR: usize = 30;
    pub const NAME_INV: usize = 31;
    pub const TYPE_INV: usize = 32;
    pub const DIFF_B0: usize = 33;
    pub const DIFF_B1: usize = 34;
    pub const HAS_DIFF: usize = 35;
    pub const SYM_LO: usize = 36;
    pub const SYM_HI: usize = 37;
    pub const WIDTH: usize = SYM_HI + 1;
}

/// Column index constants for `ProofRuleTable`.
pub mod proof_cols {
    pub const ACTIVE: usize = 0;
    pub const THM_ID: usize = 1;
    pub const HYPS_ID: usize = 2;
    pub const CONCL_ID: usize = 3;
    pub const CONCL_TY: usize = 4;
    pub const R_REFL: usize = 5;
    pub const R_TRANS: usize = 6;
    pub const R_MK_COMB: usize = 7;
    pub const R_ABS: usize = 8;
    pub const R_BETA: usize = 9;
    pub const R_ASSUME: usize = 10;
    pub const R_EQMP: usize = 11;
    pub const R_DEDUCT: usize = 12;
    pub const R_INST_TYPE: usize = 13;
    pub const R_INST: usize = 14;
    pub const R_DEF_CONST: usize = 15;
    pub const R_DEF_TYPE: usize = 16;
    pub const R_AXIOM: usize = 17;
    pub const R_COMPUTE: usize = 18;
    pub const PREM1_ID: usize = 19;
    pub const PREM1_H: usize = 20;
    pub const PREM1_C: usize = 21;
    pub const PREM2_ID: usize = 22;
    pub const PREM2_H: usize = 23;
    pub const PREM2_C: usize = 24;
    pub const EQ_LHS: usize = 25;
    pub const EQ_RHS: usize = 26;
    pub const P1_LHS: usize = 27;
    pub const P1_RHS: usize = 28;
    pub const P2_LHS: usize = 29;
    pub const P2_RHS: usize = 30;
    pub const AUX1: usize = 31;
    pub const AUX2: usize = 32;
    pub const AUX3: usize = 33;
    pub const AUX4: usize = 34;
    pub const HYP_OP_TAG: usize = 35;
    pub const HYP_OP_LHS: usize = 36;
    pub const HYP_OP_RHS: usize = 37;
    pub const HYP_OP_RES: usize = 38;
    pub const THM_MULT: usize = 39;
    pub const IS_EXPORTED: usize = 40;
    pub const HAS_PREM1: usize = 41;
    pub const HAS_PREM2: usize = 42;
    pub const HAS_CONCL_EQ: usize = 43;
    pub const HAS_P1_EQ: usize = 44;
    pub const HAS_P2_EQ: usize = 45;
    pub const HAS_HYP_OP1: usize = 46;
    pub const HAS_HYP_OP2: usize = 47;
    pub const HAS_TS1: usize = 48;
    pub const HAS_TS2: usize = 49;
    pub const HAS_SUBST: usize = 50;
    pub const GAP1: usize = 51;
    pub const GAP2: usize = 55;
    pub const WIDTH: usize = 59;
}

/// Column index constants for `ComputeTable`.
pub mod compute_cols {
    pub const ACTIVE: usize = 0;
    pub const TRACE_ID: usize = 1;
    pub const STEP: usize = 2;
    pub const CALL_ID: usize = 3;
    pub const FN_ID: usize = 4;
    pub const OP_TAG: usize = 5;
    pub const ARG0: usize = 6;
    pub const ARG1: usize = 7;
    pub const OUT: usize = 8;
    pub const AUX0: usize = 9;
    pub const AUX1: usize = 10;
    pub const IS_TOP_BRIDGE: usize = 11;
    pub const IS_INTERNAL_RET: usize = 12;
    pub const IS_CALLSITE: usize = 13;
    pub const BRIDGE_MULT: usize = 14;
    pub const IS_ADD: usize = 15;
    pub const IS_SUB: usize = 16;
    pub const IS_MUL: usize = 17;
    pub const IS_DIVMOD: usize = 18;
    pub const IS_DIV_NZ: usize = 19;
    pub const IS_EQ: usize = 20;
    pub const IS_LT: usize = 21;
    pub const HAS_RANGE: usize = 22;
    pub const RANGE_VAL: usize = 23;
    pub const RB0: usize = 24;
    pub const RB1: usize = 25;
    pub const RB2: usize = 26;
    pub const RB3: usize = 27;
    pub const IS_MOD: usize = 28;
    pub const DIV_INV: usize = 29;
    pub const IS_CONST: usize = 30;
    pub const IS_PAIR: usize = 31;
    pub const IS_FST: usize = 32;
    pub const IS_SND: usize = 33;
    pub const IS_PAIR_TEST: usize = 34;
    pub const WIDTH: usize = IS_PAIR_TEST + 1;
}

/// Column index constants for `ByteTable` (3 columns, fixed 256 rows `{0..=255}`).
pub mod byte_cols {
    pub const ACTIVE: usize = 0;
    pub const VAL: usize = 1;
    pub const MULT: usize = 2;
}

/// Split the last partial IR table once if this saves at least 8192 padded rows.
pub fn proof_segment_count(steps: usize, cap: usize) -> usize {
    let cap = cap.max(1);
    let count = steps.div_ceil(cap).max(1);
    let tail = steps % cap;
    if tail <= 16384 || !cap.is_power_of_two() {
        return count;
    }
    let domain = tail.next_power_of_two();
    count + usize::from(tail <= domain / 2 + domain / 4)
}
