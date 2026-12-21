use serde::{Deserialize, Serialize};

/// The 8 specialized relational SSA chips (tables) in the cryptographically hardened zkHOL zkVM.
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
}

impl ChipKind {
    pub const ALL: [ChipKind; 8] = [
        ChipKind::TypeTable,
        ChipKind::TermTable,
        ChipKind::EqTable,
        ChipKind::HypSetTable,
        ChipKind::SortClassTable,
        ChipKind::SubstTable,
        ChipKind::ProofRuleTable,
        ChipKind::ComputeTable,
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
            ChipKind::ProofRuleTable => 2, // d_hyps, d_concl
            ChipKind::ComputeTable => 0,   // arithmetic + ComputeBridge
        }
    }

    /// Number of in-row algebraically bound LogUp quotient slots `q_0 .. q_{K-1} ∈ F_{p^4}`.
    pub const fn num_logup_slots(self) -> usize {
        match self {
            ChipKind::TypeTable => 4,
            ChipKind::TermTable => 7,
            ChipKind::EqTable => 4,
            ChipKind::HypSetTable => 4,
            ChipKind::SortClassTable => 2,
            ChipKind::SubstTable => 3,
            ChipKind::ProofRuleTable => 17,
            ChipKind::ComputeTable => 1,
        }
    }

    /// Total BabyBear columns in the auxiliary trace:
    ///   `4 * (num_aux_digests + num_logup_slots + 1 /* phi running sum */)`
    pub const fn num_aux_cols(self) -> usize {
        4 * (self.num_aux_digests() + self.num_logup_slots() + 1)
    }

    pub fn col_names(self) -> Vec<String> {
        let names: &[&str] = match self {
            ChipKind::TypeTable => &[
                "active",
                "type_id",
                "is_tvar",
                "is_tcon",
                "is_fun",
                "sym_lo",
                "sym_hi",
                "sort_lo",
                "sort_hi",
                "arity",
                "arg0",
                "arg1",
                "has_arg0",
                "has_arg1",
                "bus_mult",
                "fun_mult",
            ],
            ChipKind::TermTable => &[
                "active",
                "term_id",
                "is_bvar",
                "is_fvar",
                "is_const",
                "is_comb",
                "is_abs",
                "tag_num",
                "ty_id",
                "sym_lo",
                "sym_hi",
                "arg0",
                "arg1",
                "func_or_body_ty",
                "arg_ty",
                "fv_fp",
                "bus_mult",
                "struct_mult",
            ],
            ChipKind::EqTable => &[
                "active",
                "eq_term_id",
                "eq_app_id",
                "eq_const_id",
                "lhs_id",
                "rhs_id",
                "eq_mult",
            ],
            ChipKind::HypSetTable => &[
                "active",
                "is_empty",
                "is_cons",
                "is_op",
                "op_tag",
                "set_id",
                "head_term",
                "tail_set",
                "lhs_id",
                "rhs_id",
                "res_id",
                "dig_mult",
                "op_mult",
            ],
            ChipKind::SortClassTable => &[
                "active",
                "witness_id",
                "type_id",
                "sort_id",
                "kind_tag",
                "arg0",
                "arg1",
                "bus_mult",
            ],
            ChipKind::SubstTable => &[
                "active",
                "subst_id",
                "kind_tag",
                "src_term",
                "dst_term",
                "aux_param",
                "src_ty",
                "dst_ty",
                "bus_mult",
            ],
            ChipKind::ProofRuleTable => &[
                "active",
                "thm_id",
                "hyps_id",
                "concl_id",
                "concl_ty",
                "r_refl",
                "r_trans",
                "r_mk_comb",
                "r_abs",
                "r_beta",
                "r_assume",
                "r_eqmp",
                "r_deduct",
                "r_inst_type",
                "r_inst",
                "r_def_const",
                "r_def_type",
                "r_axiom",
                "r_compute",
                "prem1_id",
                "prem1_h",
                "prem1_c",
                "prem2_id",
                "prem2_h",
                "prem2_c",
                "eq_lhs",
                "eq_rhs",
                "p1_lhs",
                "p1_rhs",
                "p2_lhs",
                "p2_rhs",
                "aux1",
                "aux2",
                "aux3",
                "aux4",
                "hyp_op_tag",
                "hyp_op_lhs",
                "hyp_op_rhs",
                "hyp_op_res",
                "thm_mult",
                "is_exported",
                "has_prem1",
                "has_prem2",
                "has_concl_eq",
                "has_p1_eq",
                "has_p2_eq",
                "has_hyp_op1",
                "has_hyp_op2",
                "has_ts1",
                "has_ts2",
                "has_subst",
            ],
            ChipKind::ComputeTable => &[
                "active",
                "trace_id",
                "step",
                "fn_id",
                "op_tag",
                "arg0",
                "arg1",
                "out",
                "aux0",
                "aux1",
                "is_callret",
                "bridge_mult",
                "is_add",
                "is_sub",
                "is_mul",
                "is_divmod",
                "is_eq",
            ],
        };
        names.iter().map(|s| (*s).to_string()).collect()
    }

    pub fn num_cols(self) -> usize {
        self.col_names().len()
    }
}

/// Column index constants for `TypeTable` (16 columns).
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
}

/// Column index constants for `TermTable` (18 columns).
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

/// Column index constants for `HypSetTable` (13 columns).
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
    pub const OP_MULT: usize = 12;
}

/// Column index constants for `SortClassTable` (8 columns).
pub mod sort_cols {
    pub const ACTIVE: usize = 0;
    pub const WITNESS_ID: usize = 1;
    pub const TYPE_ID: usize = 2;
    pub const SORT_ID: usize = 3;
    pub const KIND_TAG: usize = 4;
    pub const ARG0: usize = 5;
    pub const ARG1: usize = 6;
    pub const BUS_MULT: usize = 7;
}

/// Column index constants for `SubstTable` (9 columns).
pub mod subst_cols {
    pub const ACTIVE: usize = 0;
    pub const SUBST_ID: usize = 1;
    pub const KIND_TAG: usize = 2;
    pub const SRC_TERM: usize = 3;
    pub const DST_TERM: usize = 4;
    pub const AUX_PARAM: usize = 5;
    pub const SRC_TY: usize = 6;
    pub const DST_TY: usize = 7;
    pub const BUS_MULT: usize = 8;
}

/// Column index constants for `ProofRuleTable` (51 columns).
pub mod proof_cols {
    pub const ACTIVE: usize = 0;
    pub const THM_ID: usize = 1;
    pub const HYPS_ID: usize = 2;
    pub const CONCL_ID: usize = 3;
    pub const CONCL_TY: usize = 4;
    // 14 one-hot HOL+ rule selectors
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
    // Premise theorems
    pub const PREM1_ID: usize = 19;
    pub const PREM1_H: usize = 20;
    pub const PREM1_C: usize = 21;
    pub const PREM2_ID: usize = 22;
    pub const PREM2_H: usize = 23;
    pub const PREM2_C: usize = 24;
    // Equality decompositions (bound by EqTable!)
    pub const EQ_LHS: usize = 25;
    pub const EQ_RHS: usize = 26;
    pub const P1_LHS: usize = 27;
    pub const P1_RHS: usize = 28;
    pub const P2_LHS: usize = 29;
    pub const P2_RHS: usize = 30;
    // Rule-specific auxiliary SSA columns
    pub const AUX1: usize = 31;
    pub const AUX2: usize = 32;
    pub const AUX3: usize = 33;
    pub const AUX4: usize = 34;
    // Primary HypOp lookup columns
    pub const HYP_OP_TAG: usize = 35;
    pub const HYP_OP_LHS: usize = 36;
    pub const HYP_OP_RHS: usize = 37;
    pub const HYP_OP_RES: usize = 38;
    // Multiplicities & slot activation flags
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
}

/// Column index constants for `ComputeTable` (17 columns).
pub mod compute_cols {
    pub const ACTIVE: usize = 0;
    pub const TRACE_ID: usize = 1;
    pub const STEP: usize = 2;
    pub const FN_ID: usize = 3;
    pub const OP_TAG: usize = 4;
    pub const ARG0: usize = 5;
    pub const ARG1: usize = 6;
    pub const OUT: usize = 7;
    pub const AUX0: usize = 8;
    pub const AUX1: usize = 9;
    pub const IS_CALLRET: usize = 10;
    pub const BRIDGE_MULT: usize = 11;
    pub const IS_ADD: usize = 12;
    pub const IS_SUB: usize = 13;
    pub const IS_MUL: usize = 14;
    pub const IS_DIVMOD: usize = 15;
    pub const IS_EQ: usize = 16;
}
