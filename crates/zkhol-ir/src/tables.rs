use serde::{Deserialize, Serialize};

/// The 7 specialized relational SSA chips (tables) in the zkHOL zkVM.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum ChipKind {
    TypeTable = 0,
    TermTable = 1,
    HypSetTable = 2,
    SortClassTable = 3,
    SubstTable = 4,
    ProofRuleTable = 5,
    ComputeTable = 6,
}

impl ChipKind {
    pub const ALL: [ChipKind; 7] = [
        ChipKind::TypeTable,
        ChipKind::TermTable,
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
            ChipKind::HypSetTable => "HypSetTable",
            ChipKind::SortClassTable => "SortClassTable",
            ChipKind::SubstTable => "SubstTable",
            ChipKind::ProofRuleTable => "ProofRuleTable",
            ChipKind::ComputeTable => "ComputeTable",
        }
    }

    pub fn col_names(self) -> Vec<String> {
        let names: &[&str] = match self {
            ChipKind::TypeTable => &[
                "active",
                "type_id",
                "is_tvar",
                "is_tcon",
                "con_or_name",
                "arg0",
                "arg1",
                "sort_id",
                "bus_mult",
            ],
            ChipKind::TermTable => &[
                "active",
                "term_id",
                "is_bvar",
                "is_fvar",
                "is_const",
                "is_comb",
                "is_abs",
                "ty_id",
                "arg0",
                "arg1",
                "fv_fp",
                "bus_mult",
            ],
            ChipKind::HypSetTable => &[
                "active",
                "op_tag",
                "set_id",
                "lhs_id",
                "rhs_id",
                "result_id",
                "head_term",
                "tail_set",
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
                "bus_mult",
            ],
            ChipKind::ProofRuleTable => &[
                "active",
                "thm_id",
                "rule_tag",
                "hyps_id",
                "concl_id",
                "prem1_id",
                "prem2_id",
                "prem1_h",
                "prem1_c",
                "prem2_h",
                "prem2_c",
                "eq_lhs",
                "eq_rhs",
                "aux1",
                "aux2",
                "thm_mult",
                "is_exported",
                "is_refl",
                "is_eqmp",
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

/// Column index constants for `TypeTable` (9 columns).
pub mod type_cols {
    pub const ACTIVE: usize = 0;
    pub const TYPE_ID: usize = 1;
    pub const IS_TVAR: usize = 2;
    pub const IS_TCON: usize = 3;
    pub const CON_OR_NAME: usize = 4;
    pub const ARG0: usize = 5;
    pub const ARG1: usize = 6;
    pub const SORT_ID: usize = 7;
    pub const BUS_MULT: usize = 8;
}

/// Column index constants for `TermTable` (12 columns).
pub mod term_cols {
    pub const ACTIVE: usize = 0;
    pub const TERM_ID: usize = 1;
    pub const IS_BVAR: usize = 2;
    pub const IS_FVAR: usize = 3;
    pub const IS_CONST: usize = 4;
    pub const IS_COMB: usize = 5;
    pub const IS_ABS: usize = 6;
    pub const TY_ID: usize = 7;
    pub const ARG0: usize = 8;
    pub const ARG1: usize = 9;
    pub const FV_FP: usize = 10;
    pub const BUS_MULT: usize = 11;
}

/// Column index constants for `HypSetTable` (8 columns).
pub mod hyp_cols {
    pub const ACTIVE: usize = 0;
    pub const OP_TAG: usize = 1;
    pub const SET_ID: usize = 2;
    pub const LHS_ID: usize = 3;
    pub const RHS_ID: usize = 4;
    pub const RESULT_ID: usize = 5;
    pub const HEAD_TERM: usize = 6;
    pub const TAIL_SET: usize = 7;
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

/// Column index constants for `SubstTable` (7 columns).
pub mod subst_cols {
    pub const ACTIVE: usize = 0;
    pub const SUBST_ID: usize = 1;
    pub const KIND_TAG: usize = 2;
    pub const SRC_TERM: usize = 3;
    pub const DST_TERM: usize = 4;
    pub const AUX_PARAM: usize = 5;
    pub const BUS_MULT: usize = 6;
}

/// Column index constants for `ProofRuleTable` (17 columns).
pub mod proof_cols {
    pub const ACTIVE: usize = 0;
    pub const THM_ID: usize = 1;
    pub const RULE_TAG: usize = 2;
    pub const HYPS_ID: usize = 3;
    pub const CONCL_ID: usize = 4;
    pub const PREM1_ID: usize = 5;
    pub const PREM2_ID: usize = 6;
    pub const PREM1_H: usize = 7;
    pub const PREM1_C: usize = 8;
    pub const PREM2_H: usize = 9;
    pub const PREM2_C: usize = 10;
    pub const EQ_LHS: usize = 11;
    pub const EQ_RHS: usize = 12;
    pub const AUX1: usize = 13;
    pub const AUX2: usize = 14;
    pub const THM_MULT: usize = 15;
    pub const IS_EXPORTED: usize = 16;
    pub const IS_REFL: usize = 17;
    pub const IS_EQMP: usize = 18;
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
