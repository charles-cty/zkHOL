use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum HolError {
    #[error("type mismatch: expected {expected}, got {actual}")]
    TypeMismatch { expected: String, actual: String },

    #[error("expected function type for application, got {0}")]
    NotAFunctionType(String),

    #[error("expected boolean term, got type {0}")]
    NotBooleanTerm(String),

    #[error("expected equality term (= lhs rhs), got non-equality")]
    NotAnEquality,

    #[error("TRANS rule middle terms do not match")]
    TransMismatch,

    #[error("EQ_MP rule LHS does not match premise theorem")]
    EqMpMismatch,

    #[error("ABS rule side condition violated: variable '{var}' appears free in hypotheses")]
    FreeVarInHypotheses { var: String },

    #[error("BETA rule requires application of a lambda abstraction")]
    NotABetaRedex,

    #[error("unknown symbol '{0}'")]
    UnknownSymbol(String),

    #[error("arity mismatch for type constructor '{name}': expected {expected}, got {actual}")]
    ArityMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },

    #[error("sort constraint violation: type '{ty}' does not satisfy sort '{sort}'")]
    SortViolation { ty: String, sort: String },

    #[error("overloading orthogonality violation (arXiv:2002.10212): constant '{const_name}' has overlapping definitions for types '{ty1}' and '{ty2}'")]
    OverloadingNotOrthogonal {
        const_name: String,
        ty1: String,
        ty2: String,
    },

    #[error("overloading dependency cycle detected (arXiv:2002.10212): {cycle}")]
    OverloadingCycle { cycle: String },

    #[error("invalid constant definition: RHS contains free variables or extra type variables not on LHS")]
    InvalidDefinition(String),

    #[error("parse error: {0}")]
    ParseError(String),
}
