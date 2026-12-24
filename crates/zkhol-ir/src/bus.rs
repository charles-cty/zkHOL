use crate::ast_hash::{PublicHypSetAst, PublicTermAst};
use serde::{Deserialize, Serialize};
use zkhol_field::{AirField, BabyBear, Ext4};

/// Typed cross-table lookup bus identifiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
pub enum BusId {
    /// `(type_id, d_type)` — binds internal TypeId to its canonical AST hash `H_zeta(type)`.
    TypeDigest = 1,
    /// `(type_id, dom_id, cod_id)` — proves `type_id == Fun(dom_id, cod_id)`.
    FunType = 2,
    /// `(term_id, d_term, ty_id)` — binds TermId to its canonical AST hash `H_zeta(term)` and TypeId.
    TermDigest = 3,
    /// `(term_id, tag, arg0, arg1)` — exposes exact structural decomposition of every Term node.
    TermStruct = 4,
    /// `(eq_term_id, lhs_id, rhs_id)` — proven by `EqTable`: `eq_term_id == ((= lhs_id) rhs_id)`.
    EqTerm = 5,
    /// `(set_id, d_hyps)` — binds HypSetId to canonical sorted hypothesis-set AST hash.
    HypDigest = 6,
    /// `(op_tag, lhs_set, rhs_val, res_set, var_ty)` — `var_ty` is zero except for NotFv.
    HypOp = 7,
    /// `(thm_id, hyps_id, concl_id)` — proven by `ProofRuleTable`.
    Theorem = 8,
    /// `(witness_id, type_id, sort_id)` — proven by `SortClassTable`.
    SortCheck = 9,
    /// `(key, kind_tag, src_term, dst_term, aux_param, depth)` — the key is the binder
    /// type for CloseFVar and the substitution ID for other kinds.
    SubstRel = 10,
    /// `(trace_id, fn_id, lhs_term_id, rhs_term_id)` — proven by `ComputeTable` top-level bridge.
    ComputeBridge = 11,
    /// `(d_hyps, d_concl)` — ID-independent canonical AST hashes of exported theorems!
    PublicExport = 12,
    /// `(d_prop)` — ID-independent canonical AST hash of every AXIOM step used!
    PublicAxiom = 13,
    /// `(byte_val)` — 8-bit unsigned integer in `[0, 255]` proven by `ByteTable`.
    Range8 = 14,
    /// `(set_id, head_term, tail_set)` — exposes `HypSet::Cons` structure for inductive `HypOp` AIR.
    HypStruct = 15,
    /// `(trace_id, call_id, fn_id, arg0, arg1, out)` — call-stack frame bus binding caller `CallSite` <-> callee `CallRet`.
    ComputeCall = 16,
    PublicRom,
    Rom,
    TypeShape,
    Variable,
    Binding,
    Resolve,
    TypeImage,
    HypImage,
    SortPart,
    InstructionEvent,
    Wire,
    Gate,
    NatEquation,
    PublicCompute,
    MapStart,
    TermSymbol,
    Definition,
    ConstantInstance,
    ProofIndex,
    Permutation,
    MerkleNode,
    FriStep,
    FriSeed,
    FriSample,
    FriWords,
    FriGamma,
    FriCoefficients,
    FriValue,
    FriFold,
    VerifierInput,
    TranscriptBlock,
    DeepWeights,
    DeepValue,
    VerifierCode,
    VerifierWire,
    VerifierPort,
    VerifierPublic,
}

impl BusId {
    #[inline]
    pub const fn as_fe(self) -> BabyBear {
        BabyBear::new_checked(self as u32)
    }

    #[inline]
    pub const fn as_ext4(self) -> Ext4 {
        Ext4::from_base(self.as_fe())
    }
}

/// Exact RLC denominator over F_{p^4} used identically by BOTH:
///   1. AIR constraints in `zkhol-ir/src/air.rs`
///   2. Aux trace builder in `zkhol-zk/src/logup.rs`
///   3. Verifier's `PublicStatement::public_logup_sum()`
///
///   rlc(bus, [v0, v1, ...]) = alpha + beta*bus + beta^2*v0 + beta^3*v1 + ...
#[inline(always)]
pub fn rlc_tuple<E: AirField>(bus: BusId, vals: &[E], alpha: E, beta: E) -> E {
    let mut acc = alpha + beta * E::from_base(bus.as_fe());
    let mut bp = beta * beta;
    for &v in vals {
        acc += bp * v;
        bp *= beta;
    }
    acc
}

/// Publicly exported theorem carrying its FULL canonical AST (no hidden/unverified internal IDs!).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTheorem {
    pub name: String,
    pub hyps_ast: PublicHypSetAst,
    pub concl_ast: PublicTermAst,
    pub pretty: String,
}

/// Publicly declared axiom carrying its FULL canonical AST proposition!
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicAxiom {
    pub label: String,
    pub prop_ast: PublicTermAst,
    pub pretty: String,
}

/// Complete Public Statement verified independently by the client verifier.
/// Binds every exported theorem and every axiom relied upon via exact AST hashes `H_zeta`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicStatement {
    /// Public padded row bounds in ChipKind order. Zero denotes an absent table.
    pub table_domains: [usize; crate::ChipKind::PROGRAM.len()],
    pub exported_theorems: Vec<ExportedTheorem>,
    pub axioms_used: Vec<PublicAxiom>,
    pub total_proof_steps: usize,
    pub total_compute_steps: usize,
    pub theory: crate::theory::Theory,
    pub semantics: crate::semantics::PublicSemantics,
}

impl PublicStatement {
    /// The BabyBear subgroup has at most 2^27 points. Use a fourfold extension.
    pub const MAX_TABLE_ROWS: usize = 1 << 25;

    pub(crate) fn rule_domain(&self) -> usize {
        if self.total_proof_steps == 0 {
            0
        } else {
            self.total_proof_steps.clamp(8, Self::MAX_TABLE_ROWS).next_power_of_two()
        }
    }

    /// Verifier-side independent computation of the public LogUp boundary sum:
    ///   - For each exported theorem: `-1 / rlc(PublicExport, [H_zeta(hyps_ast), H_zeta(concl_ast)])`
    ///   - For each declared axiom:   `-1 / rlc(PublicAxiom,  [H_zeta(prop_ast)])`
    pub fn public_logup_sum(&self, zeta: Ext4, alpha: Ext4, beta: Ext4) -> Ext4 {
        let mut sum = self.semantics.public_sum(&self.theory, zeta, alpha, beta);
        sum += self.theory.boundary(zeta, alpha, beta);
        // Active row i supplies i and consumes i+1. Only the two endpoints remain.
        let end = Ext4::from_u32(self.total_proof_steps as u32) + Ext4::ONE;
        sum += rlc_tuple(BusId::ProofIndex, &[end], alpha, beta).inv();
        sum -= rlc_tuple(BusId::ProofIndex, &[Ext4::ONE], alpha, beta).inv();
        for thm in &self.exported_theorems {
            let dh = thm.hyps_ast.hash(zeta);
            let dc = thm.concl_ast.hash(zeta);
            let den = rlc_tuple(BusId::PublicExport, &[dh, dc], alpha, beta);
            sum -= den.inv();
        }
        for ax in &self.axioms_used {
            let dp = ax.prop_ast.hash(zeta);
            let den = rlc_tuple(BusId::PublicAxiom, &[dp], alpha, beta);
            sum -= den.inv();
        }
        sum
    }
}
