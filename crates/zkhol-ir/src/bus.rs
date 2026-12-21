use serde::{Deserialize, Serialize};
use zkhol_field::{BabyBear, Ext4};

/// Typed cross-table Lookup Bus identifiers in the zkHOL Relational SSA Proof IR.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u32)]
pub enum BusId {
    TypeNode = 1,
    TermNode = 2,
    Theorem = 3,
    SortCheck = 4,
    SubstRel = 5,
    ComputeBridge = 6,
    PublicExport = 7,
}

impl BusId {
    #[inline]
    pub const fn as_fe(self) -> BabyBear {
        BabyBear::new_checked(self as u32)
    }
}

/// Single relational lookup bus interaction (provide: mult > 0, consume: mult < 0).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BusInteraction {
    pub bus: BusId,
    pub values: [BabyBear; 4],
    pub multiplicity: i32,
}

impl BusInteraction {
    #[inline]
    pub fn provide(bus: BusId, values: [BabyBear; 4], mult: u32) -> Self {
        Self {
            bus,
            values,
            multiplicity: mult as i32,
        }
    }

    #[inline]
    pub fn consume(bus: BusId, values: [BabyBear; 4]) -> Self {
        Self {
            bus,
            values,
            multiplicity: -1,
        }
    }

    /// Compress `(bus, values[0..4])` via Fiat-Shamir random linear combination:
    ///   rlc = alpha + beta*bus + beta^2*v0 + beta^3*v1 + beta^4*v2 + beta^5*v3
    #[inline]
    pub fn fingerprint(&self, alpha: Ext4, beta: Ext4) -> Ext4 {
        let mut acc = Ext4::from_base(self.values[3]);
        acc = acc * beta + Ext4::from_base(self.values[2]);
        acc = acc * beta + Ext4::from_base(self.values[1]);
        acc = acc * beta + Ext4::from_base(self.values[0]);
        acc = acc * beta + Ext4::from_base(self.bus.as_fe());
        acc * beta + alpha
    }

    /// Contribution to the Haböck LogUp sum: `mult / fingerprint(alpha, beta)`.
    #[inline]
    pub fn logup_term(&self, alpha: Ext4, beta: Ext4) -> Ext4 {
        if self.multiplicity == 0 {
            return Ext4::ZERO;
        }
        let m = BabyBear::from_i64(self.multiplicity as i64);
        self.fingerprint(alpha, beta).inv().mul_base(m)
    }
}

/// Public statement of a verified zkHOL proof (exposed to the verifier).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicStatement {
    /// Exported theorems: `(thm_id, hyps_id, concl_id, human_summary)`.
    pub exported_theorems: Vec<ExportedTheorem>,
    /// Exact axiom labels relied upon by the proof (empty for purely constructive/definitional proofs!).
    pub axioms_used: Vec<String>,
    /// Total number of SSA proof steps across all segments.
    pub total_proof_steps: usize,
    /// Total number of verified coprocessor compute steps.
    pub total_compute_steps: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTheorem {
    pub name: String,
    pub thm_id: u32,
    pub hyps_id: u32,
    pub concl_id: u32,
    pub pretty: String,
}

impl PublicStatement {
    /// Public boundary interactions consumed by the verifier (`BusId::PublicExport`).
    /// These cancel the `PublicExport` provides emitted by `ProofRuleTable`!
    pub fn public_bus_interactions(&self) -> Vec<BusInteraction> {
        self.exported_theorems
            .iter()
            .map(|t| {
                BusInteraction::consume(
                    BusId::PublicExport,
                    [
                        BabyBear::from_u64(t.thm_id as u64),
                        BabyBear::from_u64(t.hyps_id as u64),
                        BabyBear::from_u64(t.concl_id as u64),
                        BabyBear::ZERO,
                    ],
                )
            })
            .collect()
    }
}
