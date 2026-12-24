//! Collect the table verifier's permutation calls. Publish the trace only
//! after all table checks and the public lookup balance succeed.
pub mod cost;
mod proof;
pub use super::paths::Tree;
use super::{StarkError, ZkHolProof, verify_pinned};
pub use proof::Batch;
use rayon::prelude::*;
use std::sync::Arc;
use zkhol_field::{
    BabyBear as F,
    poseidon2::{
        HashUse, Observer, WIDTH,
        air::{self, COLUMNS, Row},
    },
};
use zkhol_ir::PublicStatement;
use zkhol_store::{BudgetError, MemoryBudget, Reservation};

const TILE: usize = 256;

struct Call {
    role: HashUse,
    input: [F; WIDTH],
    output: [F; WIDTH],
}

struct Block {
    calls: Vec<Call>,
    _permit: Reservation,
}

/// Only the columns enter the permutation AIR. The consumer must constrain
/// the caller's role, input and output separately.
pub struct HashRow {
    pub role: HashUse,
    pub columns: Row<F>,
    pub output: [F; WIDTH],
}

impl HashRow {
    /// Check all S-box equations and the native verifier output.
    pub fn check(&self) -> bool {
        let mut valid = true;
        let computed = air::evaluate(&self.columns, |v| valid &= v.is_zero());
        valid && computed == self.output
    }
}

pub struct HashTrace {
    blocks: Vec<Block>,
    budget: Arc<MemoryBudget>,
}

struct Collector {
    trace: HashTrace,
    error: Option<BudgetError>,
}

impl Observer for Collector {
    fn observe(&mut self, role: HashUse, input: &[F; WIDTH], output: &[F; WIDTH]) {
        if self.error.is_some() {
            return;
        }
        if self
            .trace
            .blocks
            .last()
            .is_none_or(|b| b.calls.len() == TILE)
        {
            // Allow for the initial block index and its growth.
            let bytes = TILE * size_of::<Call>() + 4 * size_of::<Block>();
            let mut permit = match self
                .trace
                .budget
                .try_reserve(bytes as u64, "verifier hash calls")
            {
                Ok(p) => p,
                Err(e) => {
                    self.error = Some(e);
                    return;
                }
            };
            let calls = Vec::with_capacity(TILE);
            permit.mark_resident();
            self.trace.blocks.push(Block {
                calls,
                _permit: permit,
            });
        }
        self.trace.blocks.last_mut().unwrap().calls.push(Call {
            role,
            input: *input,
            output: *output,
        });
    }
}

impl HashTrace {
    /// Include the local transcripts, the table openings and all FRI layers.
    /// The public statement and the outer program transcript remain external.
    pub fn collect(
        proof: &ZkHolProof,
        expected: &PublicStatement,
        budget: Arc<MemoryBudget>,
    ) -> Result<Self, StarkError> {
        Self::record(budget, |sink| verify_pinned(proof, expected, sink))
    }

    fn record(
        budget: Arc<MemoryBudget>,
        verify: impl FnOnce(&mut Collector) -> Result<(), StarkError>,
    ) -> Result<Self, StarkError> {
        let mut sink = Collector {
            trace: Self {
                blocks: Vec::new(),
                budget,
            },
            error: None,
        };
        verify(&mut sink)?;
        if let Some(e) = sink.error {
            return Err(e.into());
        }
        Ok(sink.trace)
    }

    pub fn counts(&self) -> cost::Counts {
        let mut counts = cost::Counts::default();
        for call in self.blocks.iter().flat_map(|b| &b.calls) {
            match call.role {
                HashUse::Transcript => counts.transcript += 1,
                HashUse::Leaf => counts.leaves += 1,
                HashUse::Compress => counts.parents += 1,
            }
        }
        counts
    }

    /// Expand a bounded group of calls at a time. The order is the same as
    /// the verifier's even if workers complete out of order.
    pub fn visit(
        &self,
        mut consume: impl FnMut(&[HashRow]) -> Result<(), StarkError>,
    ) -> Result<(), StarkError> {
        if self.blocks.is_empty() {
            return Ok(());
        }
        let stride = size_of::<HashRow>() as u64;
        let rows = (self.budget.available() / stride).clamp(1, TILE as u64);
        let _permit = self
            .budget
            .try_reserve(rows * stride, "permutation AIR rows")?;
        let mut scratch = Vec::with_capacity(rows as usize);
        for block in &self.blocks {
            for calls in block.calls.chunks(rows as usize) {
                calls
                    .par_iter()
                    .map(|call| {
                        let mut columns = [F::ZERO; COLUMNS];
                        air::populate(call.input, &mut columns);
                        HashRow {
                            role: call.role,
                            columns,
                            output: call.output,
                        }
                    })
                    .collect_into_vec(&mut scratch);
                consume(&scratch)?;
            }
        }
        Ok(())
    }
}
