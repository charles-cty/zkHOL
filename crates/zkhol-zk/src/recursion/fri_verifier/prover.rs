use super::*;
use crate::{
    FriProof, MerkleProof,
    recursion::{cpu, paths::Tree},
    stark::StarkQueryOpening,
};
use zkhol_backend::HeterogeneousRuntime;
use zkhol_field::Digest;
use zkhol_ir::semantics::hash;
use zkhol_store::SoaTable;

fn rate(checks: &SoaTable, row: usize) -> Digest {
    fri::rate(|col| checks.col_slice(col).unwrap()[row])
}

fn permute(hashes: &mut SoaTable, input: [F; WIDTH]) -> (usize, [F; WIDTH]) {
    let id = hashes.num_rows() + 1;
    let (row, output) = hash::direct(id, input);
    hashes.push_row(&row);
    (id, output)
}

pub(super) struct PrivateRows {
    pub openings: Vec<StarkQueryOpening>,
    pub masks: Vec<[F; WIDTH]>,
    pub paths: Vec<MerkleProof>,
}

impl PrivateRows {
    fn words(&self, src: &plan::Source) -> &[F] {
        let row = &self.openings[src.slot];
        match src.tree {
            0 => &row.main_row,
            1 => &row.aux_row,
            2 => &row.quot_row,
            3 => &self.masks[src.slot],
            _ => unreachable!(),
        }
    }
}

impl Instance<'_> {
    fn transcript_rows(self, proof: &FriProof, hashes: &mut SoaTable, checks: &mut SoaTable) {
        let mut state = self.claim.state;
        let mut coefficients = proof.final_coeffs.iter().flat_map(|v| v.0);
        for (id, op) in self.schedule() {
            let block = match op {
                Operation::Root { tree } => proof.layer_roots[tree - self.first],
                Operation::Coefficients { .. } => {
                    std::array::from_fn(|_| coefficients.next().unwrap_or(F::ZERO))
                }
                _ => [F::ZERO; RATE],
            };
            let mut input = state;
            for (word, value) in input.iter_mut().zip(block) {
                *word += value;
            }
            let (call, output) = permute(hashes, input);
            let mut row = fri::step(id, id == self.first, op);
            fri::sponge(&mut row, call, state, block, output);
            checks.push_row(&row);
            state = output;
        }
    }

    fn opening_rows(
        self,
        proof: &FriProof,
        hashes: &mut SoaTable,
        checks: &mut SoaTable,
        private: bool,
    ) -> Result<(), StarkError> {
        let first_draw = self.coefficient_step() + 2 * self.wide as usize;
        for sample in self.samples() {
            let words = rate(checks, first_draw - 1 + sample.ordinal / RATE);
            let mut row = sample.row();
            if private {
                fri::bind_opening(&mut row);
            }
            if !fri::populate_sample(&mut row, words, &proof.final_coeffs) {
                return Err(invalid());
            }
            checks.push_row(&row);
        }
        let queries = self.indices();
        let mut shift = F::new(GENERATOR);
        for (r, layer) in proof.layers.iter().enumerate() {
            let tree = self.first + r;
            let size = self.claim.domain_size >> r;
            let depth = size.ilog2() as usize;
            let half = size / 2;
            let positions = layer_indices(&queries, half);
            let count = positions.len() / 2;
            if layer.pairs.len() != count {
                return Err(invalid());
            }
            let gamma = Ext4(rate(checks, self.first + 2 * r)[..4].try_into().unwrap());
            let omega = F::two_adic_generator(depth);
            let mut reads = vec![0usize; count];
            // Fold once per sample, even when multiple samples select
            // the same pair. Authenticate each distinct leaf only once.
            for &index in &queries {
                let pos = index % half;
                let slot = positions[..count]
                    .binary_search(&pos)
                    .map_err(|_| invalid())?;
                reads[slot] += 1;
                let x = shift * omega.pow(pos as u64);
                checks.push_row(&fri::fold(
                    tree,
                    depth,
                    index % size,
                    x,
                    gamma,
                    layer.pairs[slot],
                ));
            }
            for (i, &position) in positions.iter().enumerate() {
                let value = layer.pairs[i % count][i / count];
                let mut input = [F::ZERO; WIDTH];
                input[..4].copy_from_slice(&value.0);
                input[WIDTH - 1] = F::new(4);
                let (call, output) = permute(hashes, input);
                checks.push_row(&fri::leaf(
                    call,
                    tree,
                    depth,
                    position,
                    reads[i % count],
                    value,
                    output,
                ));
            }
            shift = shift.square();
        }
        Ok(())
    }

    /// Parent compressions follow all direct calls. Reuse the leaf outputs
    /// in the verifier table and hold only one layer of endpoints in RAM.
    fn paths(
        self,
        proof: &FriProof,
        hashes: &mut SoaTable,
        checks: &SoaTable,
        cursor: &mut usize,
    ) -> Result<(), StarkError> {
        let queries = self.indices();
        *cursor += queries.len();
        for (r, layer) in proof.layers.iter().enumerate() {
            let size = self.claim.domain_size >> r;
            let indices = layer_indices(&queries, size / 2);
            *cursor += queries.len();
            let leaves: Vec<_> = (0..indices.len())
                .map(|i| rate(checks, *cursor + i))
                .collect();
            *cursor += leaves.len();
            Tree {
                root: proof.layer_roots[r],
                size,
                indices: &indices,
                leaves: &leaves,
            }
            .append(self.first + r, &layer.proof, hashes)?;
        }
        Ok(())
    }
}

impl Batch<'_> {
    /// Prove only the FRI relation. Each child uses the same profile and
    /// query policy. Its domain and transcript start are independent.
    pub fn prove(
        &self,
        children: &[&FriProof],
        rt: &HeterogeneousRuntime,
    ) -> Result<[ChipStarkProof; 2], StarkError> {
        let tables = self.witness(children, &[], rt)?;
        self.prove_tables(tables, rt)
    }

    pub(super) fn prove_tables(
        &self,
        mut tables: [(ChipKind, SoaTable); 2],
        rt: &HeterogeneousRuntime,
    ) -> Result<[ChipStarkProof; 2], StarkError> {
        let (proofs, challenges) =
            cpu::prove_component(&mut tables, self.cfg, rt, self.transcript())?;
        self.balance(&proofs, challenges)?;
        Ok(proofs)
    }

    pub(super) fn witness(
        &self,
        children: &[&FriProof],
        rows: &[PrivateRows],
        rt: &HeterogeneousRuntime,
    ) -> Result<[(ChipKind, SoaTable); 2], StarkError> {
        if rows.len() != self.plans.len()
            || children.len() != self.claims.len()
            || self.instances().zip(children).any(|(instance, proof)| {
                proof.layers.len() != instance.rounds
                    || proof.layer_roots.len() != instance.rounds
                    || proof.final_coeffs.len() != self.cfg.tail().1
            })
        {
            return Err(invalid());
        }
        let _scratch = rt.budget.try_reserve(
            (65536 + 256 * self.cfg.num_queries) as u64,
            "FRI opening endpoints",
        )?;
        let mut hashes = component::table(self.layout[0], rt)?;
        let mut checks = component::table(self.layout[1], rt)?;
        for (instance, proof) in self.instances().zip(children) {
            instance.transcript_rows(proof, &mut hashes, &mut checks);
        }
        let mut cursor = checks.num_rows();
        for (instance, proof) in self.instances().zip(children) {
            instance.opening_rows(proof, &mut hashes, &mut checks, !rows.is_empty())?;
        }
        let end_fri = checks.num_rows();
        let mut id = 0;
        for ((child, tree, plan), private) in self.inputs().zip(rows) {
            let mut state = [F::ZERO; WIDTH];
            let mut acc = Ext4::ZERO;
            plan.visit(child, tree, |op, src| {
                id += 1;
                let mut row = op.row(id);
                if op.reset {
                    state = [F::ZERO; WIDTH];
                    state[WIDTH - 1] = F::from(op.tag);
                }
                let mut block = op.block;
                if let Some(src) = src {
                    block[..op.width]
                        .copy_from_slice(&private.words(&src)[src.start..src.start + op.width]);
                }
                let mut input = state;
                for (x, w) in input.iter_mut().zip(block) {
                    *x += w;
                }
                let (call, output) = permute(&mut hashes, input);
                fri::sponge(&mut row, call, state, block, output);
                op.accumulate(&mut row, &mut acc);
                checks.push_row(&row);
                state = output;
            });
        }
        for (instance, proof) in self.instances().zip(children) {
            instance.paths(proof, &mut hashes, &checks, &mut cursor)?;
        }
        if cursor != end_fri {
            return Err(invalid());
        }
        for ((_, tree, plan), private) in self.inputs().zip(rows) {
            for (k, &root) in plan.roots.iter().enumerate() {
                let leaves: Vec<_> = plan
                    .leaf_rows(k)
                    .map(|i| rate(&checks, cursor + i))
                    .collect();
                Tree {
                    root,
                    indices: &plan.indices,
                    size: 1 << plan.depth,
                    leaves: &leaves,
                }
                .append(tree + k, &private.paths[k], &mut hashes)?;
            }
            cursor += plan.blocks();
        }
        if cursor != checks.num_rows() || [hashes.num_rows(), checks.num_rows()] != self.active {
            return Err(invalid());
        }
        hashes.pad_to_power_of_two(self.layout[0].1);
        checks.pad_to_power_of_two(self.layout[1].1);
        Ok([
            (ChipKind::Permutation, hashes),
            (ChipKind::FriVerifier, checks),
        ])
    }
}
