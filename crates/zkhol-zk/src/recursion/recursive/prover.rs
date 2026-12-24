//! Two bounded passes over the input. Derive row masks from a private
//! job seed so no list of commitments or private proofs is needed.
use super::*;
use crate::{
    recursion::{cpu, layout::MainTrace},
    schedule::Cost,
    stark::{Oracle, Plans, Secrets, StreamMode, prove_prepared, random_mask_seed},
};
use rayon::prelude::*;
use zkhol_ir::AstDigestLookup;
use zkhol_store::{MemoryPressure, Reservation, SoaTable};

impl Claim {
    fn merge(mut self, other: Self) -> Self {
        self.root = poseidon2_compress(&self.root, &other.root);
        self.sum += other.sum;
        for (a, b) in self.edges.iter_mut().zip(other.edges) {
            *a += b;
        }
        self
    }
}

impl Reduction {
    fn witness_bytes(&self, cfg: &FriConfig) -> u64 {
        let (gates, calls) = self.key.size;
        // One instruction and output per gate, plus one input per permutation.
        // Path expansion holds the four matrix trees or one FRI layer.
        let gate = size_of::<circuit::Code>() + size_of::<Ext4>();
        (gate * gates + size_of::<[F; 16]>() * calls + (1 << 20) + cfg.num_queries * 4096) as u64
    }

    fn prove(
        &self,
        job: &Job,
        start: usize,
        left: Witness,
        right: Option<Witness>,
    ) -> Result<Witness, StarkError> {
        let Job {
            rt, cfg, global, ..
        } = job;
        let claim = right
            .as_ref()
            .map_or(left.claim, |r| left.claim.merge(r.claim));
        let inputs = claim.inputs(*global, start);
        let key = self.key;
        let bytes = self.witness_bytes(cfg);
        let mut scratch = rt.budget.try_reserve(bytes, "recursive verifier witness")?;
        let c = circuit::build(Some(key.size), true, || {
            constrain(
                &self.left,
                self.right.as_ref(),
                cfg,
                inputs,
                Some((&left, right.as_ref())),
            )
        })?;
        drop((left, right));
        scratch.mark_resident();
        let mut code = component::table(key.layout[0], rt)?;
        let mut arithmetic = component::table(key.layout[1], rt)?;
        for (i, row) in c.code.iter().enumerate() {
            code.push_row(row);
            arithmetic.push_row(&c.gate(i));
        }
        code.pad_to_power_of_two(key.layout[0].1);
        arithmetic.pad_to_power_of_two(key.layout[1].1);
        let mut hashes = component::table(key.layout[2], rt)?;
        for (i, &input) in c.hashes.iter().enumerate() {
            hashes.push_row(&op::permutation(i, input));
        }
        hashes.pad_to_power_of_two(key.layout[2].1);
        drop((c, scratch));
        let mut tables = [
            (ChipKind::VerifierCode, code),
            (ChipKind::VerifierGate, arithmetic),
            (ChipKind::VerifierHash, hashes),
        ];
        let (proofs, _) = cpu::prove_component(&mut tables, cfg, rt, transcript(key, cfg, inputs))?;
        drop(tables);
        key.check(cfg, inputs, &proofs)?;
        let mut permits = Vec::new();
        for (kind, n) in key.layout {
            let mut permit = rt
                .budget
                .try_reserve(Cost::new(kind, n, cfg)?.proof, "pending recursive sibling")?;
            permit.mark_resident();
            permits.push(permit);
        }
        Ok(Witness {
            claim,
            proofs: proofs.into(),
            _permits: permits,
        })
    }
}

/// The stack has at most one completed sibling per height. The final
/// reduction combines the smaller subtrees from right to left.
struct Stack<T>(Vec<(usize, T)>);
impl<T> Stack<T> {
    fn push(
        &mut self,
        start: usize,
        len: usize,
        mut value: T,
        mut join: impl FnMut(usize, usize, T, T) -> Result<T, StarkError>,
    ) -> Result<(), StarkError> {
        let end = start + len;
        let mut lo = start;
        while self
            .0
            .last()
            .is_some_and(|&(prev, _)| lo - prev == end - lo)
        {
            let (prev, a) = self.0.pop().unwrap();
            lo = prev;
            value = join(lo, end - lo, a, value)?;
        }
        self.0.push((lo, value));
        Ok(())
    }
    fn finish(
        mut self,
        end: usize,
        mut join: impl FnMut(usize, usize, T, T) -> Result<T, StarkError>,
    ) -> Result<Option<T>, StarkError> {
        let Some((_, mut value)) = self.0.pop() else {
            return Ok(None);
        };
        while let Some((lo, a)) = self.0.pop() {
            value = join(lo, end - lo, a, value)?;
        }
        Ok(Some(value))
    }
}

struct Job<'a> {
    cfg: &'a FriConfig,
    rt: &'a HeterogeneousRuntime,
    seed: Option<[u8; 32]>,
    count: usize,
    global: [Ext4; 3],
}

struct Leaf {
    ordinal: usize,
    kind: ChipKind,
    table: SoaTable,
    range: Option<(usize, usize)>,
}
struct Admission {
    _scratch: Reservation,
    retained: Option<Reservation>,
    mode: StreamMode,
}

impl Leaf {
    fn admit(&self, job: &Job, prove: bool) -> Result<Admission, StarkError> {
        let budget = &job.rt.budget;
        let n = job.cfg.trace_rows(self.table.num_rows());
        let cost = Cost::new(self.kind, n, job.cfg)?;
        let fixed = self.table.reload_bytes() + cost.plan;
        let retained = if prove {
            Some(budget.try_reserve(cost.proof, "segment proof")?)
        } else {
            None
        };
        let (work, mode) = if !prove {
            (cost.root_only.max(cost.hiding), StreamMode::None)
        } else if fixed + cost.workspace <= budget.available() {
            (cost.workspace, StreamMode::None)
        } else if fixed + cost.aux_streamed <= budget.available()
            && cost.aux_streamed < cost.workspace
        {
            (cost.aux_streamed, StreamMode::AuxOnly)
        } else {
            [
                (cost.streamed, StreamMode::All),
                (cost.aux_streamed, StreamMode::AuxOnly),
                (cost.workspace, StreamMode::None),
            ]
            .into_iter()
            .min_by_key(|x| x.0)
            .unwrap()
        };
        Ok(Admission {
            _scratch: budget.try_reserve(fixed + work, self.kind.name())?,
            retained,
            mode,
        })
    }

    fn run(
        &self,
        job: &Job,
        digests: Option<&AstDigestLookup>,
        mut admission: Admission,
    ) -> Result<Output, StarkError> {
        let Job { rt, cfg, .. } = job;
        let n = cfg.trace_rows(self.table.num_rows());
        let mut plan = Plans::new(n, cfg);
        plan.rule_range = self.range;
        let secret = job.seed.map(|key| {
            let derive = |i: usize| *blake3::keyed_hash(&key, &(i as u64).to_le_bytes()).as_bytes();
            Secrets {
                seed: derive(self.ordinal),
                previous: derive((self.ordinal + job.count - 1) % job.count),
            }
        });
        let cols;
        let input = if let Some(slices) = self.table.all_col_slices() {
            MainTrace::Columns(slices)
        } else {
            let mut values = vec![vec![F::ZERO; self.table.num_rows()]; self.table.num_cols()];
            for (i, col) in values.iter_mut().enumerate() {
                self.table.read_col_into(&rt.ssd, i, 0, col)?;
            }
            cols = values;
            MainTrace::Columns(cols.iter().map(Vec::as_slice).collect())
        };
        let backend = rt.backend.as_ref();
        let header = |root: Digest, mask: Option<Digest>| {
            let mut v = vec![
                Ext4::from_u32(self.kind as u32),
                Ext4::from_base(F::from(n)),
            ];
            v.extend(digest(root));
            if let Some(m) = mask {
                v.extend(digest(m));
            }
            v
        };
        if let Some(digests) = digests {
            let oracle = secret.map(|s| Oracle::new(&plan, s, backend));
            let [z, a, b] = job.global;
            let cp = prove_prepared(
                self.kind,
                &input,
                digests,
                z,
                a,
                b,
                cfg,
                backend,
                &plan,
                oracle,
                None,
                None,
                true,
                admission.mode,
                (admission.mode != StreamMode::None).then_some(&rt.ssd),
                2,
            )?;
            let mut permit = admission.retained.take().unwrap();
            permit.mark_resident();
            Ok(Output {
                header: header(cp.main_root, cp.hiding.as_ref().map(|h| h.root)),
                proof: Some((cp, permit)),
            })
        } else {
            let root = plan.commit_root_only(&input, secret.map(|s| s.seed), 2, backend)?;
            let mask = secret.map(|s| Oracle::new(&plan, s, backend).tree.root());
            Ok(Output {
                header: header(root, mask),
                proof: None,
            })
        }
    }
}

struct Output {
    header: Vec<Ext4>,
    proof: Option<(ChipStarkProof, Reservation)>,
}

fn witness(start: usize, len: usize, outputs: impl IntoIterator<Item = Output>) -> Witness {
    let mut claim = Claim::default();
    let mut proofs = Vec::new();
    let mut permits = Vec::new();
    let mut words = vec![
        Ext4::from_base(F::from(start)),
        Ext4::from_base(F::from(len)),
    ];
    for out in outputs {
        words.extend(out.header);
        if let Some((cp, permit)) = out.proof {
            claim.sum += cp.claimed_logup_sum;
            if let Some(h) = &cp.hiding {
                for (a, b) in claim.edges.iter_mut().zip(h.shared) {
                    *a += b;
                }
            }
            proofs.push(cp);
            permits.push(permit);
        }
    }
    claim.root = poseidon2_hash(&words.into_iter().flat_map(|x| x.0).collect::<Vec<_>>());
    Witness {
        claim,
        proofs,
        _permits: permits,
    }
}

impl Job<'_> {
    fn wave(
        &self,
        leaves: &[Leaf],
        digests: Option<&AstDigestLookup>,
    ) -> Result<Vec<Output>, StarkError> {
        let limit = if self.rt.budget.pressure() == MemoryPressure::Normal {
            rayon::current_num_threads().min(16)
        } else {
            1
        };
        let mut wave = Vec::new();
        for leaf in leaves.iter().take(limit) {
            match leaf.admit(self, digests.is_some()) {
                Ok(a) => wave.push((leaf, a)),
                Err(StarkError::Budget(_)) if !wave.is_empty() => break,
                Err(e) => return Err(e),
            }
        }
        wave.into_par_iter()
            .map(|(l, a)| l.run(self, digests, a))
            .collect()
    }

    fn globals(
        &self,
        tables: &[Leaf],
        digests: Option<&AstDigestLookup>,
    ) -> Result<Witness, StarkError> {
        let mut outputs = Vec::new();
        while outputs.len() < tables.len() {
            outputs.extend(self.wave(&tables[outputs.len()..], digests)?);
        }
        Ok(witness(0, 0, outputs))
    }

    fn root(&self, globals: &[Leaf], mut rules: &[Leaf], end: usize) -> Result<Digest, StarkError> {
        let base = self.globals(globals, None)?.claim.root;
        let mut stack = Stack(Vec::new());
        let merge = |_, _, a: Digest, b: Digest| Ok(poseidon2_compress(&a, &b));
        while !rules.is_empty() {
            let outputs = self.wave(rules, None)?;
            let (done, rest) = rules.split_at(outputs.len());
            rules = rest;
            for (leaf, out) in done.iter().zip(outputs) {
                let (lo, len) = leaf.range.unwrap();
                stack.push(lo, len, witness(lo, len, [out]).claim.root, merge)?;
            }
        }
        Ok(stack
            .finish(end, merge)?
            .map_or(base, |r| poseidon2_compress(&base, &r)))
    }
}

impl RecursiveKey {
    /// Generate a reusable verification key with the prover's memory budget.
    pub fn for_prover(
        expected: &PublicStatement,
        cfg: &FriConfig,
        cap: usize,
        rt: &HeterogeneousRuntime,
    ) -> Result<Self, StarkError> {
        let mut permit = None;
        Self::compile(expected, cfg, cap, &mut |bytes| {
            drop(permit.take());
            permit = Some(rt.budget.try_reserve(bytes, "recursive key generation")?);
            Ok(())
        })
    }

    /// Consume the lowering segments. Both passes use the same ordering,
    /// masks and domains, independent of the number of available workers.
    pub fn prove(
        &self,
        mut ir: RelationalIrProgram,
        rt: &HeterogeneousRuntime,
    ) -> Result<RecursiveProof, StarkError> {
        if ir.statement.table_domains != self.domains
            || ir.statement.total_proof_steps != self.steps
            || ir.segments.len() != proof_segment_count(self.steps, self.cap)
        {
            return Err(invalid());
        }
        let _index = rt
            .budget
            .try_reserve(ir.segments.len() as u64 * 256, "recursive segment index")?;
        let mut globals = Vec::new();
        let mut rules = Vec::new();
        let Child::Globals(tables) = &self.root.left else {
            return Err(invalid());
        };
        let count = ir.segments.len();
        let mut cursor = 0;
        for (i, segment) in std::mem::take(&mut ir.segments).into_iter().enumerate() {
            let lo = cursor;
            let remaining = self.steps - lo;
            let len = if remaining < self.cap && i + 1 < count {
                remaining.next_power_of_two() / 2
            } else {
                remaining.min(self.cap)
            };
            cursor += len;
            if segment.segment_id != i || segment.proof_step_range != (lo, lo + len) {
                return Err(invalid());
            }
            for (kind, table) in segment.tables {
                if !ChipKind::PROGRAM.contains(&kind) || table.num_cols() != kind.num_cols() {
                    return Err(invalid());
                }
                let range = if kind == ChipKind::ProofRuleTable {
                    if rules.len() != i || table.num_rows() != len.max(8).next_power_of_two() {
                        return Err(invalid());
                    }
                    if len == 0 {
                        continue;
                    }
                    Some((lo, len))
                } else {
                    if i != 0 {
                        return Err(invalid());
                    }
                    let n = self.domains[kind as usize];
                    if n == 0 {
                        continue;
                    }
                    if table.num_rows() != n
                        || tables.get(globals.len()) != Some(&(kind, self.cfg.trace_rows(n)))
                    {
                        return Err(invalid());
                    }
                    None
                };
                if range.is_some() {
                    rules.push(Leaf {
                        ordinal: tables.len() + i,
                        kind,
                        table,
                        range,
                    });
                } else {
                    globals.push(Leaf {
                        ordinal: globals.len(),
                        kind,
                        table,
                        range,
                    });
                }
            }
        }
        if globals.len() != tables.len() || rules.len() != if self.steps == 0 { 0 } else { count } {
            return Err(invalid());
        }
        let mut job = Job {
            cfg: &self.cfg,
            rt,
            seed: self.cfg.zero_knowledge.then(random_mask_seed).transpose()?,
            count: globals.len() + rules.len(),
            global: [Ext4::ZERO; 3],
        };
        let mut peak = 0;
        let mut minimum = 0;
        for reduction in self.rules.values().chain([&self.root]) {
            let layout = reduction.key.layout;
            let inputs: u64 = layout
                .iter()
                .map(|&(k, n)| (4 * k.num_cols() * n.max(16)) as u64)
                .sum();
            minimum = minimum.max(inputs + reduction.witness_bytes(&self.cfg));
            let mut workspace = 0;
            let mut retained = 0;
            for (kind, n) in layout {
                let c = Cost::new(kind, n, &self.cfg)?;
                let input = (4 * kind.num_cols() * n.max(16)) as u64;
                minimum = minimum.max(input + c.minimum_workspace() + c.proof + c.plan);
                workspace = workspace.max(c.minimum_workspace());
                retained += c.proof + c.plan;
            }
            peak = peak.max(inputs + retained + workspace);
        }
        if minimum > rt.budget.max_ram_bytes() {
            return Err(zkhol_store::BudgetError {
                phase: "recursive reduction workspace".into(),
                required: minimum,
                available: rt.budget.max_ram_bytes(),
            }
            .into());
        }
        let digest_bytes = ir.digest_bytes();
        for leaf in rules.iter_mut().rev().chain(globals.iter_mut().rev()) {
            if rt.budget.available() >= peak + digest_bytes {
                break;
            }
            leaf.table.spill_to_ssd(&rt.ssd)?;
        }
        // Recheck actual headroom after releasing cold inputs. The permits
        // for the selected resident or streamed mode are acquired on dispatch.
        drop(
            rt.budget
                .try_reserve(minimum, "recursive reduction workspace")?,
        );
        let root = job.root(&globals, &rules, self.steps)?;
        job.global = self.challenges(&ir.statement, root)?;
        let mut permit = rt.budget.try_reserve(digest_bytes, "segment AST digests")?;
        let digests = ir.compute_ast_digests(job.global[0]);
        permit.mark_resident();
        let base = job.globals(&globals, Some(&digests))?;
        drop(globals);
        let join = |lo, len, a, b| {
            self.rules
                .get(&len)
                .ok_or_else(invalid)?
                .prove(&job, lo, a, Some(b))
        };
        let mut stack = Stack(Vec::new());
        let mut remaining = rules.into_iter();
        while !remaining.as_slice().is_empty() {
            let outputs = job.wave(remaining.as_slice(), Some(&digests))?;
            for out in outputs {
                let leaf = remaining.next().unwrap();
                let (lo, len) = leaf.range.unwrap();
                drop(leaf);
                stack.push(lo, len, witness(lo, len, [out]), join)?;
            }
        }
        drop((remaining, digests, permit));
        let rule_proof = stack.finish(self.steps, join)?;
        let result = self.root.prove(&job, 0, base, rule_proof)?;
        if result.claim.root != root {
            return Err(invalid());
        }
        let proof = RecursiveProof {
            root,
            tables: result.proofs.try_into().map_err(|_| invalid())?,
        };
        self.verify(&proof, &ir.statement)?;
        Ok(proof)
    }
}

#[cfg(test)]
#[test]
fn ordered_stack_covers_partial_and_split_tails() {
    fn join(
        lo: usize,
        len: usize,
        a: (usize, usize),
        b: (usize, usize),
    ) -> Result<(usize, usize), StarkError> {
        assert_eq!(a.0, lo);
        assert_eq!(a.1, b.0);
        assert_eq!(b.1, lo + len);
        Ok((lo, lo + len))
    }
    for (total, cap) in (1..90).map(|n| (n, 3)).chain([
        (16385, 32768),
        (5 * 65536 + 49152, 65536),
        (17 * 32768, 32768),
    ]) {
        let count = proof_segment_count(total, cap);
        let mut stack = Stack(Vec::new());
        let mut lo = 0;
        for i in 0..count {
            let remaining = total - lo;
            let len = if remaining < cap && i + 1 < count {
                remaining.next_power_of_two() / 2
            } else {
                remaining.min(cap)
            };
            stack.push(lo, len, (lo, lo + len), join).unwrap();
            assert!(stack.0.len() <= count.ilog2() as usize + 2);
            lo += len;
        }
        assert_eq!(stack.finish(total, join).unwrap(), Some((0, total)));
    }
}
