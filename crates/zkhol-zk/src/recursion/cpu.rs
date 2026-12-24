use super::layout::{Domain, MainTrace, Table};
use super::*;
use crate::{
    schedule::{Cost, split_proof_bytes},
    stark::{
        Commitment, Mask, Oracle, Plans, Prepared, Secrets, StreamMode, prove_prepared,
        random_mask_seed,
    },
};
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
use zkhol_store::{MemoryPressure, Reservation};

type Task<'a, 'b> = (usize, ChipKind, &'a mut Table<'b>, &'a mut Entry);
type Admission = (Arc<Plans>, Reservation, StreamMode, usize);
type PlanCache = BTreeMap<usize, (Arc<Plans>, Reservation)>;

fn plan(
    cache: &mut PlanCache,
    rt: &HeterogeneousRuntime,
    n: usize,
    cost: Cost,
    cfg: &FriConfig,
) -> Result<Arc<Plans>, StarkError> {
    if let Some((p, _)) = cache.get(&n) {
        return Ok(p.clone());
    }
    let permit = rt
        .budget
        .try_reserve(cost.plan, "NTT plan and shift powers")?;
    let p = Arc::new(Plans::new(n, cfg));
    cache.insert(n, (p.clone(), permit));
    Ok(p)
}

struct Entry {
    root: Digest,
    cost: Cost,
    cached: Option<(Commitment, Reservation)>,
    device: Option<zkhol_backend::engine::ResidentMain>,
    proof: Reservation,
    prefetched: Option<(Vec<Vec<BabyBear>>, Reservation)>,
    secrets: Option<Secrets>,
    mask_root: Option<Digest>,
    hiding: Option<(Oracle, Reservation)>,
}

impl Entry {
    fn cached_hiding_bytes(&self) -> u64 {
        if self.hiding.is_some() {
            self.cost.hiding
        } else {
            0
        }
    }
}
fn stream_batch_cols(pressure: MemoryPressure) -> usize {
    match pressure {
        MemoryPressure::Normal | MemoryPressure::LimitCache => 4,
        MemoryPressure::SoftSpill => 4,
        MemoryPressure::HardSpill => 2,
        MemoryPressure::Critical => 1,
    }
}

/// Evict cached commitments selectively (largest/farthest first) and only drop
/// unused NTT plans if still short of `need` bytes.
fn evict_for(
    entries: &mut [Option<Entry>],
    plans: &mut PlanCache,
    rt: &HeterogeneousRuntime,
    need: u64,
    keep_plan_n: Option<usize>,
) {
    if rt.budget.available() >= need {
        return;
    }
    // Evict farthest-in-future cached commitments first (reverse canonical order)
    // so early Phase-2 chips keep their cached main commitments hot.
    for entry in entries.iter_mut().rev().flatten() {
        if entry.hiding.take().is_some() && rt.budget.available() >= need {
            return;
        }
        if entry.cached.take().is_some() && rt.budget.available() >= need {
            return;
        }
    }
    if rt.budget.available() >= need {
        return;
    }
    let stale: Vec<usize> = plans
        .keys()
        .copied()
        .filter(|&k| Some(k) != keep_plan_n)
        .collect();
    for k in stale {
        plans.remove(&k);
        if rt.budget.available() >= need {
            return;
        }
    }
}

fn evict_tasks_for(
    tasks: &mut [Task<'_, '_>],
    plans: &mut PlanCache,
    rt: &HeterogeneousRuntime,
    need: u64,
    keep_plan_n: Option<usize>,
) {
    if rt.budget.available() >= need {
        return;
    }
    for (_, _, _, entry) in tasks.iter_mut().rev() {
        if entry.hiding.take().is_some() && rt.budget.available() >= need {
            return;
        }
        if entry.cached.take().is_some() && rt.budget.available() >= need {
            return;
        }
    }
    if rt.budget.available() >= need {
        return;
    }
    let stale: Vec<usize> = plans
        .keys()
        .copied()
        .filter(|&k| Some(k) != keep_plan_n)
        .collect();
    for k in stale {
        plans.remove(&k);
        if rt.budget.available() >= need {
            return;
        }
    }
}

fn table_cost(
    table: &Table<'_>,
    chip: ChipKind,
    n: usize,
    cfg: &FriConfig,
) -> Result<Cost, StarkError> {
    match table {
        Table::Single(_) => Cost::new(chip, n, cfg),
        Table::Split(rows) => Cost::split_rules(n, rows.tile(), cfg),
    }
}

struct Commitments {
    entries: Vec<Option<Entry>>,
    plans: PlanCache,
    largest: u64,
}

fn commit_tables(
    segments: &mut [Domain<'_>],
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
    digest_bytes: u64,
) -> Result<Commitments, StarkError> {
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let start = std::time::Instant::now();
    let mut entries = Vec::new();
    let mut plans = PlanCache::new();
    let mut largest = 0;
    // Detect an impossible workspace before computing or spilling any roots.
    // Check the smallest supported mode against the hard process target.
    for seg in segments.iter() {
        for (chip, table) in &seg.tables {
            let n = cfg.trace_rows(table.num_rows());
            let cost = table_cost(table, *chip, n, cfg)?;
            let required = cost.minimum_workspace();
            if required > rt.budget.max_ram_bytes() {
                return Err(zkhol_store::BudgetError {
                    phase: format!("{} workspace ({} padded rows)", chip.name(), n),
                    required,
                    available: rt.budget.max_ram_bytes(),
                }
                .into());
            }
        }
    }
    let mut slots = if cfg.blowup == 4 && rt.plan.active_cuda_device.is_some() {
        let tables: Vec<_> = segments
            .iter()
            .flat_map(|seg| &seg.tables)
            .filter_map(|(chip, table)| match table {
                Table::Single(t) => Some((*chip, cfg.trace_rows(t.num_rows()))),
                Table::Split(_) => None,
            })
            .collect();
        rt.backend.plan_main(&tables, cfg.zero_knowledge)
    } else {
        Vec::new()
    }
    .into_iter();
    // Commit in canonical order. Keep only optional state that leaves room
    // for a full proof. When a commitment will not be cached, use the zero-SSD
    // streaming root path so we never write and immediately delete LDE files.
    for seg in segments {
        for (chip, tbl) in &mut seg.tables {
            let mut slot = None;
            let mut was_spilled = false;
            if let Table::Single(table) = tbl {
                slot = slots.next().flatten();
                was_spilled = table.is_spilled();
                if was_spilled {
                    let need = table.reload_bytes() + largest;
                    evict_for(&mut entries, &mut plans, rt, need, None);
                    table.reload_from_ssd(&rt.ssd)?;
                }
                if !table.col_slice(0).unwrap().iter().any(|x| !x.is_zero()) {
                    entries.push(None);
                    continue;
                }
            }
            let n = cfg.trace_rows(tbl.num_rows());
            let cost = table_cost(tbl, *chip, n, cfg)?;
            largest = largest.max(cost.workspace);
            let plan_need = if plans.contains_key(&n) { 0 } else { cost.plan };
            let min_need = cost.root_only + cost.proof + plan_need + digest_bytes;
            evict_for(&mut entries, &mut plans, rt, min_need, Some(n));
            let proof = rt.budget.try_reserve(cost.proof, "retained chip proof")?;
            let p = plan(&mut plans, rt, n, cost, cfg)?;
            let pressure = rt.budget.pressure();
            let want_cache = !was_spilled
                && matches!(
                    pressure,
                    MemoryPressure::Normal | MemoryPressure::LimitCache
                )
                && rt.budget.available() >= cost.main + largest + digest_bytes;
            let input = tbl.input()?;
            let secret = cfg.zero_knowledge.then(random_mask_seed).transpose()?;
            // Only the fixed verifier instructions are public. The lookup
            // masks and the rest of this STARK still use a fresh secret.
            let mask_seed = secret.filter(|_| *chip != ChipKind::VerifierCode);
            let device = slot.and_then(|slot| {
                let MainTrace::Columns(cols) = &input else {
                    return None;
                };
                let _permit = if mask_seed.is_some() {
                    Some(
                        rt.budget
                            .try_reserve((n * chip.num_cols()) as u64, "CUDA trace mask")
                            .ok()?,
                    )
                } else {
                    None
                };
                let mask = mask_seed.map(|seed| {
                    Mask {
                        seed,
                        auxiliary: false,
                    }
                    .matrix(n, chip.num_cols())
                });
                rt.backend
                    .try_commit_main(slot, cols, &p.n, &p.lde, &p.powers, mask.as_deref())
            });
            let (root, cached) = if let Some(main) = &device {
                (main.root, None)
            } else if want_cache {
                match rt.budget.try_reserve(cost.main, chip.name()) {
                    Ok(permit) => {
                        let main =
                            p.commit_main(&input, mask_seed, rt.backend.as_ref(), None, 1)?;
                        let root = main.tree.root();
                        let keep = matches!(
                            rt.budget.pressure(),
                            MemoryPressure::Normal | MemoryPressure::LimitCache
                        ) && rt.budget.available() > largest + digest_bytes;
                        (root, keep.then_some((main, permit)))
                    }
                    Err(_) => {
                        let _permit = rt.budget.try_reserve(cost.root_only, chip.name())?;
                        let batch = stream_batch_cols(rt.budget.pressure());
                        (
                            p.commit_root_only(&input, mask_seed, batch, rt.backend.as_ref())?,
                            None,
                        )
                    }
                }
            } else {
                let batch = stream_batch_cols(pressure);
                let _permit = rt.budget.try_reserve(cost.root_only, chip.name())?;
                (
                    p.commit_root_only(&input, mask_seed, batch, rt.backend.as_ref())?,
                    None,
                )
            };
            entries.push(Some(Entry {
                root,
                cost,
                cached,
                device,
                proof,
                prefetched: None,
                secrets: secret.map(Secrets::single),
                mask_root: None,
                hiding: None,
            }));
            // Evict optional cached commitments before spilling an active table to SSD.
            if !was_spilled && rt.budget.available() < largest + digest_bytes {
                evict_for(
                    &mut entries,
                    &mut plans,
                    rt,
                    largest + digest_bytes,
                    Some(n),
                );
            }
            if let Table::Single(table) = tbl
                && (was_spilled
                    || rt.budget.available() < largest + digest_bytes
                    || matches!(
                        rt.budget.pressure(),
                        MemoryPressure::HardSpill | MemoryPressure::Critical
                    ))
            {
                table.spill_to_ssd(&rt.ssd)?;
            }
        }
    }

    if profile {
        eprintln!(
            "{} main commitments {:.2} ms, {} cached, {} device, {} NTT plans",
            rt.backend.name(),
            start.elapsed().as_secs_f64() * 1000.,
            entries
                .iter()
                .flatten()
                .filter(|e| e.cached.is_some())
                .count(),
            entries
                .iter()
                .flatten()
                .filter(|e| e.device.is_some())
                .count(),
            plans.len()
        );
    }
    Ok(Commitments {
        entries,
        plans,
        largest,
    })
}

/// Make room before borrowing the split input. The first segment owns
/// the global tables, so release later rule segments first.
fn spill_rule_inputs(
    source: &mut [zkhol_ir::IrSegment],
    public: &PublicStatement,
    digest_bytes: u64,
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<(), StarkError> {
    let cap = source
        .iter()
        .map(|seg| seg.proof_step_range.1 - seg.proof_step_range.0)
        .max()
        .unwrap();
    let need = split_proof_bytes(public, cap, cfg)? + digest_bytes;
    for seg in source.iter_mut().rev() {
        if rt.budget.available() >= need {
            break;
        }
        for (chip, table) in &mut seg.tables {
            if *chip == ChipKind::ProofRuleTable && table.resident_bytes() != 0 {
                table.spill_to_ssd(&rt.ssd)?;
            }
        }
    }
    Ok(())
}

pub(super) fn prove(
    ir: &mut RelationalIrProgram,
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<Vec<AggregationTree>, StarkError> {
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let digest_bytes = ir.digest_bytes();
    let (public, source, evaluate) = ir.proving_inputs();
    let _index = rt
        .budget
        .try_reserve(source.len() as u64 * 128, "rule segment index")?;
    let mut segments =
        layout::domains::<MAX_RULE_ROWS>(source, public.total_proof_steps, rt, |source| {
            spill_rule_inputs(source, public, digest_bytes, cfg, rt)
        })?;
    let statement = || {
        let start = std::time::Instant::now();
        let mut transcript = Transcript::new(PROGRAM_DOMAIN);
        absorb_statement(&mut transcript, public, cfg);
        if profile {
            eprintln!(
                "[zkHOL] Statement transcript {:.2} ms",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        transcript
    };
    // Reserve room for the statement JSON and field encoding only if
    // the host fallback, all plans and proof outputs can still fit.
    const TRANSCRIPT_BYTES: u64 = 64 << 20;
    let overlap = || -> Option<Reservation> {
        if rt.plan.active_cuda_device.is_none()
            || rayon::current_num_threads() < 2
            || rt.budget.pressure() != MemoryPressure::Normal
        {
            return None;
        }
        let mut peak = 0;
        let mut retained = digest_bytes.checked_add(TRANSCRIPT_BYTES)?;
        for (chip, table) in segments.iter().flat_map(|seg| &seg.tables) {
            let n = cfg.trace_rows(table.num_rows());
            let cost = table_cost(table, *chip, n, cfg).ok()?;
            peak = peak.max(cost.workspace);
            retained = retained.checked_add(cost.plan + cost.proof + table.reload_bytes())?;
        }
        if rt.budget.available() < retained.checked_add(peak)? {
            return None;
        }
        rt.budget
            .try_reserve(TRANSCRIPT_BYTES, "statement transcript")
            .ok()
    };
    let permit = overlap();
    let mut commit = || commit_tables(&mut segments, cfg, rt, digest_bytes);
    let (transcript, commitments) = if permit.is_some() {
        rayon::join(statement, commit)
    } else {
        (statement(), commit())
    };
    drop(permit);
    let commitments = commitments?;
    let entries = &commitments.entries;
    let mut domains = [0; ChipKind::PROGRAM.len()];
    for ((kind, table), entry) in segments[0].tables.iter().zip(entries) {
        if entry.is_some() {
            if domains[*kind as usize] != 0 {
                return Err(invalid_layout());
            }
            domains[*kind as usize] = table.num_rows();
        }
    }
    if domains != public.table_domains
        || (segments.len() == 2 && entries.last().is_none_or(Option::is_none))
    {
        return Err(invalid_layout());
    }
    let (results, [zeta, alpha, beta]) = finish_tables(
        &mut segments,
        cfg,
        rt,
        transcript,
        commitments,
        digest_bytes,
        evaluate,
    )?;
    let leaves: Vec<_> = segments
        .iter()
        .zip(results)
        .map(|(seg, chip_proofs)| {
            let segment_logup_sum = chip_proofs.iter().map(|p| p.claimed_logup_sum).sum();
            let segment_digest =
                compute_segment_digest(seg.segment_id, &chip_proofs, segment_logup_sum);
            AggregationTree::Leaf(Box::new(SegmentProof {
                segment_id: seg.segment_id,
                proof_step_range: seg.proof_step_range,
                chip_proofs,
                segment_logup_sum,
                segment_digest,
            }))
        })
        .collect();
    // Close the global lookup balance with the original challenges.
    let sum = public.public_logup_sum(zeta, alpha, beta);
    if !(leaves.iter().map(AggregationTree::logup_sum).sum::<Ext4>() + sum).is_zero() {
        return Err(StarkError::VerificationFailed(
            "unbalanced program lookups".into(),
        ));
    }
    Ok(leaves)
}

/// Verifier components use the program scheduler with an independent transcript.
/// The caller checks the lookup claim for its own public inputs.
pub(super) fn prove_component<const N: usize>(
    tables: &mut [(ChipKind, zkhol_store::SoaTable); N],
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
    transcript: Transcript,
) -> Result<([ChipStarkProof; N], [Ext4; 3]), StarkError> {
    if tables.iter().any(|(k, _)| ChipKind::PROGRAM.contains(k)) {
        return Err(invalid_layout());
    }
    let mut segments = [Domain {
        segment_id: 0,
        proof_step_range: (0, 0),
        tables: tables
            .iter_mut()
            .map(|(k, t)| (*k, Table::Single(t)))
            .collect(),
    }];
    let commitments = commit_tables(&mut segments, cfg, rt, 0)?;
    let (mut results, challenges) =
        finish_tables(&mut segments, cfg, rt, transcript, commitments, 0, |_| {
            zkhol_ir::AstDigestLookup {
                type_digests: Vec::new(),
                term_digests: Vec::new(),
                hyp_digests: Vec::new(),
            }
        })?;
    let proofs = results
        .pop()
        .unwrap()
        .try_into()
        .map_err(|_| invalid_layout())?;
    Ok((proofs, challenges))
}

type TableResults = (Vec<Vec<ChipStarkProof>>, [Ext4; 3]);

fn finish_tables(
    segments: &mut [Domain<'_>],
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
    mut transcript: Transcript,
    commitments: Commitments,
    digest_bytes: u64,
    evaluate: impl FnOnce(Ext4) -> zkhol_ir::AstDigestLookup,
) -> Result<TableResults, StarkError> {
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let Commitments {
        mut entries,
        mut plans,
        largest,
    } = commitments;
    // Adjacent tables share an edge seed. The edge contributions cancel
    // around the cycle, including across unequal domains.
    if cfg.zero_knowledge {
        let mut prev = entries
            .iter()
            .rev()
            .flatten()
            .find_map(|e| e.secrets.map(|s| s.seed));
        for entry in entries.iter_mut().flatten() {
            if let Some(key) = &mut entry.secrets {
                key.previous = prev.unwrap();
                prev = Some(key.seed);
            }
        }
    }
    // Replay exactly the order used by the verifier, skipping inactive tables.
    let tables = segments.iter().flat_map(|seg| {
        seg.tables
            .iter()
            .map(move |(chip, table)| (seg.segment_id, chip, cfg.trace_rows(table.num_rows())))
    });
    for (i, (id, chip, n)) in tables.enumerate() {
        if let Some(entry) = &entries[i] {
            if let Some(key) = entry.secrets {
                let cost = entry.cost;
                let plan_need = if plans.contains_key(&n) { 0 } else { cost.plan };
                let scratch = cost.hiding;
                evict_for(&mut entries, &mut plans, rt, scratch + plan_need, Some(n));
                let mut permit = rt.budget.try_reserve(scratch, "hiding commitment")?;
                let p = plan(&mut plans, rt, n, cost, cfg)?;
                let mask = Oracle::new(&p, key, rt.backend.as_ref());
                let entry = entries[i].as_mut().unwrap();
                entry.mask_root = Some(mask.tree.root());
                if rt.budget.pressure() == MemoryPressure::Normal
                    && rt.budget.available() >= largest + digest_bytes
                {
                    permit.mark_resident();
                    entry.hiding = Some((mask, permit));
                }
            }
            let entry = entries[i].as_ref().unwrap();
            transcript.absorb_u64(id as u64);
            transcript.absorb_u64(*chip as u64);
            transcript.absorb_digest(&entry.root);
            if let Some(root) = &entry.mask_root {
                transcript.absorb_digest(root);
            }
        }
    }
    let zeta = transcript.challenge_ext4();
    let alpha = transcript.challenge_ext4();
    let beta = transcript.challenge_ext4();
    evict_for(&mut entries, &mut plans, rt, largest + digest_bytes, None);
    let _digests = rt.budget.try_reserve(digest_bytes, "DAG digests")?;
    let digests = evaluate(zeta);
    let mut results: Vec<Vec<ChipStarkProof>> = (0..segments.len()).map(|_| Vec::new()).collect();
    let mut tasks: Vec<_> = segments
        .iter_mut()
        .enumerate()
        .flat_map(|(idx, seg)| {
            seg.tables
                .iter_mut()
                .map(move |(kind, table)| (idx, *kind, table))
        })
        .zip(entries.iter_mut())
        .filter_map(|((idx, kind, table), entry)| entry.as_mut().map(|e| (idx, kind, table, e)))
        .collect();
    // Batches own permits before starting Rayon work. Never block a worker
    // waiting for a permit held by a sibling in the same pool.
    let mut tasks = tasks.as_mut_slice();
    while !tasks.is_empty() {
        let mut batch = Vec::new();
        let pressure = rt.budget.pressure();
        let parallel_inner = pressure != MemoryPressure::Critical;
        let limit = if matches!(
            pressure,
            MemoryPressure::Normal | MemoryPressure::LimitCache
        ) {
            rayon::current_num_threads().min(16)
        } else {
            1
        };
        let first_n = cfg.trace_rows(tasks[0].2.num_rows());
        let first_need = tasks[0].3.cost.workspace
            - tasks[0].3.cached_hiding_bytes()
            - if tasks[0].3.cached.is_some() {
                tasks[0].3.cost.main
            } else {
                0
            }
            + if plans.contains_key(&first_n) {
                0
            } else {
                tasks[0].3.cost.plan
            }
            + tasks[0].2.reload_bytes();
        // Evict only later tasks if the head task needs more headroom.
        if rt.budget.available() < first_need && tasks.len() > 1 {
            evict_tasks_for(&mut tasks[1..], &mut plans, rt, first_need, Some(first_n));
        }
        for (_, kind, table, entry) in tasks.iter_mut().take(limit) {
            let n = cfg.trace_rows(table.num_rows());
            let cost = entry.cost;
            let plan_need = if plans.contains_key(&n) { 0 } else { cost.plan };
            let hidden = entry.cached_hiding_bytes();
            let need = cost.workspace - hidden - if entry.cached.is_some() { cost.main } else { 0 };
            if !batch.is_empty()
                && (n >= 2048 || rt.budget.available() < need + plan_need + table.reload_bytes())
            {
                break;
            }
            if let Table::Single(table) = table
                && table.is_spilled()
            {
                table.reload_from_ssd(&rt.ssd)?;
            }
            let p = plan(&mut plans, rt, n, cost, cfg)?;
            let aux_need =
                cost.aux_streamed - hidden - if entry.cached.is_some() { cost.main } else { 0 };
            let stream_cols = stream_batch_cols(rt.budget.pressure());
            let (permit, mode) = match rt.budget.try_reserve(need, kind.name()) {
                Ok(permit) => (permit, StreamMode::None),
                Err(_) if !batch.is_empty() => break,
                Err(_) if aux_need < need => match rt.budget.try_reserve(aux_need, kind.name()) {
                    Ok(permit) => (permit, StreamMode::AuxOnly),
                    Err(_) if cost.streamed - hidden < aux_need => {
                        entry.cached = None;
                        (
                            rt.budget.try_reserve(cost.streamed - hidden, kind.name())?,
                            StreamMode::All,
                        )
                    }
                    Err(e) => return Err(e.into()),
                },
                Err(_) if cost.streamed - hidden < need => {
                    entry.cached = None;
                    (
                        rt.budget.try_reserve(cost.streamed - hidden, kind.name())?,
                        StreamMode::All,
                    )
                }
                Err(e) => return Err(e.into()),
            };
            batch.push((p, permit, mode, stream_cols));
            if n >= 2048 {
                break;
            }
        }
        let count = batch.len();
        let work = |((_, kind, table, entry), (p, _permit, mode, stream_cols)): (
            &mut Task<'_, '_>,
            Admission,
        )| {
            let began = std::time::Instant::now();
            let (host, _cached_permit) = entry.cached.take().unzip();
            // Reserve the full host fallback even for a resident main. The
            // streamed modes reconstruct it within their own smaller budget.
            let main = host.map(Prepared::Host).or_else(|| {
                if mode == StreamMode::None {
                    entry.device.take().map(Prepared::Device)
                } else {
                    None
                }
            });
            let cached = main.is_some();
            let input = table.input()?;
            let (cached_mask, _mask_permit) = entry.hiding.take().unzip();
            let oracle = cached_mask.or_else(|| {
                entry
                    .secrets
                    .map(|key| Oracle::new(&p, key, rt.backend.as_ref()))
            });
            let proof = prove_prepared(
                *kind,
                &input,
                &digests,
                zeta,
                alpha,
                beta,
                cfg,
                rt.backend.as_ref(),
                &p,
                oracle,
                main,
                // The active workspace permit now covers the digest columns.
                entry.prefetched.take().map(|(cols, _permit)| cols),
                parallel_inner,
                mode,
                (mode != StreamMode::None).then_some(&rt.ssd),
                stream_cols,
            )?;
            if proof.main_root != entry.root
                || proof.hiding.as_ref().map(|h| h.root) != entry.mask_root
            {
                return Err(StarkError::VerificationFailed(
                    "main commitment changed during proving".into(),
                ));
            }
            if profile {
                eprintln!(
                    "{} {} rows={} cached={} mode={:?} {:.2} ms",
                    rt.backend.name(),
                    kind.name(),
                    table.num_rows(),
                    cached,
                    mode,
                    began.elapsed().as_secs_f64() * 1000.
                );
            }
            Ok(proof)
        };
        // An indexed collection preserves the first failing chip even if
        // several chips reject the same inconsistent witness.
        let (current, remaining) = tasks.split_at_mut(count);
        tasks = remaining;
        // One slot of lookahead. Only read resident inputs and keep the
        // reservation until the next chip has its own workspace permit.
        let prove_batch = || {
            current
                .par_iter_mut()
                .zip(batch.into_par_iter())
                .map(work)
                .collect::<Vec<_>>()
        };
        let proofs = if rayon::current_num_threads() > 1
            && pressure == MemoryPressure::Normal
            && rt.plan.active_cuda_device.is_some()
            && let Some((_, kind, Table::Single(table), entry)) = tasks.first_mut()
            && !table.is_spilled()
            && kind.num_aux_digests() != 0
            && table.num_rows() >= 2048
            && table.num_rows() == cfg.trace_rows(table.num_rows())
            && let Some(permit) = {
                let bytes = (table.num_rows() * kind.num_aux_digests() * 16) as u64;
                (rt.budget.available() >= entry.cost.workspace + entry.cost.plan + bytes)
                    .then(|| rt.budget.try_reserve(bytes, "next chip AST digests").ok())
                    .flatten()
            } {
            let cols = table.all_col_slices().unwrap();
            let (proofs, prepared) = rayon::join(prove_batch, || {
                crate::logup::ChipAuxTrace::gather(*kind, &cols, &digests)
            });
            entry.prefetched = Some((prepared, permit));
            proofs
        } else {
            prove_batch()
        };
        for ((idx, _, table, entry), proof) in current.iter_mut().zip(proofs) {
            results[*idx].push(proof?);
            entry.proof.mark_resident();
            if !tasks.is_empty()
                && rt.budget.available() < tasks[0].3.cost.workspace
                && let Table::Single(table) = table
            {
                table.spill_if_under_pressure(&rt.ssd)?;
            }
        }
    }
    Ok((results, [zeta, alpha, beta]))
}
