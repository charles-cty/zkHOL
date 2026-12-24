use super::*;
use crate::{
    schedule::Cost,
    stark::{Commitment, Plans, Prepared, StreamMode, prove_prepared},
};
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
use zkhol_store::{MemoryPressure, Reservation, SoaTable};

type Task<'a> = (usize, ChipKind, &'a mut SoaTable, &'a mut Entry);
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
    let p = Arc::new(Plans::new(n, cfg.blowup));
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
    tasks: &mut [Task<'_>],
    plans: &mut PlanCache,
    rt: &HeterogeneousRuntime,
    need: u64,
    keep_plan_n: Option<usize>,
) {
    if rt.budget.available() >= need {
        return;
    }
    for (_, _, _, entry) in tasks.iter_mut().rev() {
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

struct Commitments {
    entries: Vec<Option<Entry>>,
    plans: PlanCache,
    largest: u64,
}

fn commit_tables(
    segments: &mut [zkhol_ir::IrSegment],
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
            let n = table.num_rows();
            let cost = Cost::new(*chip, n, cfg)?;
            let required = cost.workspace.min(cost.aux_streamed).min(cost.streamed);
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
            .map(|(chip, table)| (*chip, table.num_rows()))
            .collect();
        rt.backend.plan_main(&tables)
    } else {
        Vec::new()
    }
    .into_iter();
    // Commit in canonical order. Keep only optional state that leaves room
    // for a full proof. When a commitment will not be cached, use the zero-SSD
    // streaming root path so we never write and immediately delete LDE files.
    for seg in segments {
        for (chip, tbl) in &mut seg.tables {
            let slot = slots.next().flatten();
            let was_spilled = tbl.is_spilled();
            if was_spilled {
                let need = tbl.reload_bytes() + largest;
                evict_for(&mut entries, &mut plans, rt, need, None);
                tbl.reload_from_ssd(&rt.ssd)?;
            }
            if !tbl.col_slice(0).unwrap().iter().any(|x| !x.is_zero()) {
                entries.push(None);
                continue;
            }
            let n = tbl.num_rows();
            let cost = Cost::new(*chip, n, cfg)?;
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
            let cols = tbl.all_col_slices().unwrap();
            let device = slot.and_then(|slot| {
                rt.backend
                    .try_commit_main(slot, &cols, &p.n, &p.lde, &p.powers)
            });
            let (root, cached) = if let Some(main) = &device {
                (main.root, None)
            } else if want_cache {
                match rt.budget.try_reserve(cost.main, chip.name()) {
                    Ok(permit) => {
                        let main = p.commit_slices(&cols, rt.backend.as_ref(), None, 1)?;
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
                        (p.commit_root_only(&cols, batch, rt.backend.as_ref()), None)
                    }
                }
            } else {
                let batch = stream_batch_cols(pressure);
                let _permit = rt.budget.try_reserve(cost.root_only, chip.name())?;
                (p.commit_root_only(&cols, batch, rt.backend.as_ref()), None)
            };
            entries.push(Some(Entry {
                root,
                cost,
                cached,
                device,
                proof,
                prefetched: None,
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
            if was_spilled
                || rt.budget.available() < largest + digest_bytes
                || matches!(
                    rt.budget.pressure(),
                    MemoryPressure::HardSpill | MemoryPressure::Critical
                )
            {
                tbl.spill_to_ssd(&rt.ssd)?;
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

pub(super) fn prove(
    ir: &mut RelationalIrProgram,
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
) -> Result<Vec<AggregationTree>, StarkError> {
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let digest_bytes = ir.digest_bytes();
    let statement = || {
        let start = std::time::Instant::now();
        let mut transcript = Transcript::new(PROGRAM_DOMAIN);
        absorb_statement(&mut transcript, &ir.statement, cfg);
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
        for (chip, table) in ir.segments.iter().flat_map(|seg| &seg.tables) {
            let cost = Cost::new(*chip, table.num_rows(), cfg).ok()?;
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
    let mut commit = || commit_tables(&mut ir.segments, cfg, rt, digest_bytes);
    let (mut transcript, commitments) = if permit.is_some() {
        rayon::join(statement, commit)
    } else {
        (statement(), commit())
    };
    drop(permit);
    let Commitments {
        mut entries,
        mut plans,
        largest,
    } = commitments?;
    // Replay exactly the order used by the verifier, skipping inactive tables.
    let tables = ir.segments.iter().flat_map(|seg| {
        seg.tables
            .iter()
            .map(move |(chip, _)| (seg.segment_id, chip))
    });
    for ((id, chip), entry) in tables.zip(&entries) {
        if let Some(entry) = entry {
            transcript.absorb_u64(id as u64);
            transcript.absorb_u64(*chip as u64);
            transcript.absorb_digest(&entry.root);
        }
    }
    let zeta = transcript.challenge_ext4();
    let alpha = transcript.challenge_ext4();
    let beta = transcript.challenge_ext4();
    evict_for(&mut entries, &mut plans, rt, largest + digest_bytes, None);
    let _digests = rt.budget.try_reserve(digest_bytes, "DAG digests")?;
    let digests = ir.compute_ast_digests(zeta);
    let mut results: Vec<Vec<ChipStarkProof>> =
        (0..ir.segments.len()).map(|_| Vec::new()).collect();
    let mut tasks: Vec<_> = ir
        .segments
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
        let first_n = tasks[0].2.num_rows();
        let first_need = tasks[0].3.cost.workspace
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
            let n = table.num_rows();
            let cost = entry.cost;
            let plan_need = if plans.contains_key(&n) { 0 } else { cost.plan };
            let need = cost.workspace - if entry.cached.is_some() { cost.main } else { 0 };
            if !batch.is_empty()
                && (n >= 2048 || rt.budget.available() < need + plan_need + table.reload_bytes())
            {
                break;
            }
            if table.is_spilled() {
                table.reload_from_ssd(&rt.ssd)?;
            }
            let p = plan(&mut plans, rt, n, cost, cfg)?;
            let aux_need = cost.aux_streamed - if entry.cached.is_some() { cost.main } else { 0 };
            let stream_cols = stream_batch_cols(rt.budget.pressure());
            let (permit, mode) = match rt.budget.try_reserve(need, kind.name()) {
                Ok(permit) => (permit, StreamMode::None),
                Err(_) if !batch.is_empty() => break,
                Err(_) if aux_need < need => match rt.budget.try_reserve(aux_need, kind.name()) {
                    Ok(permit) => (permit, StreamMode::AuxOnly),
                    Err(_) if cost.streamed < aux_need => {
                        entry.cached = None;
                        (
                            rt.budget.try_reserve(cost.streamed, kind.name())?,
                            StreamMode::All,
                        )
                    }
                    Err(e) => return Err(e.into()),
                },
                Err(_) if cost.streamed < need => {
                    entry.cached = None;
                    (
                        rt.budget.try_reserve(cost.streamed, kind.name())?,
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
            &mut Task<'_>,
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
            let cols = table.all_col_slices().unwrap();
            let proof = prove_prepared(
                *kind,
                &cols,
                &digests,
                zeta,
                alpha,
                beta,
                cfg,
                rt.backend.as_ref(),
                &p,
                main,
                // The active workspace permit now covers the digest columns.
                entry.prefetched.take().map(|(cols, _permit)| cols),
                parallel_inner,
                mode,
                (mode != StreamMode::None).then_some(&rt.ssd),
                stream_cols,
            )?;
            if proof.main_root != entry.root {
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
            && let Some((_, kind, table, entry)) = tasks.first_mut()
            && !table.is_spilled()
            && kind.num_aux_digests() != 0
            && table.num_rows() >= 2048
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
            if !tasks.is_empty() && rt.budget.available() < tasks[0].3.cost.workspace {
                table.spill_if_under_pressure(&rt.ssd)?;
            }
        }
    }
    let leaves: Vec<_> = ir
        .segments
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
    let sum = ir.statement.public_logup_sum(zeta, alpha, beta);
    if !(leaves.iter().map(AggregationTree::logup_sum).sum::<Ext4>() + sum).is_zero() {
        return Err(StarkError::VerificationFailed(
            "unbalanced program lookups".into(),
        ));
    }
    Ok(leaves)
}
