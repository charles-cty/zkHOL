use super::*;
use crate::{
    schedule::Cost,
    stark::{Commitment, Plans, prove_prepared},
};
use rayon::prelude::*;
use std::{collections::BTreeMap, sync::Arc};
use zkhol_store::{MemoryPressure, Reservation, SoaTable};

type Task<'a> = (usize, ChipKind, &'a mut SoaTable, &'a mut Entry);
type Admission = (Arc<Plans>, Reservation, bool);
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
    proof: Reservation,
}

pub(super) fn prove(
    ir: &mut RelationalIrProgram,
    cfg: &FriConfig,
    rt: &HeterogeneousRuntime,
    transcript: &mut Transcript,
) -> Result<Vec<AggregationTree>, StarkError> {
    let profile = std::env::var_os("ZKHOL_PROFILE").is_some();
    let start = std::time::Instant::now();
    let mut entries = Vec::new();
    let mut plans = PlanCache::new();
    let digest_bytes = ir.digest_bytes();
    let mut largest = 0;
    // Commit in canonical order. Keep only optional state that leaves room
    // for a full proof. Spilled tables can be reused after a previous run.
    for seg in &mut ir.segments {
        for (chip, tbl) in &mut seg.tables {
            let was_spilled = tbl.is_spilled();
            if was_spilled {
                if rt.budget.available() < tbl.reload_bytes() + largest {
                    evict(&mut entries, &mut plans);
                }
                tbl.reload_from_ssd(&rt.ssd)?;
            }
            if !tbl.col_slice(0).unwrap().iter().any(|x| !x.is_zero()) {
                entries.push(None);
                continue;
            }
            let n = tbl.num_rows();
            let cost = Cost::new(*chip, n, cfg)?;
            largest = largest.max(cost.workspace);
            let need = cost.main + cost.proof + cost.plan + digest_bytes + largest;
            if rt.budget.available() < need {
                evict(&mut entries, &mut plans);
            }
            let proof = rt.budget.try_reserve(cost.proof, "retained chip proof")?;
            let p = plan(&mut plans, rt, n, cost, cfg)?;
            let (permit, stream) = match rt.budget.try_reserve(cost.main, chip.name()) {
                Ok(permit) => (permit, false),
                Err(_) if cost.streamed_main < cost.main => (
                    rt.budget.try_reserve(cost.streamed_main, chip.name())?,
                    true,
                ),
                Err(e) => return Err(e.into()),
            };
            let main = p.commit(
                tbl.all_col_slices()
                    .unwrap()
                    .into_iter()
                    .map(<[_]>::to_vec)
                    .collect(),
                rt.backend.as_ref(),
                stream.then_some(&rt.ssd),
            )?;
            let root = main.tree.root();
            transcript.absorb_u64(seg.segment_id as u64);
            transcript.absorb_u64(*chip as u64);
            transcript.absorb_digest(&root);
            let cache = !stream
                && !was_spilled
                && rt.budget.pressure() == MemoryPressure::Normal
                && rt.budget.available() > largest + digest_bytes;
            let cached = cache.then_some((main, permit));
            entries.push(Some(Entry {
                root,
                cost,
                cached,
                proof,
            }));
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
            "CPU main commitments {:.2} ms, {} cached, {} NTT plans",
            start.elapsed().as_secs_f64() * 1000.,
            entries
                .iter()
                .flatten()
                .filter(|e| e.cached.is_some())
                .count(),
            plans.len()
        );
    }
    let zeta = transcript.challenge_ext4();
    let alpha = transcript.challenge_ext4();
    let beta = transcript.challenge_ext4();
    if rt.budget.available() < largest + digest_bytes {
        evict(&mut entries, &mut plans);
    }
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
        let serial = matches!(
            rt.budget.pressure(),
            MemoryPressure::HardSpill | MemoryPressure::Critical
        );
        let limit = if matches!(
            rt.budget.pressure(),
            MemoryPressure::Normal | MemoryPressure::LimitCache
        ) {
            rayon::current_num_threads().min(16)
        } else {
            1
        };
        let (_, _, table, e) = &tasks[0];
        if rt.budget.available() < e.cost.workspace + e.cost.plan + table.reload_bytes() {
            plans.clear();
            for (_, _, _, e) in tasks.iter_mut() {
                e.cached = None;
            }
        }
        for (_, kind, table, entry) in tasks.iter_mut().take(limit) {
            let n = table.num_rows();
            let cost = entry.cost;
            if !batch.is_empty()
                && (n >= 2048
                    || rt.budget.available() < cost.workspace + cost.plan + table.reload_bytes())
            {
                break;
            }
            if table.is_spilled() {
                table.reload_from_ssd(&rt.ssd)?;
            }
            let p = plan(&mut plans, rt, n, cost, cfg)?;
            let need = cost.workspace - if entry.cached.is_some() { cost.main } else { 0 };
            let (permit, stream) = match rt.budget.try_reserve(need, kind.name()) {
                Ok(permit) => (permit, false),
                Err(_) if !batch.is_empty() => break,
                Err(_) if cost.streamed < need => {
                    entry.cached = None;
                    (rt.budget.try_reserve(cost.streamed, kind.name())?, true)
                }
                Err(e) => return Err(e.into()),
            };
            batch.push((p, permit, stream));
            if n >= 2048 {
                break;
            }
        }
        let count = batch.len();
        let work = |((_, kind, table, entry), (p, _permit, stream)): (&mut Task<'_>, Admission)| {
            let began = std::time::Instant::now();
            let (main, _cached_permit) = entry.cached.take().unzip();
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
                !serial && !stream,
                stream.then_some(&rt.ssd),
            )?;
            if proof.main_root != entry.root {
                return Err(StarkError::VerificationFailed(
                    "main commitment changed during proving".into(),
                ));
            }
            if profile {
                eprintln!(
                    "CPU {} rows={} cached={} streamed={} {:.2} ms",
                    kind.name(),
                    table.num_rows(),
                    _cached_permit.is_some(),
                    stream,
                    began.elapsed().as_secs_f64() * 1000.
                );
            }
            Ok(proof)
        };
        // An indexed collection preserves the first failing chip even if
        // several chips reject the same inconsistent witness.
        let (current, remaining) = tasks.split_at_mut(count);
        tasks = remaining;
        let proofs: Vec<_> = current
            .par_iter_mut()
            .zip(batch.into_par_iter())
            .map(work)
            .collect();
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

fn evict(entries: &mut [Option<Entry>], plans: &mut PlanCache) {
    plans.clear();
    for entry in entries.iter_mut().flatten() {
        entry.cached = None;
    }
}
