//! The host keeps the proof state. A device job can fail without changing
//! the input used by the CPU retry.
mod ffi;
use crate::engine::{
    AuxOpening, FriInput, LogupBatch, MainSlot, ResidentAux, ResidentMain, ResidentQuotient,
    generation,
};
use crate::{
    AirBatch, ComputeBackend, ComputeTier, CpuSimdBackend, DeepBatch, EncodedMatrix, FriPrefix,
    FriTail, GpuEligibilityPolicy, GpuStats, HardwarePlan, evaluate_gpu_eligibility,
};
use ffi::*;
use std::{
    ffi::CStr,
    mem::MaybeUninit,
    ptr,
    sync::{Arc, Mutex},
};
use zkhol_field::{BabyBear as F, Digest, Ext4, NttPlan, Transcript, ZERO_DIGEST};
use zkhol_ir::ChipKind;
use zkhol_store::MemoryBudget;

const MIN_ROWS: usize = 1024;
const MIN_VECTOR: usize = 1 << 18;
// Keep small jobs opportunistic. Large jobs can wait for this runtime's
// single stream instead of recomputing an entire chip on the CPU.
const WAIT_ROWS: usize = 16 * MIN_ROWS;
// Eight thousand extended rows also qualify for a resident FRI prefix.
const RESIDENT_ROWS: usize = 8 * MIN_ROWS;

fn error(code: i32) -> String {
    // SAFETY: CUDA returns a static, terminated error string.
    unsafe {
        CStr::from_ptr(zkhol_cuda_error(code))
            .to_string_lossy()
            .into_owned()
    }
}

#[derive(Clone, Copy, Debug)]
enum Job {
    Other,
    Encode,
    CommitAux,
    LogupCommit,
    OpenAux,
    Logup,
    Air,
    AirInterpolate,
    AirCommit,
    Interpolate,
    Evaluate(u64),
    Deep,
    Fold,
    Fri(u64),
    DeepFri(u64),
}

struct Device {
    handle: Handle,
    stats: GpuStats,
}

// SAFETY: The owning mutex serializes submissions. Each call sets the
// calling thread's current device and drains the stream before it returns.
unsafe impl Send for Device {}

struct CudaBackend {
    profile: bool,
    fri_tail: usize,
    device: Mutex<Device>,
    budget: Arc<MemoryBudget>,
    _staging: Option<zkhol_store::Reservation>,
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        let device = self.device.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: We own this handle and all jobs have completed.
        unsafe { zkhol_cuda_close(device.handle) };
        self.budget.set_live_vram(0);
    }
}

pub(super) fn select(
    plan: &mut HardwarePlan,
    policy: &GpuEligibilityPolicy,
    budget: &Arc<MemoryBudget>,
) -> Option<Arc<dyn ComputeBackend>> {
    let ram = budget.max_ram_bytes();
    // Leave room for the CUDA driver and its host allocations. A context
    // alone can consume more than a small CLI process target.
    if ram < 128 << 20 || !policy.allow_gpu {
        return None;
    }
    // Explicit CUDA ordinals are useful for diagnostics on older devices.
    // CPU-only mode and the host memory floor still take precedence.
    let requested = match std::env::var_os("ZKHOL_CUDA_DEVICE") {
        Some(value) => match value.to_string_lossy().parse::<i32>() {
            Ok(id) if id >= 0 => Some(id),
            _ => {
                eprintln!("Invalid ZKHOL_CUDA_DEVICE, using CPU");
                return None;
            }
        },
        None => None,
    };
    if requested.is_none()
        && !plan.detected_gpus.is_empty()
        && !plan.detected_gpus.iter().any(|g| g.eligible)
    {
        return None;
    }
    // CUDA_VISIBLE_DEVICES can hide or reorder devices relative to nvidia-smi.
    let mut count = 0;
    // SAFETY: The output points to an initialized int.
    let status = unsafe { zkhol_cuda_count(&mut count) };
    if status != 0 {
        eprintln!("CUDA discovery failed: {}", error(status));
        return None;
    }
    if let Some(id) = requested
        && id >= count
    {
        eprintln!("CUDA device {id} unavailable, using CPU");
        return None;
    }
    for id in 0..count {
        if requested.is_some_and(|wanted| id != wanted) {
            continue;
        }
        let mut info = MaybeUninit::<DeviceInfo>::uninit();
        // SAFETY: The query initializes the entire struct on success and
        // always terminates the device name.
        let info = unsafe {
            let status = zkhol_cuda_query_device(id, info.as_mut_ptr());
            if status != 0 {
                eprintln!("Cannot query CUDA device {id}: {}", error(status));
                continue;
            }
            info.assume_init()
        };
        let name = unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy();
        let profile = evaluate_gpu_eligibility(
            &name,
            info.major as u32,
            info.minor as u32,
            info.bytes >> 20,
            policy,
        );
        if requested.is_none() && (info.eligible == 0 || !profile.eligible) {
            continue;
        }
        match CudaBackend::open_with_budget(id, budget.clone()) {
            Ok(gpu) => {
                let mode = if requested.is_some() {
                    "explicit"
                } else {
                    "auto"
                };
                plan.active_cuda_device = Some(format!(
                    "CUDA {id} {name} ({mode}, cc {}.{}, {} MiB VRAM)",
                    info.major,
                    info.minor,
                    info.bytes >> 20
                ));
                if plan.detected_gpus.is_empty() {
                    plan.detected_gpus.push(profile);
                }
                return Some(Arc::new(gpu));
            }
            Err(reason) => eprintln!("Cannot initialize CUDA device {id}: {reason}"),
        }
    }
    None
}

// Resident commitments return only the root to the host.
#[derive(Clone, Copy, PartialEq)]
enum Output<'a> {
    Columns,
    Tree,
    Root,
    Resident {
        id: u64,
        offset: usize,
    },
    Main {
        id: u64,
        offset: usize,
        pool_words: usize,
        mask: Option<&'a [F]>,
    },
}

enum Input<'a> {
    Matrix(&'a [Vec<F>]),
    Extension(&'a [Ext4]),
    Leaves(&'a [Digest]),
}

fn output_pointers(cols: &mut [Vec<F>]) -> Vec<*mut u32> {
    cols.iter_mut().map(|c| c.as_mut_ptr().cast()).collect()
}

// NttPlan has public fields. Validate the sizes before exposing pointers.
fn twiddles(n: usize, stages: &[Vec<u32>]) -> Vec<*const u32> {
    assert_eq!(stages.len(), n.ilog2() as usize);
    stages
        .iter()
        .enumerate()
        .map(|(i, stage)| {
            assert_eq!(stage.len(), 1 << i);
            stage.as_ptr()
        })
        .collect()
}

impl CudaBackend {
    #[cfg(test)]
    fn open(id: i32, ram: u64) -> Result<Self, String> {
        Self::open_with_budget(id, MemoryBudget::process_target(ram))
    }

    fn open_with_budget(id: i32, budget: Arc<MemoryBudget>) -> Result<Self, String> {
        let ram = budget.max_ram_bytes();
        let mut handle = ptr::null_mut();
        let mut limit = 0;
        // SAFETY: Both output pointers are valid. Drop releases the context.
        let code = unsafe { zkhol_cuda_open(id, &mut handle, &mut limit) };
        if code != 0 {
            return Err(error(code));
        }
        // A short FRI layer has few independent blocks. On larger devices
        // keep more folds resident to reduce host hashing and copies.
        // SAFETY: The context was initialized by the successful open.
        let sms = unsafe { zkhol_cuda_sm_count(handle) }.clamp(1, 1024) as usize;
        budget.attach_device(limit as u64);
        // Optional pinned staging for batches of short, disjoint host columns.
        let bytes = (ram / 128).min(4 << 20);
        let staging = (bytes >= 1 << 20)
            .then(|| {
                let mut reservation = budget.try_reserve(bytes, "CUDA staging").ok()?;
                // SAFETY: The context owns and frees the pinned allocation.
                if unsafe { zkhol_cuda_stage(handle, bytes as usize) } != 0 {
                    return None;
                }
                reservation.mark_resident();
                Some(reservation)
            })
            .flatten();
        Ok(Self {
            profile: std::env::var_os("ZKHOL_PROFILE").is_some(),
            fri_tail: if sms >= 32 { 128 } else { 512 },
            device: Mutex::new(Device {
                handle,
                stats: GpuStats::default(),
            }),
            budget,
            _staging: staging,
        })
    }

    fn submit(&self, rows: usize, kind: Job, job: impl FnOnce(Handle) -> i32) -> bool {
        let mut dev = if rows >= WAIT_ROWS {
            self.device.lock().unwrap()
        } else if let Ok(device) = self.device.try_lock() {
            device
        } else {
            return false;
        };
        if dev.stats.failures != 0 {
            return false;
        }
        let started = self.profile.then(std::time::Instant::now);
        let code = job(dev.handle);
        if let Some(started) = started {
            eprintln!(
                "CUDA {kind:?} {:.3} ms",
                started.elapsed().as_secs_f64() * 1000.
            );
        }
        // SAFETY: The device remains locked throughout this query.
        self.budget
            .set_live_vram(unsafe { zkhol_cuda_allocated(dev.handle) } as u64);
        // A generation miss leaves the device usable for other chips.
        if code == -1 {
            return false;
        }
        if code != 0 {
            dev.stats.failures += 1;
            eprintln!("CUDA job failed, continuing on CPU: {}", error(code));
            return false;
        }
        dev.stats.batches += 1;
        match kind {
            Job::Encode | Job::CommitAux => dev.stats.encodings += 1,
            Job::LogupCommit => {
                dev.stats.logup += 1;
                dev.stats.encodings += 1;
            }
            Job::Logup => dev.stats.logup += 1,
            Job::Air => dev.stats.air += 1,
            Job::AirCommit | Job::AirInterpolate => {
                if matches!(kind, Job::AirCommit) {
                    dev.stats.encodings += 1;
                    dev.stats.resident_quotients += 1;
                }
                dev.stats.air += 1;
                dev.stats.interpolations += 1;
            }
            Job::Interpolate => dev.stats.interpolations += 1,
            Job::Evaluate(count) => dev.stats.evaluations += count,
            Job::Deep => {
                dev.stats.deep += 1;
                // SAFETY: The context is still locked after a successful DEEP job.
                dev.stats.trace_reused_bytes = unsafe { zkhol_cuda_trace_reused(dev.handle) };
            }
            Job::Fold => dev.stats.folds += 1,
            Job::Fri(count) | Job::DeepFri(count) => {
                if matches!(kind, Job::DeepFri(_)) {
                    dev.stats.deep += 1;
                    dev.stats.resident_deep += 1;
                    // SAFETY: The context is locked for the complete job.
                    dev.stats.trace_reused_bytes = unsafe { zkhol_cuda_trace_reused(dev.handle) };
                }
                dev.stats.folds += count;
                dev.stats.resident_folds += count;
            }
            Job::Other | Job::OpenAux => {}
        }
        true
    }

    fn fits(&self, rows: usize, width: usize) -> bool {
        rows <= (1 << 27)
            && rows.saturating_mul(width) <= u32::MAX as usize
            && rows.saturating_mul(width).saturating_mul(4) <= self.budget.max_vram_bytes() as usize
            && match self.device.try_lock() {
                Ok(dev) => dev.stats.failures == 0,
                Err(std::sync::TryLockError::WouldBlock) => rows >= WAIT_ROWS,
                Err(_) => false,
            }
    }

    fn vector(&self, dst: &mut [F], a: &[F], b: &[F], op: i32) -> bool {
        assert_eq!(a.len(), dst.len());
        assert_eq!(b.len(), dst.len());
        let n = dst.len();
        n >= MIN_VECTOR
            && self.fits(n, 2)
            && self.submit(n, Job::Other, |ctx| {
                // SAFETY: F is transparent over u32. All slices have n elements.
                unsafe {
                    zkhol_cuda_vector(
                        ctx,
                        dst.as_mut_ptr().cast(),
                        a.as_ptr().cast(),
                        b.as_ptr().cast(),
                        n,
                        op,
                    )
                }
            })
    }

    fn hash(&self, input: Input<'_>, tree: bool) -> Option<Vec<Digest>> {
        let mut batch = Batch {
            tree: tree.into(),
            ..Default::default()
        };
        let columns: Vec<*const u32>;
        let width = match input {
            Input::Matrix(cols) => {
                batch.rows = cols.first()?.len();
                assert!(cols.iter().all(|c| c.len() == batch.rows));
                batch.width = cols.len();
                columns = cols.iter().map(|c| c.as_ptr().cast()).collect();
                batch.columns = columns.as_ptr();
                cols.len()
            }
            Input::Extension(ext) => {
                batch.rows = ext.len();
                batch.width = 4;
                batch.packed = ext.as_ptr().cast();
                4
            }
            Input::Leaves(leaves) => {
                batch.rows = leaves.len();
                batch.width = 8;
                batch.packed = leaves.as_ptr().cast();
                0
            }
        };
        let rows = batch.rows;
        assert!(!tree || rows.is_power_of_two());
        let factor = if tree { 2 } else { 1 };
        if rows < MIN_ROWS || !self.fits(rows, width + factor * 8) {
            return None;
        }
        batch.n = rows;
        let mut out = vec![ZERO_DIGEST; rows * factor];
        batch.digests = out.as_mut_ptr().cast();
        // SAFETY: Representations are arrays of canonical u32 words. Column
        // pointers, packed input and output remain live through stream sync.
        self.submit(rows, Job::Other, |ctx| unsafe {
            zkhol_cuda_batch(ctx, &batch)
        })
        .then_some(out)
    }

    fn evaluate(&self, cols: &[Vec<F>], points: &[Ext4]) -> Option<Vec<Ext4>> {
        let n = cols.first()?.len();
        if n < MIN_ROWS / 4 || !self.fits(n, cols.len() * 2) {
            return None;
        }
        assert!(cols.iter().all(|c| c.len() == n));
        let columns: Vec<_> = cols.iter().map(|c| c.as_ptr().cast()).collect();
        let mut out = vec![Ext4::ZERO; cols.len() * points.len()];
        // SAFETY: The reduction writes one Ext4 per (point, column) pair.
        self.submit(n, Job::Evaluate(points.len() as u64), |ctx| unsafe {
            zkhol_cuda_evaluate_many(
                ctx,
                columns.as_ptr(),
                cols.len(),
                n,
                points.as_ptr().cast(),
                points.len(),
                out.as_mut_ptr().cast(),
            )
        })
        .then_some(out)
    }

    fn encode(
        &self,
        cols: &mut [Vec<F>],
        inverse: Option<&NttPlan>,
        forward: &NttPlan,
        powers: &[F],
        output: Output<'_>,
    ) -> Option<EncodedMatrix> {
        if forward.n < MIN_ROWS
            || !self.fits(
                forward.n,
                cols.len() + if output == Output::Tree { 16 } else { 1 },
            )
        {
            return None;
        }
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        // Keep the original evaluations for a retry if any transfer fails.
        let _reservation;
        let mut scratch = None;
        if inverse.is_some() {
            let bytes = cols.len().checked_mul(powers.len())?.checked_mul(4)?;
            _reservation = self
                .budget
                .try_reserve(bytes as u64, "CUDA interpolation output")
                .ok()?;
            scratch = Some(vec![vec![F::ZERO; powers.len()]; cols.len()]);
        }
        let result = self.extend(
            &input,
            inverse,
            forward,
            powers,
            scratch.as_deref_mut(),
            output,
        )?;
        if let Some(mut coefficients) = scratch {
            cols.swap_with_slice(&mut coefficients);
        }
        Some(result)
    }

    fn extend(
        &self,
        input: &[&[F]],
        inverse: Option<&NttPlan>,
        forward: &NttPlan,
        powers: &[F],
        coefficients: Option<&mut [Vec<F>]>,
        output: Output<'_>,
    ) -> Option<EncodedMatrix> {
        let n = inverse.map_or(powers.len(), |plan| plan.n);
        if powers.len() < n {
            return None;
        }
        let rows = forward.n;
        let width = input.len();
        let tree = output != Output::Columns;
        assert!(n > 0 && rows.is_power_of_two() && n <= rows);
        assert!(inverse.is_none() || n.is_power_of_two());
        assert!(input.iter().all(|c| c.len() == n));
        if width == 0 || rows < MIN_ROWS || !self.fits(rows, width + if tree { 16 } else { 1 }) {
            return None;
        }
        let src: Vec<*const u32> = input.iter().map(|c| c.as_ptr().cast()).collect();
        let mut columns = if matches!(
            output,
            Output::Root | Output::Resident { .. } | Output::Main { .. }
        ) {
            Vec::new()
        } else {
            vec![vec![F::ZERO; rows]; width]
        };
        let dest = output_pointers(&mut columns);
        let fwd = twiddles(rows, &forward.fwd_twiddles);
        let mut nodes = match output {
            Output::Tree => vec![ZERO_DIGEST; 2 * rows],
            Output::Root | Output::Resident { .. } | Output::Main { .. } => vec![ZERO_DIGEST],
            Output::Columns => Vec::new(),
        };
        let mut batch = Batch {
            width,
            n,
            rows,
            columns: src.as_ptr(),
            forward: fwd.as_ptr(),
            powers: powers.as_ptr().cast(),
            extended: if dest.is_empty() {
                ptr::null()
            } else {
                dest.as_ptr()
            },
            tree: match output {
                Output::Columns => 0,
                Output::Tree => 1,
                _ => 2,
            },
            ..Default::default()
        };
        if let Output::Main {
            id,
            offset,
            pool_words,
            mask,
        } = output
        {
            if let Some(values) = mask {
                batch.mask = values.as_ptr().cast();
            }
            batch.main_id = id;
            batch.offset = offset;
            batch.pool_words = pool_words;
        }
        if let Output::Resident { id, offset } = output {
            batch.aux_id = id;
            batch.offset = offset;
        }
        if tree {
            batch.digests = nodes.as_mut_ptr().cast();
        }
        let inv;
        let coeff;
        if let Some(plan) = inverse {
            assert_eq!(plan.n, n);
            inv = twiddles(n, &plan.inv_twiddles);
            batch.inverse = inv.as_ptr();
            batch.inv_n = plan.inv_n.0;
            if let Some(out) = coefficients {
                assert_eq!(out.len(), width);
                assert!(out.iter().all(|c| c.len() == n));
                coeff = output_pointers(out);
                batch.coefficients = coeff.as_ptr();
            }
        }
        // SAFETY: All lengths and stage counts are checked above. Every
        // pointer array outlives the call. Outputs are disjoint from inputs.
        let job = match output {
            Output::Resident { .. } => Job::CommitAux,
            Output::Columns => Job::Other,
            _ => Job::Encode,
        };
        self.submit(rows, job, |ctx| unsafe { zkhol_cuda_batch(ctx, &batch) })
            .then_some(EncodedMatrix { columns, nodes })
    }

    fn fri_words(rows: usize) -> usize {
        let depth = rows.ilog2() as usize;
        40 * rows + 256 * (1 + 8 * depth * (depth + 2))
    }

    fn aux_offset(
        &self,
        chip: ChipKind,
        coeffs: usize,
        rows: usize,
        cached: bool,
    ) -> Option<usize> {
        if rows > 1 << 27 {
            return None;
        }
        let width = chip.num_aux_cols();
        // Before DEEP the workspace must fit a quotient commitment and the
        // larger OOD reduction. FRI may overwrite main, but not aux or its tree.
        let main = chip.num_cols();
        let groups = coeffs.div_ceil(128);
        let reduction = (main * (coeffs + 8 * groups)).max(width * 16 * groups);
        let fri = Self::fri_words(rows);
        // Keep the quotient across FRI only if the pool fits both trees.
        // Otherwise the conventional quotient path can reuse FRI scratch.
        let upload = if cached { 0 } else { main * rows };
        let full = upload + 28 * rows + fri.max(reduction);
        let tail = width * coeffs + (width + 16) * rows;
        if self.fits(rows, (full + tail).div_ceil(rows)) {
            return Some(full);
        }
        let offset = (upload + (28 * rows).max(reduction)).max(fri);
        let words = offset + tail;
        if !self.fits(rows, words.div_ceil(rows)) {
            return None;
        }
        Some(offset)
    }

    fn evaluate_resident(
        &self,
        id: u64,
        rows: usize,
        width: usize,
        points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        let mut out = vec![Ext4::ZERO; 2 * width];
        // SAFETY: The device checks the generation and dimensions. Both
        // points and the point-major output live until the stream drains.
        self.submit(rows, Job::Evaluate(2), |ctx| unsafe {
            zkhol_cuda_aux_evaluate(
                ctx,
                id,
                width,
                rows / 4,
                points.as_ptr().cast(),
                out.as_mut_ptr().cast(),
            )
        })
        .then(|| {
            let second = out.split_off(width);
            (out, second)
        })
    }

    fn open_matrix(
        &self,
        id: u64,
        rows: usize,
        width: usize,
        indices: &[usize],
    ) -> Option<Vec<AuxOpening>> {
        if !(1..=256).contains(&indices.len()) || indices.iter().any(|&i| i >= rows) {
            return None;
        }
        let pitch = width + 8 * rows.ilog2() as usize;
        let ids: Vec<_> = indices.iter().map(|&i| i as u32).collect();
        let mut data = vec![F::ZERO; pitch * ids.len()];
        // SAFETY: Each checked index produces a row and log2(rows) digests.
        self.submit(rows, Job::OpenAux, |ctx| unsafe {
            zkhol_cuda_aux_open(
                ctx,
                id,
                rows,
                width,
                ids.len(),
                ids.as_ptr(),
                data.as_mut_ptr().cast(),
            )
        })
        .then(|| {
            data.chunks_exact(pitch)
                .map(|r| {
                    let (row, path) = r.split_at(width);
                    (
                        row.to_vec(),
                        path.chunks_exact(8)
                            .map(|d| d.try_into().unwrap())
                            .collect(),
                    )
                })
                .collect()
        })
    }

    fn air(
        &self,
        resident: Option<&ResidentAux>,
        b: &AirBatch<'_>,
        interpolation: Option<&Batch>,
        commitment: Option<(&Batch, u64, &mut u32)>,
    ) -> Option<Vec<Ext4>> {
        let n = b.points.len();
        let main_id = resident.map_or(0, |r| r.main_id);
        let stride = if main_id == 0 {
            b.main.first()?.len()
        } else {
            n
        };
        if n < MIN_ROWS || !self.fits(stride, b.main.len() + b.aux.len() + 5) {
            return None;
        }
        assert_eq!(
            b.main.len(),
            if main_id == 0 { b.chip.num_cols() } else { 0 }
        );
        let aux = b.chip.num_aux_cols();
        if let Some(r) = resident {
            assert!(b.aux.is_empty() && r.chip == b.chip && r.rows == n && stride == n);
        } else {
            assert_eq!(b.aux.len(), aux);
        }
        assert!(b.blowup > 0 && b.blowup <= n && (stride == n || stride == n + b.blowup));
        assert!(b.main.iter().chain(b.aux).all(|c| c.len() == stride));
        let input = [b.main, b.aux].concat();
        let columns: Vec<_> = input.iter().map(|c| c.as_ptr().cast()).collect();
        let (job, mut out) = if commitment.is_some() {
            (Job::AirCommit, Vec::new())
        } else if interpolation.is_some() {
            (Job::AirInterpolate, Vec::new())
        } else {
            (Job::Air, vec![Ext4::ZERO; n])
        };
        let c = b.challenges;
        let (quotient, quotient_id, bad) = commitment
            .map_or((ptr::null(), 0, ptr::null_mut()), |(q, id, bad)| {
                (ptr::from_ref(q), id, ptr::from_mut(bad))
            });
        let batch = Rows {
            quotient,
            quotient_id,
            bad,
            chip: b.chip as usize,
            main: b.chip.num_cols(),
            main_id,
            interpolation: interpolation.map_or(ptr::null(), std::ptr::from_ref),
            aux,
            digests: b.chip.num_aux_digests() * 4,
            n,
            stride,
            domain: b.domain_size,
            blowup: b.blowup,
            columns: columns.as_ptr(),
            points: b.points.as_ptr().cast(),
            out: out.as_mut_ptr().cast(),
            params: [c.alpha, c.beta, c.claimed_sum, c.zeta, c.lambda],
            last: b.g_last.0,
            aux_id: resident.map_or(0, |r| r.id),
            trace_id: resident
                .map_or_else(|| b.lease.map_or(0, |lease| lease.key(&input)), |r| r.id),
            ..Default::default()
        };
        // SAFETY: The generated kernel checks the chip layout. Each column
        // spans stride elements. Interpolation writes either four host
        // columns or a degree check result and a root. All buffers live
        // through stream synchronization.
        self.submit(n, job, |ctx| unsafe { zkhol_cuda_rows(ctx, &batch) })
            .then_some(out)
    }

    fn prepare_deep(
        &self,
        resident: Option<&ResidentAux>,
        quotient: Option<&ResidentQuotient>,
        b: &DeepBatch<'_>,
        columns: &mut Vec<*const u32>,
    ) -> Option<Deep> {
        let n = b.points.len();
        let width = if let Some(r) = resident {
            assert_eq!(n, r.rows);
            assert_eq!(b.common, r.chip.num_cols() + r.chip.num_aux_cols());
            if let Some(q) = quotient {
                if q.aux_id != r.id || !b.columns.is_empty() || q.rows != n {
                    return None;
                }
                b.common + 12
            } else {
                b.columns.len() + b.common
            }
        } else {
            b.columns.len()
        };
        if n < MIN_ROWS || width == 0 || !self.fits(n, width + 5 + (width * 4).div_ceil(n)) {
            return None;
        }
        assert!(b.common <= width && b.weights.len() == width);
        assert!(b.columns.iter().all(|c| c.len() == n));
        for z in [b.z, b.gz] {
            if z.0[1..].iter().all(|v| v.is_zero()) {
                assert!(!b.points.contains(&z.0[0]), "DEEP point on coset");
            }
        }
        // Only host columns have pointers on the resident path. C++
        // checks the generation before skipping the absent trace pointers.
        columns.resize(width - b.columns.len(), ptr::null());
        columns.extend(b.columns.iter().map(|c| c.as_ptr().cast::<u32>()));
        Some(Deep {
            n,
            width,
            common: b.common,
            aux_id: resident.map_or(0, |r| r.id),
            quotient_id: quotient.map_or(0, |q| q.id),
            trace_id: resident.map_or_else(
                || b.lease.map_or(0, |lease| lease.key(&b.columns[..b.common])),
                |r| r.id,
            ),
            columns: columns.as_ptr(),
            points: b.points.as_ptr().cast(),
            weights: b.weights.as_ptr().cast(),
            additive: match b.additive {
                None => ptr::null(),
                Some(values) if values.len() == n => values.as_ptr().cast(),
                Some(_) => return None,
            },
            out: ptr::null_mut(),
            params: [b.z, b.gz, b.z_sum, b.gz_sum],
        })
    }

    fn deep(
        &self,
        resident: Option<&ResidentAux>,
        quotient: Option<&ResidentQuotient>,
        b: &DeepBatch<'_>,
    ) -> Option<Vec<Ext4>> {
        let mut columns = Vec::new();
        let mut batch = self.prepare_deep(resident, quotient, b, &mut columns)?;
        let n = batch.n;
        let mut out = vec![Ext4::ZERO; n];
        batch.out = out.as_mut_ptr().cast();
        // SAFETY: There is one weight per column and n input and output rows.
        self.submit(n, Job::Deep, |ctx| unsafe { zkhol_cuda_deep(ctx, &batch) })
            .then_some(out)
    }
}

impl ComputeBackend for CudaBackend {
    fn tier(&self) -> ComputeTier {
        if self.gpu_stats().failures == 0 {
            ComputeTier::Tier0GpuCuda
        } else {
            ComputeTier::Tier1CpuSimd
        }
    }
    fn name(&self) -> &'static str {
        "CUDA+CPU"
    }
    fn gpu_available(&self, rows: usize) -> bool {
        rows >= MIN_ROWS / 4 && self.fits(rows, 1)
    }
    fn gpu_stats(&self) -> GpuStats {
        self.device.lock().unwrap().stats
    }

    fn vec_add(&self, dst: &mut [F], a: &[F], b: &[F]) {
        if !self.vector(dst, a, b, 0) {
            CpuSimdBackend.vec_add(dst, a, b);
        }
    }
    fn vec_sub(&self, dst: &mut [F], a: &[F], b: &[F]) {
        if !self.vector(dst, a, b, 1) {
            CpuSimdBackend.vec_sub(dst, a, b);
        }
    }
    fn vec_mul(&self, dst: &mut [F], a: &[F], b: &[F]) {
        if !self.vector(dst, a, b, 2) {
            CpuSimdBackend.vec_mul(dst, a, b);
        }
    }

    fn try_encode(
        &self,
        cols: &mut [Vec<F>],
        inverse: Option<&NttPlan>,
        forward: &NttPlan,
        powers: &[F],
    ) -> Option<EncodedMatrix> {
        self.encode(cols, inverse, forward, powers, Output::Tree)
    }

    fn try_root(
        &self,
        cols: &[&[F]],
        inverse: &NttPlan,
        forward: &NttPlan,
        powers: &[F],
    ) -> Option<Digest> {
        self.extend(cols, Some(inverse), forward, powers, None, Output::Root)
            .map(|v| v.nodes[0])
    }

    fn try_extend(
        &self,
        cols: &mut [Vec<F>],
        inverse: Option<&NttPlan>,
        forward: &NttPlan,
        powers: &[F],
    ) -> Option<Vec<Vec<F>>> {
        self.encode(cols, inverse, forward, powers, Output::Columns)
            .map(|v| v.columns)
    }

    fn try_logup(
        &self,
        chip: ChipKind,
        main: &[&[F]],
        aux: &mut [Vec<F>],
        alpha: Ext4,
        beta: Ext4,
    ) -> Option<Ext4> {
        let n = main.first()?.len();
        if n < MIN_ROWS / 4 || !self.fits(n, main.len() + aux.len() + 8) {
            return None;
        }
        assert_eq!(main.len(), chip.num_cols());
        assert_eq!(aux.len(), chip.num_aux_cols());
        assert!(main.iter().all(|c| c.len() == n) && aux.iter().all(|c| c.len() == n));
        let digests = chip.num_aux_digests() * 4;
        let (input, output) = aux.split_at_mut(digests);
        let columns: Vec<_> = main
            .iter()
            .copied()
            .chain(input.iter().map(Vec::as_slice))
            .map(|c| c.as_ptr().cast())
            .collect();
        let trace = output_pointers(output);
        let mut total = Ext4::ZERO;
        let batch = Rows {
            chip: chip as usize,
            main: main.len(),
            aux: chip.num_aux_cols(),
            digests,
            n,
            stride: n,
            columns: columns.as_ptr(),
            trace: trace.as_ptr(),
            out: total.0.as_mut_ptr().cast(),
            params: [alpha, beta, Ext4::ZERO, Ext4::ZERO, Ext4::ZERO],
            ..Default::default()
        };
        // SAFETY: The immutable inputs and mutable slots/phi are disjoint.
        // All pointer arrays and the total remain live until stream sync.
        self.submit(n, Job::Logup, |ctx| unsafe { zkhol_cuda_rows(ctx, &batch) })
            .then_some(total)
    }

    fn plan_main(&self, tables: &[(ChipKind, usize)], masked: bool) -> Vec<Option<MainSlot>> {
        let mut slots: Vec<_> = tables.iter().map(|_| None).collect();
        let limit = (self.budget.max_vram_bytes() / 4) as usize;
        // Leave the bottom of the pool free for phase-one transforms.
        // The scheduler completes large chips in order. A later chip can
        // reuse every earlier main slot as scratch after query extraction.
        let mut cursor = tables
            .iter()
            .map(|&(chip, n)| n.saturating_mul(4 * (chip.num_cols() + 16)))
            .max()
            .unwrap_or(0);
        let mut selected = 0;
        let mut pool_words = 0;
        for (i, &(chip, n)) in tables.iter().enumerate() {
            if selected == 64 || !(RESIDENT_ROWS / 4..=1 << 25).contains(&n) || !n.is_power_of_two()
            {
                continue;
            }
            let rows = 4 * n;
            let coeffs = n + if masked { n / 4 } else { 0 };
            let Some(offset) = self.aux_offset(chip, coeffs, rows, true) else {
                continue;
            };
            let scratch = offset + (chip.num_aux_cols() + 16) * rows + chip.num_aux_cols() * coeffs;
            let words = (chip.num_cols() + 16) * rows + chip.num_cols() * (n + coeffs);
            let start = cursor.max(scratch);
            if start.saturating_add(words) <= limit {
                slots[i] = Some(MainSlot {
                    chip,
                    rows,
                    offset: start,
                    pool_words: 0,
                });
                cursor = start + words;
                pool_words = cursor;
                selected += 1;
            } else {
                // A host-backed trace may need another main LDE below aux.
                cursor = cursor.max(scratch + chip.num_cols() * rows);
            }
        }
        for slot in slots.iter_mut().flatten() {
            slot.pool_words = pool_words;
        }
        slots
    }

    fn try_commit_main(
        &self,
        slot: MainSlot,
        cols: &[&[F]],
        inverse: &NttPlan,
        forward: &NttPlan,
        powers: &[F],
        mask: Option<&[F]>,
    ) -> Option<ResidentMain> {
        let MainSlot {
            chip,
            rows,
            offset,
            pool_words,
        } = slot;
        if inverse.n != rows / 4
            || powers.len() != inverse.n + if mask.is_some() { inverse.n / 4 } else { 0 }
            || mask.is_some_and(|values| values.len() != chip.num_cols() * (inverse.n / 4))
            || forward.n != rows
            || cols.len() != chip.num_cols()
            || cols.iter().any(|c| c.len() != inverse.n)
            || pool_words > (self.budget.max_vram_bytes() / 4) as usize
        {
            return None;
        }
        let id = generation();
        let encoded = self.extend(
            cols,
            Some(inverse),
            forward,
            powers,
            None,
            Output::Main {
                id,
                offset,
                pool_words,
                mask,
            },
        )?;
        Some(ResidentMain {
            root: encoded.nodes[0],
            id,
            chip,
            rows,
        })
    }

    fn try_logup_commit(
        &self,
        main: Option<&ResidentMain>,
        b: &LogupBatch<'_>,
        inverse: &NttPlan,
        forward: &NttPlan,
        powers: &[F],
        mask: Option<&[F]>,
    ) -> Option<(ResidentAux, Ext4)> {
        let n = inverse.n;
        let rows = forward.n;
        let chip = b.chip;
        let width = chip.num_aux_cols();
        if rows < RESIDENT_ROWS
            || n.checked_mul(4)? != rows
            || !n.is_power_of_two()
            || b.main.len() != chip.num_cols()
            || b.digests.len() != chip.num_aux_digests() * 4
            || powers.len() != n + if mask.is_some() { n / 4 } else { 0 }
            || mask.is_some_and(|values| values.len() != width * (n / 4))
            || b.main.iter().any(|c| c.len() != n)
            || b.digests.iter().any(|c| c.len() != n)
        {
            return None;
        }
        if main.is_some_and(|m| m.rows != rows || m.chip != chip) {
            return None;
        }
        let main_id = main.map_or(0, |m| m.id);
        let offset = self.aux_offset(chip, powers.len(), rows, main.is_some())?;
        if offset < n * width {
            return None;
        }
        let id = generation();
        let columns: Vec<_> = b
            .main
            .iter()
            .copied()
            .chain(b.digests.iter().map(Vec::as_slice))
            .map(|c| c.as_ptr().cast())
            .collect();
        let mut total = Ext4::ZERO;
        let logup = Rows {
            main_id,
            chip: chip as usize,
            main: b.main.len(),
            aux: width,
            digests: b.digests.len(),
            n,
            stride: n,
            columns: columns.as_ptr(),
            out: total.0.as_mut_ptr().cast(),
            params: [b.alpha, b.beta, Ext4::ZERO, Ext4::ZERO, Ext4::ZERO],
            ..Default::default()
        };
        let inv = twiddles(n, &inverse.inv_twiddles);
        let fwd = twiddles(rows, &forward.fwd_twiddles);
        let mut root = ZERO_DIGEST;
        let batch = Batch {
            width,
            n,
            rows,
            offset,
            aux_id: id,
            mask: mask.map_or(ptr::null(), |v| v.as_ptr().cast()),
            tree: 2,
            digests: root.as_mut_ptr().cast(),
            inverse: inv.as_ptr(),
            forward: fwd.as_ptr(),
            inv_n: inverse.inv_n.0,
            powers: powers.as_ptr().cast(),
            ..Default::default()
        };
        // SAFETY: Input column and plan sizes are checked above. The stream
        // drains before releasing any borrow. The two outputs are disjoint.
        self.submit(rows, Job::LogupCommit, |ctx| unsafe {
            zkhol_cuda_logup_commit(ctx, &logup, &batch)
        })
        .then_some((
            ResidentAux {
                main_id,
                root,
                id,
                chip,
                rows,
            },
            total,
        ))
    }

    fn try_commit_aux(
        &self,
        chip: ChipKind,
        cols: &[Vec<F>],
        inverse: &NttPlan,
        forward: &NttPlan,
        powers: &[F],
    ) -> Option<ResidentAux> {
        let rows = forward.n;
        if rows < RESIDENT_ROWS
            || inverse.n.checked_mul(4)? != rows
            || powers.len() != inverse.n
            || cols.len() != chip.num_aux_cols()
        {
            return None;
        }
        let offset = self.aux_offset(chip, inverse.n, rows, false)?;
        let id = generation();
        let input: Vec<_> = cols.iter().map(Vec::as_slice).collect();
        let encoded = self.extend(
            &input,
            Some(inverse),
            forward,
            powers,
            None,
            Output::Resident { id, offset },
        )?;
        Some(ResidentAux {
            main_id: 0,
            root: encoded.nodes[0],
            id,
            chip,
            rows,
        })
    }

    fn try_evaluate_aux(
        &self,
        aux: &ResidentAux,
        points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        self.evaluate_resident(aux.id, aux.rows, aux.chip.num_aux_cols(), points)
    }

    fn try_evaluate_main(
        &self,
        main: &ResidentMain,
        points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        self.evaluate_resident(main.id, main.rows, main.chip.num_cols(), points)
    }

    fn try_open_main(&self, main: &ResidentMain, indices: &[usize]) -> Option<Vec<AuxOpening>> {
        self.open_matrix(main.id, main.rows, main.chip.num_cols(), indices)
    }

    fn try_resident_air(&self, aux: &ResidentAux, b: &AirBatch<'_>) -> Option<Vec<Ext4>> {
        self.air(Some(aux), b, None, None)
    }

    fn try_air_commit(
        &self,
        aux: &ResidentAux,
        b: &AirBatch<'_>,
        plan: &NttPlan,
        inverse_powers: &[F],
        powers: &[F],
    ) -> Option<Result<ResidentQuotient, usize>> {
        let rows = aux.rows;
        let n = rows / 4;
        if plan.n != rows
            || n < 1024
            || b.domain_size != n
            || b.blowup != 4
            || inverse_powers.len() != rows
            || powers.len() != n
        {
            return None;
        }
        let inv = twiddles(rows, &plan.inv_twiddles);
        let fwd = twiddles(rows, &plan.fwd_twiddles);
        let interpolation = Batch {
            n: rows,
            inverse: inv.as_ptr(),
            inv_n: plan.inv_n.0,
            powers: inverse_powers.as_ptr().cast(),
            ..Default::default()
        };
        let id = generation();
        let mut root = ZERO_DIGEST;
        let mut bad = 0;
        let q = Batch {
            width: 12,
            n,
            rows,
            tree: 2,
            digests: root.as_mut_ptr().cast(),
            forward: fwd.as_ptr(),
            powers: powers.as_ptr().cast(),
            offset: Self::fri_words(rows),
            ..Default::default()
        };
        self.air(Some(aux), b, Some(&interpolation), Some((&q, id, &mut bad)))?;
        if bad != u32::MAX {
            return Some(Err(bad as usize % rows));
        }
        Some(Ok(ResidentQuotient {
            root,
            id,
            aux_id: aux.id,
            rows,
        }))
    }

    fn try_evaluate_quotient(&self, q: &ResidentQuotient, z: Ext4) -> Option<Vec<Ext4>> {
        let mut out = vec![Ext4::ZERO; 12];
        // SAFETY: The generation identifies 12 resident columns. The point
        // and output stay live until the device finishes the reduction.
        self.submit(q.rows, Job::Evaluate(1), |ctx| unsafe {
            zkhol_cuda_quotient_evaluate(
                ctx,
                q.id,
                q.rows / 4,
                z.0.as_ptr().cast(),
                out.as_mut_ptr().cast(),
            )
        })
        .then_some(out)
    }

    fn try_air_coefficients(
        &self,
        aux: &ResidentAux,
        b: &AirBatch<'_>,
        plan: &NttPlan,
        powers: &[F],
    ) -> Option<Vec<Vec<F>>> {
        let n = aux.rows;
        if plan.n != n || powers.len() != n {
            return None;
        }
        let stages = twiddles(n, &plan.inv_twiddles);
        let mut out = vec![vec![F::ZERO; n]; 4];
        let dest = output_pointers(&mut out);
        let interpolation = Batch {
            n,
            inverse: stages.as_ptr(),
            inv_n: plan.inv_n.0,
            powers: powers.as_ptr().cast(),
            coefficients: dest.as_ptr(),
            ..Default::default()
        };
        self.air(Some(aux), b, Some(&interpolation), None)?;
        Some(out)
    }
    fn try_resident_deep(&self, aux: &ResidentAux, b: &DeepBatch<'_>) -> Option<Vec<Ext4>> {
        self.deep(Some(aux), None, b)
    }

    fn try_open_aux(&self, aux: &ResidentAux, indices: &[usize]) -> Option<Vec<AuxOpening>> {
        self.open_matrix(aux.id, aux.rows, aux.chip.num_aux_cols(), indices)
    }

    fn try_open_quotient(
        &self,
        q: &ResidentQuotient,
        indices: &[usize],
    ) -> Option<Vec<AuxOpening>> {
        self.open_matrix(q.id, q.rows, 12, indices)
    }

    fn try_device_deep(
        &self,
        aux: &ResidentAux,
        q: &ResidentQuotient,
        b: &DeepBatch<'_>,
    ) -> Option<Vec<Ext4>> {
        self.deep(Some(aux), Some(q), b)
    }

    fn try_commit_quotient(
        &self,
        aux: &ResidentAux,
        cols: &[Vec<F>],
        forward: &NttPlan,
        powers: &[F],
    ) -> Option<ResidentQuotient> {
        let rows = aux.rows;
        let n = powers.len();
        if cols.len() != 12
            || rows != forward.n
            || (n != rows / 4 && n != rows / 4 + rows / 16)
            || cols.iter().any(|c| c.len() != n)
        {
            return None;
        }
        let id = generation();
        let mut root = ZERO_DIGEST;
        let columns: Vec<_> = cols.iter().map(|c| c.as_ptr().cast()).collect();
        let fwd = twiddles(rows, &forward.fwd_twiddles);
        let batch = Batch {
            width: cols.len(),
            n,
            rows,
            tree: 2,
            columns: columns.as_ptr(),
            digests: root.as_mut_ptr().cast(),
            forward: fwd.as_ptr(),
            powers: powers.as_ptr().cast(),
            offset: Self::fri_words(rows),
            ..Default::default()
        };
        // SAFETY: The device checks the trace generation and reserved gap.
        // All input columns and the one output digest outlive stream sync.
        self.submit(rows, Job::Encode, |ctx| unsafe {
            zkhol_cuda_quotient_commit(ctx, aux.id, id, &batch)
        })
        .then_some(ResidentQuotient {
            root,
            id,
            aux_id: aux.id,
            rows,
        })
    }

    fn try_quotient(&self, b: &AirBatch<'_>) -> Option<Vec<Ext4>> {
        self.air(None, b, None, None)
    }
    fn try_deep(&self, b: &DeepBatch<'_>) -> Option<Vec<Ext4>> {
        self.deep(None, None, b)
    }

    fn try_interpolate(
        &self,
        values: &[Ext4],
        plan: &NttPlan,
        powers: &[F],
    ) -> Option<Vec<Vec<F>>> {
        let n = values.len();
        if n < MIN_ROWS || !self.fits(n, 8) {
            return None;
        }
        assert!(n.is_power_of_two() && plan.n == n && powers.len() == n);
        let stages = twiddles(n, &plan.inv_twiddles);
        let mut out = vec![vec![F::ZERO; n]; 4];
        let dest = output_pointers(&mut out);
        // SAFETY: The stage sizes are checked and all four output columns have n words.
        self.submit(n, Job::Interpolate, |ctx| unsafe {
            zkhol_cuda_interpolate(
                ctx,
                values.as_ptr().cast(),
                n,
                stages.as_ptr(),
                plan.inv_n.0,
                powers.as_ptr().cast(),
                dest.as_ptr(),
            )
        })
        .then_some(out)
    }

    fn try_evaluate(&self, cols: &[Vec<F>], point: Ext4) -> Option<Vec<Ext4>> {
        self.evaluate(cols, &[point])
    }

    fn try_evaluate_pair(
        &self,
        cols: &[Vec<F>],
        points: [Ext4; 2],
    ) -> Option<(Vec<Ext4>, Vec<Ext4>)> {
        let mut first = self.evaluate(cols, &points)?;
        let second = first.split_off(cols.len());
        Some((first, second))
    }

    fn try_fri_from(
        &self,
        input: FriInput<'_>,
        mut shift: F,
        transcript: &mut Transcript,
        queries: usize,
        finish: &mut FriTail<'_>,
    ) -> Option<FriPrefix> {
        let mut columns = Vec::new();
        let (n, host, deep) = match input {
            FriInput::Host(evals) => (evals.len(), evals.as_ptr().cast(), None),
            FriInput::Resident(aux, q, b) => {
                let batch = self.prepare_deep(Some(aux), Some(q), b, &mut columns)?;
                (batch.n, ptr::null(), Some(batch))
            }
        };
        if !(RESIDENT_ROWS..=1 << 27).contains(&n)
            || !n.is_power_of_two()
            || !(1..=256).contains(&queries)
        {
            return None;
        }
        let tail_len = self.fri_tail;
        let depth = n.ilog2() as usize;
        let rounds = depth - tail_len.ilog2() as usize;
        let pitch = rounds * (2 * depth + 2 - rounds);
        let extra = queries * (1 + 8 * pitch);
        let words = n.checked_mul(40)?.checked_add(extra)?;
        if words > self.budget.max_vram_bytes() as usize / 4 {
            return None;
        }

        let mut roots = vec![ZERO_DIGEST; rounds];
        let mut tail = vec![Ext4::ZERO; tail_len];
        let mut openings = vec![ZERO_DIGEST; queries * pitch];
        let mut trial = transcript.clone();
        let job = if deep.is_some() {
            Job::DeepFri
        } else {
            Job::Fri
        };
        let ok = self.submit(n, job(rounds as u64), |ctx| {
            // SAFETY: The device lock keeps the pool exclusively reserved
            // until gather finishes. Each call drains its host transfers.
            let mut status = unsafe {
                zkhol_cuda_fri_begin(
                    ctx,
                    n,
                    extra,
                    host,
                    deep.as_ref().map_or(ptr::null(), ptr::from_ref),
                    roots[0].as_mut_ptr().cast(),
                )
            };
            let mut m = n;
            for r in 0..rounds {
                if status != 0 {
                    return status;
                }
                trial.absorb_digest(&roots[r]);
                let gamma = trial.challenge_ext4();
                let first = (F::TWO * shift).inv();
                let step = F::two_adic_generator(m.ilog2() as usize).inv();
                let (root, dst) = if r + 1 < rounds {
                    (roots[r + 1].as_mut_ptr().cast(), ptr::null_mut())
                } else {
                    (ptr::null_mut(), tail.as_mut_ptr().cast())
                };
                // SAFETY: One digest or exactly m/2 Ext4 values on the final step.
                status = unsafe {
                    zkhol_cuda_fri_step(
                        ctx,
                        n,
                        m,
                        gamma.0.as_ptr().cast(),
                        first.0,
                        step.0,
                        root,
                        dst,
                    )
                };
                m /= 2;
                shift = shift.square();
            }
            if status != 0 {
                return status;
            }
            let indices = finish(tail, shift, &mut trial);
            assert_eq!(indices.len(), queries);
            let indices: Vec<u32> = indices.into_iter().map(|i| i as u32).collect();
            // SAFETY: The output holds pitch digests per query. Each round
            // uses one digest for both values and two full sibling paths.
            unsafe {
                zkhol_cuda_fri_open(
                    ctx,
                    n,
                    rounds as u32,
                    queries as u32,
                    indices.as_ptr(),
                    openings.as_mut_ptr().cast(),
                )
            }
        });
        if !ok {
            return None;
        }
        *transcript = trial;
        Some(FriPrefix { roots, openings })
    }

    fn try_fold(&self, values: &[Ext4], gamma: Ext4, first: F, step: F) -> Option<Vec<Ext4>> {
        let n = values.len();
        if n < MIN_ROWS || !self.fits(n, 4) {
            return None;
        }
        assert!(n.is_power_of_two());
        let mut out = vec![Ext4::ZERO; n / 2];
        // SAFETY: The two halves each contain exactly out.len() Ext4 values.
        self.submit(n, Job::Fold, |ctx| unsafe {
            zkhol_cuda_fold(
                ctx,
                values.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                n,
                gamma.0.as_ptr().cast(),
                first.0,
                step.0,
            )
        })
        .then_some(out)
    }

    fn coset_lde_columns(&self, cols: &[&[F]], blowup: usize, shift: F) -> Vec<Vec<F>> {
        if let Some(first) = cols.first() {
            let n = first.len();
            assert!(n.is_power_of_two() && blowup.is_power_of_two());
            let rows = n.checked_mul(blowup).expect("LDE size overflow");
            if rows >= MIN_ROWS && self.fits(rows, cols.len() + 1) {
                let powers: Vec<_> = std::iter::successors(Some(F::ONE), |&x| Some(x * shift))
                    .take(n)
                    .collect();
                let inverse = NttPlan::new(n.ilog2() as usize);
                let forward = NttPlan::new(rows.ilog2() as usize);
                if let Some(result) = self.extend(
                    cols,
                    Some(&inverse),
                    &forward,
                    &powers,
                    None,
                    Output::Columns,
                ) {
                    return result.columns;
                }
            }
        }
        CpuSimdBackend.coset_lde_columns(cols, blowup, shift)
    }

    fn hash_matrix_rows(&self, cols: &[Vec<F>]) -> Vec<Digest> {
        self.hash(Input::Matrix(cols), false)
            .unwrap_or_else(|| CpuSimdBackend.hash_matrix_rows(cols))
    }
    fn build_merkle_tree(&self, leaves: &[Digest]) -> Vec<Digest> {
        self.hash(Input::Leaves(leaves), true)
            .unwrap_or_else(|| CpuSimdBackend.build_merkle_tree(leaves))
    }
    fn commit_matrix(&self, cols: &[Vec<F>]) -> Vec<Digest> {
        self.hash(Input::Matrix(cols), true)
            .unwrap_or_else(|| CpuSimdBackend.commit_matrix(cols))
    }
    fn commit_ext4(&self, rows: &[Ext4]) -> Vec<Digest> {
        self.hash(Input::Extension(rows), true)
            .unwrap_or_else(|| CpuSimdBackend.commit_ext4(rows))
    }
    fn batch_inverse_ext4(&self, vals: &[Ext4]) -> Vec<Ext4> {
        let n = vals.len();
        if n >= MIN_ROWS && self.fits(n, 4) {
            let mut out = vec![Ext4::ZERO; n];
            // SAFETY: Both buffers hold n canonical Ext4 values and out is disjoint.
            if self.submit(n, Job::Other, |ctx| unsafe {
                zkhol_cuda_inverse(ctx, vals.as_ptr().cast(), out.as_mut_ptr().cast(), n)
            }) {
                return out;
            }
        }
        CpuSimdBackend.batch_inverse_ext4(vals)
    }
}

#[cfg(test)]
mod tests;
