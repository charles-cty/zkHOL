//! The host keeps the proof state. A device job can fail without changing
//! the input used by the CPU retry.
mod ffi;
use crate::{
    ComputeBackend, ComputeTier, CpuSimdBackend, EncodedMatrix, GpuEligibilityPolicy, GpuStats,
    HardwarePlan, evaluate_gpu_eligibility,
};
use ffi::*;
use std::{
    ffi::CStr,
    mem::MaybeUninit,
    ptr,
    sync::{Arc, Mutex},
};
use zkhol_field::{BabyBear as F, Digest, Ext4, NttPlan, ZERO_DIGEST};
use zkhol_store::MemoryBudget;

const MIN_ROWS: usize = 1024;
const MIN_VECTOR: usize = 1 << 18;

fn error(code: i32) -> String {
    // SAFETY: CUDA returns a static, terminated error string.
    unsafe {
        CStr::from_ptr(zkhol_cuda_error(code))
            .to_string_lossy()
            .into_owned()
    }
}

struct Device {
    handle: Handle,
    stats: GpuStats,
}

// SAFETY: The owning mutex serializes submissions. Each call sets the
// calling thread's current device and drains the stream before it returns.
unsafe impl Send for Device {}

struct CudaBackend {
    device: Mutex<Device>,
    budget: Arc<MemoryBudget>,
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
    plan: &HardwarePlan,
    policy: &GpuEligibilityPolicy,
    ram: u64,
) -> Option<(Arc<dyn ComputeBackend>, Arc<MemoryBudget>)> {
    // Leave room for the CUDA driver and its host allocations. A context
    // alone can consume more than a small CLI process target.
    if ram < 128 << 20 || !policy.allow_gpu || !plan.detected_gpus.iter().any(|g| g.eligible) {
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
    for id in 0..count {
        let mut info = MaybeUninit::<DeviceInfo>::uninit();
        // SAFETY: The query initializes the entire struct on success and
        // always terminates the device name.
        let info = unsafe {
            if zkhol_cuda_query_device(id, info.as_mut_ptr()) != 0 {
                continue;
            }
            info.assume_init()
        };
        let name = unsafe { CStr::from_ptr(info.name.as_ptr()) }.to_string_lossy();
        if info.eligible == 0
            || !evaluate_gpu_eligibility(
                &name,
                info.major as u32,
                info.minor as u32,
                info.bytes >> 20,
                policy,
            )
            .eligible
        {
            continue;
        }
        match CudaBackend::open(id, ram) {
            Ok(gpu) => {
                let budget = gpu.budget.clone();
                return Some((Arc::new(gpu), budget));
            }
            Err(reason) => eprintln!("Cannot initialize CUDA device {id}: {reason}"),
        }
    }
    None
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
    fn open(id: i32, ram: u64) -> Result<Self, String> {
        let mut handle = ptr::null_mut();
        let mut limit = 0;
        // SAFETY: Both output pointers are valid. Drop releases the context.
        let code = unsafe { zkhol_cuda_open(id, &mut handle, &mut limit) };
        if code != 0 {
            return Err(error(code));
        }
        Ok(Self {
            device: Mutex::new(Device {
                handle,
                stats: GpuStats::default(),
            }),
            budget: MemoryBudget::process_target_with_vram(ram, limit as u64),
        })
    }

    fn submit(&self, encoding: bool, job: impl FnOnce(Handle) -> i32) -> bool {
        // Another chip can run on the CPU while this stream is busy.
        let Ok(mut dev) = self.device.try_lock() else {
            return false;
        };
        if dev.stats.failures != 0 {
            return false;
        }
        let code = job(dev.handle);
        // SAFETY: The device remains locked throughout this query.
        self.budget
            .set_live_vram(unsafe { zkhol_cuda_allocated(dev.handle) } as u64);
        if code != 0 {
            dev.stats.failures += 1;
            eprintln!("CUDA job failed, continuing on CPU: {}", error(code));
            return false;
        }
        dev.stats.batches += 1;
        dev.stats.encodings += u64::from(encoding);
        true
    }

    fn fits(&self, rows: usize, width: usize) -> bool {
        rows <= (1 << 27)
            && rows.saturating_mul(width) <= u32::MAX as usize
            && rows.saturating_mul(width).saturating_mul(4) <= self.budget.max_vram_bytes() as usize
            && self
                .device
                .try_lock()
                .is_ok_and(|dev| dev.stats.failures == 0)
    }

    fn vector(&self, dst: &mut [F], a: &[F], b: &[F], op: i32) -> bool {
        assert_eq!(a.len(), dst.len());
        assert_eq!(b.len(), dst.len());
        let n = dst.len();
        n >= MIN_VECTOR
            && self.fits(n, 2)
            && self.submit(false, |ctx| {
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
        self.submit(false, |ctx| unsafe { zkhol_cuda_batch(ctx, &batch) })
            .then_some(out)
    }

    fn extend(
        &self,
        input: &[&[F]],
        inverse: Option<&NttPlan>,
        forward: &NttPlan,
        powers: &[F],
        coefficients: Option<&mut [Vec<F>]>,
        tree: bool,
    ) -> Option<EncodedMatrix> {
        let n = powers.len();
        let rows = forward.n;
        let width = input.len();
        assert!(n.is_power_of_two() && rows.is_power_of_two() && n <= rows);
        assert!(input.iter().all(|c| c.len() == n));
        if width == 0 || rows < MIN_ROWS || !self.fits(rows, width + if tree { 16 } else { 1 }) {
            return None;
        }
        let src: Vec<*const u32> = input.iter().map(|c| c.as_ptr().cast()).collect();
        let mut columns = vec![vec![F::ZERO; rows]; width];
        let dest = output_pointers(&mut columns);
        let fwd = twiddles(rows, &forward.fwd_twiddles);
        let mut nodes = if tree {
            vec![ZERO_DIGEST; 2 * rows]
        } else {
            Vec::new()
        };
        let mut batch = Batch {
            width,
            n,
            rows,
            columns: src.as_ptr(),
            forward: fwd.as_ptr(),
            powers: powers.as_ptr().cast(),
            extended: dest.as_ptr(),
            tree: tree.into(),
            ..Default::default()
        };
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
        self.submit(tree, |ctx| unsafe { zkhol_cuda_batch(ctx, &batch) })
            .then_some(EncodedMatrix { columns, nodes })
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
        if forward.n < MIN_ROWS || !self.fits(forward.n, cols.len() + 16) {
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
            true,
        )?;
        if let Some(mut coefficients) = scratch {
            cols.swap_with_slice(&mut coefficients);
        }
        Some(result)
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
                if let Some(result) =
                    self.extend(cols, Some(&inverse), &forward, &powers, None, false)
                {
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
        CpuSimdBackend.batch_inverse_ext4(vals)
    }
}

#[cfg(test)]
mod tests;
