//! Host ABI in zkhol-cuda/include/zkhol_cuda.h. All sizes count elements
//! except the pool capacity and allocation, which count bytes.
use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
pub(super) struct DeviceInfo {
    pub id: c_int,
    pub name: [c_char; 128],
    pub major: c_int,
    pub minor: c_int,
    pub bytes: u64,
    pub eligible: c_int,
}

#[repr(C)]
#[derive(Default)]
pub(super) struct Batch {
    pub width: usize,
    pub n: usize,
    pub rows: usize,
    pub columns: *const *const u32,
    pub packed: *const u32,
    pub inverse: *const *const u32,
    pub forward: *const *const u32,
    pub powers: *const u32,
    pub inv_n: u32,
    pub coefficients: *const *mut u32,
    pub extended: *const *mut u32,
    pub digests: *mut u32,
    pub tree: c_int,
    pub aux_id: u64,
    pub offset: usize,
    pub main_id: u64,
    pub pool_words: usize,
    pub mask: *const u32,
}

pub(super) type Handle = *mut c_void;

unsafe extern "C" {
    pub fn zkhol_cuda_count(count: *mut c_int) -> c_int;
    pub fn zkhol_cuda_query_device(id: c_int, info: *mut DeviceInfo) -> c_int;
    pub fn zkhol_cuda_open(id: c_int, ctx: *mut Handle, limit: *mut usize) -> c_int;
    pub fn zkhol_cuda_stage(ctx: Handle, bytes: usize) -> c_int;
    pub fn zkhol_cuda_close(ctx: Handle);
    pub fn zkhol_cuda_sm_count(ctx: Handle) -> c_int;
    pub fn zkhol_cuda_trace_reused(ctx: Handle) -> u64;
    pub fn zkhol_cuda_allocated(ctx: Handle) -> usize;
    pub fn zkhol_cuda_error(code: c_int) -> *const c_char;
    pub fn zkhol_cuda_vector(
        ctx: Handle,
        dst: *mut u32,
        a: *const u32,
        b: *const u32,
        len: usize,
        op: c_int,
    ) -> c_int;
    pub fn zkhol_cuda_batch(ctx: Handle, batch: *const Batch) -> c_int;
    pub fn zkhol_cuda_quotient_commit(
        ctx: Handle,
        aux_id: u64,
        id: u64,
        batch: *const Batch,
    ) -> c_int;
}

use zkhol_field::Ext4;

#[repr(C)]
#[derive(Default)]
pub(super) struct Rows {
    pub chip: usize,
    pub main: usize,
    pub aux: usize,
    pub digests: usize,
    pub n: usize,
    pub stride: usize,
    pub domain: usize,
    pub blowup: usize,
    pub columns: *const *const u32,
    pub points: *const u32,
    pub trace: *const *mut u32,
    pub out: *mut u32,
    pub params: [Ext4; 5],
    pub last: u32,
    pub main_id: u64,
    pub aux_id: u64,
    pub trace_id: u64,
    pub interpolation: *const Batch,
    pub quotient: *const Batch,
    pub quotient_id: u64,
    pub bad: *mut u32,
}

#[repr(C)]
pub(super) struct Deep {
    pub n: usize,
    pub width: usize,
    pub common: usize,
    pub columns: *const *const u32,
    pub points: *const u32,
    pub weights: *const u32,
    pub additive: *const u32,
    pub out: *mut u32,
    pub params: [Ext4; 4],
    pub aux_id: u64,
    pub quotient_id: u64,
    pub trace_id: u64,
}

unsafe extern "C" {
    pub fn zkhol_cuda_aux_open(
        ctx: Handle,
        id: u64,
        rows: usize,
        width: usize,
        count: usize,
        indices: *const u32,
        out: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_rows(ctx: Handle, batch: *const Rows) -> c_int;
    pub fn zkhol_cuda_logup_commit(ctx: Handle, rows: *const Rows, batch: *const Batch) -> c_int;
    pub fn zkhol_cuda_deep(ctx: Handle, batch: *const Deep) -> c_int;
    pub fn zkhol_cuda_inverse(ctx: Handle, input: *const u32, out: *mut u32, n: usize) -> c_int;
    pub fn zkhol_cuda_fold(
        ctx: Handle,
        input: *const u32,
        out: *mut u32,
        n: usize,
        gamma: *const u32,
        first: u32,
        step: u32,
    ) -> c_int;
    pub fn zkhol_cuda_quotient_evaluate(
        ctx: Handle,
        id: u64,
        n: usize,
        point: *const u32,
        out: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_aux_evaluate(
        ctx: Handle,
        id: u64,
        width: usize,
        n: usize,
        points: *const u32,
        out: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_evaluate_many(
        ctx: Handle,
        columns: *const *const u32,
        width: usize,
        n: usize,
        points: *const u32,
        count: usize,
        out: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_interpolate(
        ctx: Handle,
        input: *const u32,
        n: usize,
        inverse: *const *const u32,
        inv_n: u32,
        powers: *const u32,
        out: *const *mut u32,
    ) -> c_int;
}

unsafe extern "C" {
    pub fn zkhol_cuda_fri_begin(
        ctx: Handle,
        n: usize,
        extra: usize,
        input: *const u32,
        deep: *const Deep,
        root: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_fri_step(
        ctx: Handle,
        n: usize,
        m: usize,
        gamma: *const u32,
        first: u32,
        step: u32,
        root: *mut u32,
        tail: *mut u32,
    ) -> c_int;
    pub fn zkhol_cuda_fri_open(
        ctx: Handle,
        n: usize,
        rounds: u32,
        count: u32,
        indices: *const u32,
        out: *mut u32,
    ) -> c_int;
}
