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
}

pub(super) type Handle = *mut c_void;

unsafe extern "C" {
    pub fn zkhol_cuda_count(count: *mut c_int) -> c_int;
    pub fn zkhol_cuda_query_device(id: c_int, info: *mut DeviceInfo) -> c_int;
    pub fn zkhol_cuda_open(id: c_int, ctx: *mut Handle, limit: *mut usize) -> c_int;
    pub fn zkhol_cuda_close(ctx: Handle);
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
}
