#include "zkhol_cuda.h"
#include "babybear.cuh"
#include <cuda_runtime.h>
#include <string.h>

using namespace zkhol;

// Minimum GPU thresholds: Turing (cc 7.5+) and >= 6 GiB VRAM.
// Explicitly excludes low-end/legacy cards such as GT 1030 (Pascal sm_61, 2 GiB).
static constexpr int MIN_CC_MAJOR = 7;
static constexpr int MIN_CC_MINOR = 5;
static constexpr uint64_t MIN_VRAM_BYTES = 6ull * 1024ull * 1024ull * 1024ull;

__global__ void kernel_vec_add(uint32_t* dst, const uint32_t* a, const uint32_t* b, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = bb_add(a[idx], b[idx]);
    }
}

__global__ void kernel_vec_mul(uint32_t* dst, const uint32_t* a, const uint32_t* b, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = bb_mul(a[idx], b[idx]);
    }
}

__global__ void kernel_ntt_stage(
    uint32_t* buf,
    const uint32_t* twiddles_monty,
    size_t n,
    size_t half
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t pairs = n >> 1;
    if (tid >= pairs) return;

    size_t block_id = tid / half;
    size_t j = tid % half;
    size_t idx_u = block_id * (half << 1) + j;
    size_t idx_v = idx_u + half;

    uint32_t u = buf[idx_u];
    uint32_t v = buf[idx_v];
    uint32_t t = bb_monty_mul(v, twiddles_monty[j]);
    buf[idx_u] = bb_add(u, t);
    buf[idx_v] = bb_sub(u, t);
}

__device__ __forceinline__ void apply_m4_dev(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
    uint32_t t0 = bb_add(x0, x1);
    uint32_t t1 = bb_add(x2, x3);
    uint32_t t2 = bb_add(bb_add(x1, x1), t1);
    uint32_t t3 = bb_add(bb_add(x3, x3), t0);
    uint32_t t1_4 = bb_add(bb_add(t1, t1), bb_add(t1, t1));
    uint32_t t0_4 = bb_add(bb_add(t0, t0), bb_add(t0, t0));
    uint32_t t4 = bb_add(t1_4, t3);
    uint32_t t5 = bb_add(t0_4, t2);
    x0 = bb_add(t3, t5);
    x1 = t5;
    x2 = bb_add(t2, t4);
    x3 = t4;
}

__global__ void kernel_merkle_layer(
    uint32_t* parents,
    const uint32_t* children,
    size_t num_parents
) {
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_parents) return;

    const uint32_t* left = children + (p * 16);
    const uint32_t* right = left + 8;

    uint32_t st[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        st[i] = left[i];
        st[i + 8] = right[i];
    }

    // External linear layer + S-box diffusion (GPU mirror of Poseidon2 width-16 structure)
    for (int r = 0; r < 8; ++r) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            st[i] = bb_sbox7(bb_add(st[i], static_cast<uint32_t>(r * 17 + i + 1)));
        }
        for (int b = 0; b < 4; ++b) {
            apply_m4_dev(st[b * 4], st[b * 4 + 1], st[b * 4 + 2], st[b * 4 + 3]);
        }
        uint32_t sums[4];
        for (int j = 0; j < 4; ++j) {
            sums[j] = bb_add(bb_add(st[j], st[4 + j]), bb_add(st[8 + j], st[12 + j]));
        }
        for (int i = 0; i < 16; ++i) {
            st[i] = bb_add(st[i], sums[i & 3]);
        }
    }

    uint32_t* out = parents + (p * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = bb_add(st[i], left[i]);
    }
}

extern "C" {

int zkhol_cuda_query_device(int device_id, ZkholCudaDeviceInfo* out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return static_cast<int>(err);

    out_info->device_id = device_id;
    strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    bool cc_ok = (prop.major > MIN_CC_MAJOR) ||
                 (prop.major == MIN_CC_MAJOR && prop.minor >= MIN_CC_MINOR);
    bool vram_ok = out_info->total_vram_bytes >= MIN_VRAM_BYTES;
    out_info->eligible_for_zkhol = (cc_ok && vram_ok) ? 1 : 0;
    return 0;
}

int zkhol_cuda_vec_add(uint32_t* d_dst, const uint32_t* d_a, const uint32_t* d_b, size_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    kernel_vec_add<<<blocks, threads>>>(d_dst, d_a, d_b, n);
    return static_cast<int>(cudaGetLastError());
}

int zkhol_cuda_vec_mul(uint32_t* d_dst, const uint32_t* d_a, const uint32_t* d_b, size_t n) {
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    kernel_vec_mul<<<blocks, threads>>>(d_dst, d_a, d_b, n);
    return static_cast<int>(cudaGetLastError());
}

int zkhol_cuda_ntt_stage(
    uint32_t* d_buf,
    const uint32_t* d_twiddles_monty,
    size_t n,
    size_t half
) {
    size_t pairs = n >> 1;
    const int threads = 256;
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    kernel_ntt_stage<<<blocks, threads>>>(d_buf, d_twiddles_monty, n, half);
    return static_cast<int>(cudaGetLastError());
}

int zkhol_cuda_merkle_layer(
    uint32_t* d_parents,
    const uint32_t* d_children,
    size_t num_parents
) {
    const int threads = 256;
    const int blocks = static_cast<int>((num_parents + threads - 1) / threads);
    kernel_merkle_layer<<<blocks, threads>>>(d_parents, d_children, num_parents);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
