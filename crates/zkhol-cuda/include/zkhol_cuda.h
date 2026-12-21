#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// BabyBear prime: P = 2^31 - 2^27 + 1 = 2013265921
#define ZKHOL_BABYBEAR_P 0x78000001u

typedef struct {
    int device_id;
    char name[128];
    int cc_major;
    int cc_minor;
    uint64_t total_vram_bytes;
    int eligible_for_zkhol;
} ZkholCudaDeviceInfo;

// Query CUDA device capability without allocating prover buffers.
int zkhol_cuda_query_device(int device_id, ZkholCudaDeviceInfo* out_info);

// Vectorized BabyBear ops on GPU (caller must verify eligible_for_zkhol == 1 first).
int zkhol_cuda_vec_add(uint32_t* d_dst, const uint32_t* d_a, const uint32_t* d_b, size_t n);
int zkhol_cuda_vec_mul(uint32_t* d_dst, const uint32_t* d_a, const uint32_t* d_b, size_t n);

// In-place Radix-2 Cooley-Tukey NTT stage on GPU.
int zkhol_cuda_ntt_stage(
    uint32_t* d_buf,
    const uint32_t* d_twiddles_monty,
    size_t n,
    size_t half
);

// Batch 2-to-1 Merkle compression layer over BabyBear digests (8 u32s per node).
int zkhol_cuda_merkle_layer(
    uint32_t* d_parents,
    const uint32_t* d_children,
    size_t num_parents
);

#ifdef __cplusplus
}
#endif
