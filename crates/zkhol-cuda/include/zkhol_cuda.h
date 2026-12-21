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
int zkhol_cuda_ntt_stage(uint32_t* d_buf, const uint32_t* d_twiddles_monty, size_t n, size_t half);

// Batch 2-to-1 Merkle compression layer over BabyBear digests (8 u32s per node).
int zkhol_cuda_merkle_layer(uint32_t* d_parents, const uint32_t* d_children, size_t num_parents);

// Host API. The caller serializes access to a context. All host buffers
// must remain valid until the call returns, including on errors.
typedef struct ZkholContext ZkholContext;
int zkhol_cuda_count(int* count);
int zkhol_cuda_open(int device, ZkholContext** out, size_t* limit_bytes);
void zkhol_cuda_close(ZkholContext* ctx);
size_t zkhol_cuda_allocated(const ZkholContext* ctx);
const char* zkhol_cuda_error(int code);

// op = 0 (add), 1 (subtract), 2 (multiply).
int zkhol_cuda_vector(ZkholContext* ctx, uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n,
                      int op);

// Column-major input with optional inverse NTT and coset extension.
// The twiddle arrays contain log2(length) pointers, one per stage.
// For prehashed leaves or row-major Ext4, supply packed instead of columns.
// Output digests contain either rows leaves or a complete 2*rows tree.
typedef struct {
    size_t width, n, rows;
    const uint32_t* const* columns;
    const uint32_t* packed;
    const uint32_t* const* inverse;
    const uint32_t* const* forward;
    const uint32_t* powers;
    uint32_t inv_n;
    uint32_t* const* coefficients;
    uint32_t* const* extended;
    uint32_t* digests;
    int tree;
} ZkholBatch;
int zkhol_cuda_batch(ZkholContext* ctx, const ZkholBatch* batch);

#ifdef __cplusplus
}
#endif
