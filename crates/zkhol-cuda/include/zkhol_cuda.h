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
// Optional pinned host memory for batched column transfers.
int zkhol_cuda_stage(ZkholContext* ctx, size_t bytes);
void zkhol_cuda_close(ZkholContext* ctx);
int zkhol_cuda_sm_count(const ZkholContext* ctx);
uint64_t zkhol_cuda_trace_reused(const ZkholContext* ctx);
size_t zkhol_cuda_allocated(const ZkholContext* ctx);
const char* zkhol_cuda_error(int code);

// op = 0 (add), 1 (subtract), 2 (multiply).
int zkhol_cuda_vector(ZkholContext* ctx, uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n,
                      int op);

// Column-major input with optional inverse NTT and coset extension.
// The twiddle arrays contain log2(length) pointers, one per stage.
// For prehashed leaves or row-major Ext4, supply packed instead of columns.
// tree selects leaves (0), the complete 2*rows tree (1), or just the root (2).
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
    // A nonzero generation retains the matrix and tree above offset words.
    uint64_t aux_id;
    size_t offset;
    // Main slots share a pre-sized pool with the active chip.
    uint64_t main_id;
    size_t pool_words;
    // Optional column-major n/4 random coefficients per resident column.
    const uint32_t* mask;
} ZkholBatch;
int zkhol_cuda_batch(ZkholContext* ctx, const ZkholBatch* batch);
int zkhol_cuda_quotient_commit(ZkholContext*, uint64_t aux_id, uint64_t id, const ZkholBatch*);
// Return -1 on cache eviction. Output contains a row then a sibling path per query.
int zkhol_cuda_aux_open(ZkholContext*, uint64_t id, size_t rows, size_t width, size_t count,
                        const uint32_t* indices, uint32_t* out);

// Ext4 values use four consecutive canonical BabyBear words.
// Row batches read main followed by aux (only digest columns for LogUp).
// With trace != NULL, write slots and phi to trace, and the total to out.
// Otherwise write n quotient evaluations to out. Stride includes any halo.
typedef struct {
    size_t chip, main, aux, digests, n, stride, domain, blowup;
    const uint32_t* const* columns;
    const uint32_t* points;
    uint32_t* const* trace;
    uint32_t* out;
    uint32_t params[5][4]; // alpha, beta, claim, zeta, lambda
    uint32_t last;
    uint64_t main_id, aux_id;
    uint64_t trace_id; // Nonzero only for a complete immutable trace.
    // Optional inverse plan and four coefficient destinations for full AIR.
    const ZkholBatch* interpolation;
    // Optional device degree check and commitment. Return the first bad
    // coordinate-major coefficient index or UINT32_MAX on success.
    const ZkholBatch* quotient;
    uint64_t quotient_id;
    uint32_t* bad;
} ZkholRows;
int zkhol_cuda_rows(ZkholContext*, const ZkholRows*);
// Generate the auxiliary trace directly in the resident coefficient buffer.
// Return only the LogUp total and the commitment root.
int zkhol_cuda_logup_commit(ZkholContext*, const ZkholRows*, const ZkholBatch*);

typedef struct {
    size_t n, width, common;
    const uint32_t* const* columns;
    const uint32_t* points;
    const uint32_t* weights;
    const uint32_t* additive; // Optional n extension elements.
    uint32_t* out;
    uint32_t params[4][4]; // z, gz, weighted sum at z, weighted sum at gz
    uint64_t aux_id;
    uint64_t quotient_id; // Nonzero when all DEEP columns are resident.
    uint64_t trace_id; // Must identify the same common columns as in ZkholRows.
} ZkholDeep;
int zkhol_cuda_deep(ZkholContext*, const ZkholDeep*);
int zkhol_cuda_inverse(ZkholContext*, const uint32_t* in, uint32_t* out, size_t n);
int zkhol_cuda_fold(ZkholContext*, const uint32_t* in, uint32_t* out, size_t n,
                    const uint32_t* gamma, uint32_t first, uint32_t step);
int zkhol_cuda_quotient_evaluate(ZkholContext*, uint64_t id, size_t n,
                                 const uint32_t* point, uint32_t* out);
int zkhol_cuda_aux_evaluate(ZkholContext*, uint64_t id, size_t width, size_t n,
                            const uint32_t* points, uint32_t* out);
int zkhol_cuda_evaluate(ZkholContext*, const uint32_t* const* columns, size_t width,
                        size_t n, const uint32_t* point, uint32_t* out);
// Evaluate at one or two points in a single upload. Outputs are point-major.
int zkhol_cuda_evaluate_many(ZkholContext*, const uint32_t* const* columns, size_t width,
                             size_t n, const uint32_t* points, size_t count, uint32_t* out);
int zkhol_cuda_interpolate(ZkholContext*, const uint32_t* in, size_t n,
                           const uint32_t* const* inverse, uint32_t inv_n,
                           const uint32_t* powers, uint32_t* const* out);

// Resident FRI prefix. Serialize the entire begin/step/open sequence.
// Reserve extra words for indices and packed openings. Each step returns
// either the next root or m/2 Ext4 values for the CPU tail.
// Supply exactly one of the host layer and a resident DEEP request.
int zkhol_cuda_fri_begin(ZkholContext*, size_t n, size_t extra, const uint32_t* in,
                         const ZkholDeep* deep, uint32_t* root);
int zkhol_cuda_fri_step(ZkholContext*, size_t n, size_t m, const uint32_t* gamma,
                        uint32_t first, uint32_t step, uint32_t* root, uint32_t* tail);
int zkhol_cuda_fri_open(ZkholContext*, size_t n, unsigned rounds, unsigned count,
                        const uint32_t* indices, uint32_t* out);

#ifdef __cplusplus
}
#endif
