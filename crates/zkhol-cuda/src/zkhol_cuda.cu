#include "zkhol_cuda.h"
#include <algorithm>
#include "babybear.cuh"
#include <cuda_runtime.h>
#include <string.h>
#include <new>
#include "poseidon2_constants.cuh"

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

__global__ void kernel_ntt_stage(uint32_t* buf, const uint32_t* twiddles_monty, size_t n, size_t half,
                                 size_t stride, size_t width) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t pairs = n >> 1;
    if (tid >= pairs * width)
        return;
    // Each column contains a power of two butterflies. The final
    // inverse stage can have a larger physical stride than its length.
    buf += (tid >> (__ffs(static_cast<int>(pairs)) - 1)) * stride;
    tid &= pairs - 1;
    size_t j = tid & (half - 1);
    size_t idx_u = (tid - j) * 2 + j;
    size_t idx_v = idx_u + half;

    uint32_t u = buf[idx_u];
    uint32_t v = buf[idx_v];
    uint32_t t = bb_monty_mul(v, twiddles_monty[j]);
    buf[idx_u] = bb_add(u, t);
    buf[idx_v] = bb_sub(u, t);
}

// Fuse adjacent radix-2 stages. A lane owns all butterflies over the
// same base index. The other lanes access consecutive words in each leg.
template <unsigned Legs>
__global__ void ntt_group(uint32_t* data, const uint32_t* tw, unsigned n, unsigned half,
                          size_t stride) {
    // Grid Y partitions the twiddles into contiguous bands. Adjacent
    // blocks reuse a band across butterfly groups and across columns.
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned band_bits = __ffs(gridDim.y) - 1;
    const unsigned per_col = (n / Legs) >> band_bits;
    const unsigned band = half >> band_bits;
    const unsigned j = blockIdx.y * band + (t & (band - 1));
    const unsigned group = (t & (per_col - 1)) >> (__ffs(band) - 1);
    data += (t >> (__ffs(per_col) - 1)) * stride + group * (Legs * half) + j;
    uint32_t x[Legs];
#pragma unroll
    for (unsigned i = 0; i < Legs; ++i)
        x[i] = data[i * half];
#pragma unroll
    for (unsigned step = 1; step < Legs; step *= 2) {
#pragma unroll
        for (unsigned k = 0; k < step; ++k) {
            uint32_t w = tw[(step - 1 + k) * half + j];
#pragma unroll
            for (unsigned i = k; i < Legs; i += 2 * step) {
                uint32_t u = x[i], v = bb_monty_mul(x[i + step], w);
                x[i] = bb_add(u, v);
                x[i + step] = bb_sub(u, v);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Legs; ++i)
        data[i * half] = x[i];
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

__device__ __forceinline__ void external_layer(uint32_t* st) {
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        apply_m4_dev(st[i], st[i + 1], st[i + 2], st[i + 3]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t sum = bb_add(bb_add(st[i], st[i + 4]), bb_add(st[i + 8], st[i + 12]));
#pragma unroll
        for (int j = i; j < 16; j += 4)
            st[j] = bb_add(st[j], sum);
    }
}

__device__ __forceinline__ void permute(uint32_t* st) {
    external_layer(st);
    for (int r = 0; r < 8; ++r) {
        if (r == 4) {
            for (int k = 0; k < 13; ++k) {
                st[0] = bb_monty_sbox7(st[0], INT_RC[k]);
                // The first three diagonal entries are -2, 2 and 4.
                // Sum lanes 1..15 while lane zero completes the S-box.
                uint32_t sum = 0;
#pragma unroll
                for (int i = 1; i < 16; ++i)
                    sum = bb_add(sum, st[i]);
                uint32_t first = bb_sub(sum, st[0]);
                sum = bb_add(sum, st[0]);
                st[0] = first;
                st[1] = bb_add(sum, bb_add(st[1], st[1]));
                uint32_t twice = bb_add(st[2], st[2]);
                st[2] = bb_add(sum, bb_add(twice, twice));
#pragma unroll
                for (int i = 3; i < 16; ++i) {
                    // Shoup multiplication by 2^i. The quotient estimate
                    // rounds down by at most one for canonical inputs.
                    uint32_t reciprocal = (1ull << (32 + i)) / BB_P64;
                    uint32_t q = __umulhi(st[i], reciprocal);
                    uint32_t r = (st[i] << i) - q * BB_P;
                    st[i] = bb_add(sum, min(r, r - BB_P));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            st[i] = bb_monty_sbox7(st[i], EXT_RC[16 * r + i]);
        external_layer(st);
    }
}

__global__ void hash_rows(uint32_t* dst, const uint32_t* src, unsigned rows, unsigned width, bool packed) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    uint32_t st[16] = {};
    st[15] = bb_to_monty(width % BB_P);
    // The batch checks rows * width before launch.
    for (unsigned block = 0; block < 1 + (width - 1) / 8; ++block) {
        unsigned base = block * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned c = base + i;
            if (c < width) {
                st[i] = bb_add(st[i], bb_to_monty(src[packed ? row * width + c : c * rows + row]));
            }
        }
        permute(st);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        dst[8 * row + i] = bb_monty_mul(st[i], 1);
}

__device__ __forceinline__ void compress_parent(uint32_t* parents, const uint32_t* children, size_t p) {
    const uint32_t* left = children + (p * 16);
    const uint32_t* right = left + 8;

    uint32_t st[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        st[i] = bb_to_monty(left[i]);
        st[i + 8] = bb_to_monty(right[i]);
    }

    permute(st);

    uint32_t* out = parents + (p * 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = bb_add(bb_monty_mul(st[i], 1), left[i]);
    }
}

__global__ void kernel_merkle_layer(uint32_t* parents, const uint32_t* children, size_t num_parents) {
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < num_parents)
        compress_parent(parents, children, p);
}

// Once one block can cover a layer, barriers replace inter-kernel dependencies.
__global__ void merkle_top(uint32_t* nodes, unsigned count) {
    for (; count; count >>= 1) {
        if (threadIdx.x < count)
            compress_parent(nodes + 8 * count, nodes + 16 * count, threadIdx.x);
        __syncthreads();
    }
}

extern "C" {

int zkhol_cuda_query_device(int device_id, ZkholCudaDeviceInfo* out_info) {
    if (!out_info)
        return -1;
    memset(out_info, 0, sizeof(*out_info));
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess)
        return static_cast<int>(err);

    out_info->device_id = device_id;
    memcpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    out_info->cc_major = prop.major;
    out_info->cc_minor = prop.minor;
    out_info->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    bool cc_ok =
        (prop.major > MIN_CC_MAJOR) || (prop.major == MIN_CC_MAJOR && prop.minor >= MIN_CC_MINOR);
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

int zkhol_cuda_ntt_stage(uint32_t* d_buf, const uint32_t* d_twiddles_monty, size_t n, size_t half) {
    if (n < 2 || n > (1u << 27) || (n & (n - 1)) || !half || (half & (half - 1)) || half >= n)
        return cudaErrorInvalidValue;
    size_t pairs = n >> 1;
    const int threads = 256;
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    kernel_ntt_stage<<<blocks, threads>>>(d_buf, d_twiddles_monty, n, half, n, 1);
    return static_cast<int>(cudaGetLastError());
}

int zkhol_cuda_merkle_layer(uint32_t* d_parents, const uint32_t* d_children, size_t num_parents) {
    const int threads = 256;
    const int blocks = static_cast<int>((num_parents + threads - 1) / threads);
    kernel_merkle_layer<<<blocks, threads>>>(d_parents, d_children, num_parents);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// One stream and one reusable allocation per runtime. Keep the context
// independent of the current Rayon worker's default device and stream.
struct ZkholContext {
    int device;
    cudaStream_t stream;
    size_t limit;
    size_t allocated;
    uint32_t* pool;
    int sm_count;
    // Distinct asynchronous staging areas for inverse and forward plans.
    uint32_t early[2][2047];

    // A cached trace occupies the end of the pool. A job that needs
    // any part of it invalidates the entry before it can write there.
    uint64_t trace_id = 0, trace_reused = 0;
    size_t trace_offset = 0, trace_words = 0;
    uint64_t quotient_id = 0;
    size_t quotient_offset = 0;
    // The coefficients expire before the LDE and tree when FRI starts.
    size_t quotient_coeff_offset = 0;
    uint64_t aux_id = 0;
    size_t aux_offset = 0, aux_width = 0, aux_rows = 0, aux_coeffs = 0;
    // Each slot has a generation and an exclusive end in pool words.
    // Rotate the bounded metadata array across successive proofs.
    struct Main {
        uint64_t id;
        size_t offset, end, width, rows, coeffs;
    };
    Main mains[64]{};
    size_t next_main = 0;
    uint64_t trace_main_id = 0;

    const Main* find_main(uint64_t id) const {
        if (id)
            for (const auto& main : mains)
                if (main.id == id)
                    return &main;
        return nullptr;
    }

    uint32_t* staging = nullptr;
    size_t staging_words = 0;

    // Independent heavy rows can use smaller blocks to spread short
    // grids across the SMs. Keep four warps per block for large grids.
    unsigned row_threads(size_t rows) const {
        size_t per_sm = rows / sm_count;
        return per_sm >= 256 ? 128 : per_sm >= 128 ? 64 : 32;
    }

    // Most jobs write [0, words). A new main commitment writes low
    // transform scratch and [start, words), preserving the gap in between.
    cudaError_t reserve(size_t words, size_t start = 0, size_t scratch = 0) {
        for (auto& main : mains)
            if (main.id && (scratch > main.offset || (start < main.end && words > main.offset)))
                main.id = 0;
        if (words > quotient_coeff_offset)
            quotient_coeff_offset = 0;
        if (words > quotient_offset)
            quotient_id = 0;
        if (words > aux_offset)
            aux_id = 0;
        if (words > trace_offset)
            trace_id = 0;
        if (words > limit / sizeof(uint32_t))
            return cudaErrorMemoryAllocation;
        const size_t bytes = words * sizeof(uint32_t);
        if (bytes <= allocated)
            return cudaSuccess;
        if (pool) {
            for (auto& main : mains)
                main.id = 0;
            cudaError_t err = cudaFree(pool);
            if (err != cudaSuccess)
                return err;
            pool = nullptr;
            allocated = 0;
        }
        cudaError_t err = cudaMalloc(&pool, bytes);
        if (err == cudaSuccess)
            allocated = bytes;
        return err;
    }
};

#define CHECK(call)                                                                                     \
    do {                                                                                                \
        cudaError_t err_ = (call);                                                                      \
        if (err_ != cudaSuccess)                                                                        \
            return err_;                                                                                \
    } while (0)

int zkhol_cuda_count(int* count) {
    return cudaGetDeviceCount(count);
}
const char* zkhol_cuda_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
int zkhol_cuda_sm_count(const ZkholContext* ctx) {
    return ctx->sm_count;
}
uint64_t zkhol_cuda_trace_reused(const ZkholContext* ctx) {
    return ctx->trace_reused;
}
size_t zkhol_cuda_allocated(const ZkholContext* ctx) {
    return ctx->allocated;
}

int zkhol_cuda_open(int device, ZkholContext** out, size_t* limit_bytes) {
    CHECK(cudaSetDevice(device));
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, hash_rows));
    int sm_count;
    CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    *limit_bytes = available / 4 * 3;
    *out = new (std::nothrow) ZkholContext{device, stream, *limit_bytes, 0, nullptr, sm_count, {}};
    if (!*out) {
        cudaStreamDestroy(stream);
        return cudaErrorMemoryAllocation;
    }
    return cudaSuccess;
}

int zkhol_cuda_stage(ZkholContext* ctx, size_t bytes) {
    if (ctx->staging || !bytes)
        return cudaErrorInvalidValue;
    CHECK(cudaSetDevice(ctx->device));
    CHECK(cudaMallocHost(&ctx->staging, bytes));
    ctx->staging_words = bytes / sizeof(uint32_t);
    return cudaSuccess;
}

void zkhol_cuda_close(ZkholContext* ctx) {
    cudaSetDevice(ctx->device);
    cudaStreamDestroy(ctx->stream);
    if (ctx->staging)
        cudaFreeHost(ctx->staging);
    if (ctx->pool)
        cudaFree(ctx->pool);
    delete ctx;
}

// Drain previously enqueued transfers even if a later enqueue fails.
// No CUDA operation may retain a borrow of Rust memory after return.
template <class F> static int submit(ZkholContext* ctx, F enqueue) {
    CHECK(cudaSetDevice(ctx->device));
    cudaGetLastError();
    cudaError_t status = enqueue(ctx->stream);
    cudaError_t done = cudaStreamSynchronize(ctx->stream);
    return status == cudaSuccess ? done : status;
}

static constexpr int THREADS = 128;
static unsigned blocks(size_t n, unsigned threads = THREADS) {
    return (n + threads - 1) / threads;
}

__global__ void kernel_vec_sub(uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = bb_sub(a[i], b[i]);
}

int zkhol_cuda_vector(ZkholContext* ctx, uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n,
                      int op) {
    if (!n || n > UINT32_MAX)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(2 * n));
        auto x = ctx->pool;
        auto y = x + n;
        CHECK(cudaMemcpyAsync(x, a, n * 4, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(y, b, n * 4, cudaMemcpyHostToDevice, stream));
        switch (op) {
        case 0:
            kernel_vec_add<<<blocks(n), THREADS, 0, stream>>>(x, x, y, n);
            break;
        case 1:
            kernel_vec_sub<<<blocks(n), THREADS, 0, stream>>>(x, x, y, n);
            break;
        case 2:
            kernel_vec_mul<<<blocks(n), THREADS, 0, stream>>>(x, x, y, n);
            break;
        default:
            return cudaErrorInvalidValue;
        }
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(out, x, n * 4, cudaMemcpyDeviceToHost, stream);
    });
}

__global__ void reverse_rows(uint32_t* data, size_t n, size_t stride, size_t width) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width)
        return;
    unsigned log_n = __ffs(static_cast<unsigned>(n)) - 1;
    data += (i >> log_n) * stride;
    i &= n - 1;
    unsigned j = __brev(i) >> (32 - log_n);
    if (i < j) {
        uint32_t tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }
}

// Split the row bits into [high 5 | middle | low 5]. Bit reversal
// pairs each middle index with its reverse. One block owns both tiles,
// including the fixed points. Padding prevents shared-memory bank conflicts.
__global__ void reverse_tiles(uint32_t* data, unsigned log_n, size_t stride, uint32_t scale) {
    __shared__ uint32_t tile[2][32][33];
    const unsigned bits = log_n - 10;
    const unsigned mid = blockIdx.x & ((1u << bits) - 1);
    const unsigned partner = bits ? __brev(mid) >> (32 - bits) : 0;
    if (mid > partner)
        return;
    data += (blockIdx.x >> bits) * stride;
    const unsigned pitch = 1u << (log_n - 5);
    const unsigned x = threadIdx.x & 31;
    const unsigned rx = __brev(x) >> 27;
#pragma unroll
    for (unsigned y = threadIdx.x >> 5; y < 32; y += 8) {
        uint32_t a = data[y * pitch + mid * 32 + x];
        tile[0][y][x] = scale == 1 ? a : bb_mul(a, scale);
        if (mid != partner) {
            uint32_t b = data[y * pitch + partner * 32 + x];
            tile[1][y][x] = scale == 1 ? b : bb_mul(b, scale);
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned y = threadIdx.x >> 5; y < 32; y += 8) {
        const unsigned ry = __brev(y) >> 27;
        data[y * pitch + partner * 32 + x] = tile[0][rx][ry];
        if (mid != partner)
            data[y * pitch + mid * 32 + x] = tile[1][rx][ry];
    }
}

__global__ void scale_rows(uint32_t* data, size_t n, size_t stride, size_t width, uint32_t factor,
                           const uint32_t* powers) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width)
        return;
    unsigned col = static_cast<unsigned>(i) >> (__ffs(static_cast<unsigned>(n)) - 1);
    size_t row = i & (n - 1);
    size_t j = col * stride + row;
    data[j] = bb_mul(data[j], powers ? powers[row] : factor);
}

// Read the compact result of the inverse NTT. The trace remains
// available for LogUp in its own buffer above the coefficients.
__global__ void mask_trace(uint32_t* data, const uint32_t* input, const uint32_t* mask,
                           unsigned n, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    unsigned col = i >> (__ffs(n) - 1);
    unsigned row = i & (n - 1);
    unsigned j = col * (4 * n) + row;
    uint32_t value = input[i];
    if (row < n / 4) {
        uint32_t r = mask[col * (n / 4) + row];
        value = bb_sub(value, r);
        data[j + n] = r;
    }
    data[j] = value;
}

// Masked coefficients span 5n/4 entries. Only the forward transform
// has a power-of-two length. Keep the original shift kernel for that case.
__global__ void scale_coefficients(uint32_t* data, unsigned length, unsigned stride,
                                   unsigned count, const uint32_t* powers) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        unsigned col = i / length;
        unsigned row = i - col * length;
        unsigned j = col * stride + row;
        data[j] = bb_mul(data[j], powers[row]);
    }
}

// Transpose into a separate, compact buffer. Apply the coset shift
// for a forward transform or the normalization for a resident inverse.
__global__ void reverse_into(uint32_t* out, const uint32_t* in, const uint32_t* powers,
                             unsigned log_n, size_t stride, uint32_t scale = 1) {
    __shared__ uint32_t tile[32][33];
    const unsigned bits = log_n - 10;
    const unsigned col = blockIdx.x >> bits;
    const unsigned mid = blockIdx.x & ((1u << bits) - 1);
    const unsigned rev = bits ? __brev(mid) >> (32 - bits) : 0;
    const unsigned pitch = 1u << (log_n - 5);
    const unsigned x = threadIdx.x & 31;
    in += col * stride;
    out += col << log_n;
#pragma unroll
    for (unsigned y = threadIdx.x >> 5; y < 32; y += 8) {
        unsigned i = y * pitch + mid * 32 + x;
        tile[y][x] = bb_mul(in[i], powers ? powers[i] : scale);
    }
    __syncthreads();
#pragma unroll
    for (unsigned y = threadIdx.x >> 5; y < 32; y += 8)
        out[y * pitch + rev * 32 + x] = tile[__brev(x) >> 27][__brev(y) >> 27];
}

// After bit reversal, coefficient k from the first quarter occupies
// position 4*rev(k). The mask at n+k occupies 4*rev(k)+2. Since k < n/4
// for a mask coefficient, only every fourth group has a second value.
struct Compact {
    uint32_t* low = nullptr;
    uint32_t* high = nullptr;

    __device__ uint32_t load(unsigned i, uint32_t root4) const {
        uint32_t a = low[i >> 2];
        if (!high || (i & 12))
            return a;
        uint32_t b = high[i >> 4];
        uint32_t t = (i & 1) ? bb_monty_mul(b, root4) : b;
        return (i & 2) ? bb_sub(a, t) : bb_add(a, t);
    }
};

// Each block transforms Tile consecutive bit-reversed values. Stage s
// reads the exact host plan from packed offset (1 << s) - 1.
template <bool Extend, unsigned Tile>
__global__ void ntt_early(uint32_t* data, unsigned log_n, size_t stride, const uint32_t* twiddles,
                          Compact compact) {
    __shared__ uint32_t tile[Tile];
    const unsigned t = threadIdx.x;
    const unsigned start = blockIdx.x * Tile;
    data += (start >> log_n) * stride + (start & ((1u << log_n) - 1));
    // The first two stages map [a,0,b,0] to [a+b,a+ib,a-b,a-ib].
    if (Extend) {
        tile[t] = compact.load(start + t, twiddles[2]);
        tile[t + Tile / 2] = compact.load(start + t + Tile / 2, twiddles[2]);
    } else {
        tile[t] = data[t];
        tile[t + Tile / 2] = data[t + Tile / 2];
    }
#pragma unroll
    for (unsigned half = Extend ? 4 : 1; half <= Tile / 2; half <<= 1) {
        __syncthreads();
        unsigned j = t & (half - 1);
        unsigned left = 2 * t - j;
        uint32_t u = tile[left];
        uint32_t v = bb_monty_mul(tile[left + half], twiddles[half - 1 + j]);
        tile[left] = bb_add(u, v);
        tile[left + half] = bb_sub(u, v);
    }
    __syncthreads();
    data[t] = tile[t];
    data[t + Tile / 2] = tile[t + Tile / 2];
}

template <unsigned Tile>
static void launch_early(cudaStream_t stream, uint32_t* data, unsigned log_n, size_t stride,
                         size_t count, const uint32_t* twiddles, Compact compact) {
    if (compact.low)
        ntt_early<true, Tile><<<count / Tile, Tile / 2, 0, stream>>>(data, log_n, stride, twiddles, compact);
    else
        ntt_early<false, Tile><<<count / Tile, Tile / 2, 0, stream>>>(data, log_n, stride, twiddles, {});
}

static cudaError_t transform(cudaStream_t stream, uint32_t* data, size_t n, size_t stride, size_t width,
                             uint32_t* scratch, const uint32_t* const* twiddles, uint32_t* early,
                             Compact compact = {}, const uint32_t* source = nullptr,
                             uint32_t scale = 1) {
    if (n == 1)
        return cudaSuccess;
    unsigned log_n = 0;
    for (size_t len = n; len > 1; len >>= 1)
        ++log_n;
    if (!compact.low) {
        if (n >= 1024) {
            // Linearity lets us normalize before the butterflies. Read the
            // original main trace directly so LogUp can still use it.
            if (source)
                reverse_into<<<n * width / 1024, 256, 0, stream>>>(data, source, nullptr, log_n, stride,
                                                                   scale);
            else
                reverse_tiles<<<n * width / 1024, 256, 0, stream>>>(data, log_n, stride, scale);
        } else {
            reverse_rows<<<blocks(n * width), THREADS, 0, stream>>>(data, n, stride, width);
            CHECK(cudaGetLastError());
            if (scale != 1)
                scale_rows<<<blocks(n * width), THREADS, 0, stream>>>(data, n, stride, width, scale,
                                                                        nullptr);
        }
        CHECK(cudaGetLastError());
    }
    size_t half = 1;
    if (n >= 256) {
        // Absorb up to three tail stages in the first shared-memory
        // pass. The remaining passes each cover four or five stages.
        unsigned extra = (log_n - 8) % 5;
        unsigned tile = 256u << (extra == 4 ? 0 : extra);
        for (; half < tile; half *= 2)
            memcpy(early + half - 1, *twiddles++, half * sizeof(uint32_t));
        CHECK(cudaMemcpyAsync(scratch, early, (tile - 1) * sizeof(uint32_t), cudaMemcpyHostToDevice,
                              stream));
        auto launch = tile == 2048 ? launch_early<2048> : tile == 1024 ? launch_early<1024>
                    : tile == 512 ? launch_early<512> : launch_early<256>;
        launch(stream, data, log_n, stride, n * width, scratch, compact);
        CHECK(cudaGetLastError());
    }
    // A full group uses (legs - 1) * half twiddles, strictly below n.
    while (half >= 256 && half < n) {
        const size_t legs = 16 * half < n ? 32 : 16;
        for (size_t k = 1; k < legs; k *= 2)
            CHECK(cudaMemcpyAsync(scratch + (k - 1) * half, *twiddles++, k * half * 4,
                                  cudaMemcpyHostToDevice, stream));
        // Both dimensions are integral because half is a power of two.
        // Cap Y below the portable CUDA grid limit.
        unsigned bands = std::min<size_t>(half / 256, 32768);
        dim3 grid(n * width / (legs * THREADS * bands), bands);
        if (legs == 32)
            ntt_group<32><<<grid, THREADS, 0, stream>>>(data, scratch, n, half, stride);
        else
            ntt_group<16><<<grid, THREADS, 0, stream>>>(data, scratch, n, half, stride);
        CHECK(cudaGetLastError());
        half *= legs;
    }
    for (; half < n; half *= 2) {
        CHECK(cudaMemcpyAsync(scratch, *twiddles++, half * 4, cudaMemcpyHostToDevice, stream));
        kernel_ntt_stage<<<blocks(n / 2 * width), THREADS, 0, stream>>>(data, scratch, n, half, stride,
                                                                        width);
        CHECK(cudaGetLastError());
    }
    return cudaSuccess;
}

// Batch short columns to amortize CUDA submission and page pinning.
// Reuse the staging allocation only after the previous transfer completes.
// The device pitch includes any zero padding for the forward transform.
static cudaError_t upload_columns(ZkholContext* ctx, uint32_t* data, const uint32_t* const* cols,
                                  size_t width, size_t n, size_t stride) {
    const size_t chunk = ctx->staging_words / n;
    if (width < 4 || chunk < 4) {
        for (size_t j = 0; j < width; ++j)
            CHECK(
                cudaMemcpyAsync(data + j * stride, cols[j], n * 4, cudaMemcpyHostToDevice, ctx->stream));
        return cudaSuccess;
    }
    for (size_t start = 0; start < width; start += chunk) {
        size_t count = std::min(chunk, width - start);
        for (size_t j = 0; j < count; ++j)
            memcpy(ctx->staging + j * n, cols[start + j], n * 4);
        CHECK(cudaMemcpy2DAsync(data + start * stride, stride * 4, ctx->staging, n * 4, n * 4, count,
                                cudaMemcpyHostToDevice, ctx->stream));
        if (start + count < width)
            CHECK(cudaStreamSynchronize(ctx->stream));
    }
    // Each job has at most one column upload. The final chunk remains
    // untouched until a download on the same stream or the end of the job.
    return cudaSuccess;
}

static cudaError_t download(ZkholContext* ctx, uint32_t* const* out, const uint32_t* data, size_t width,
                            size_t n, size_t stride) {
    const size_t chunk = ctx->staging_words / n;
    if (width < 4 || chunk < 4) {
        for (size_t j = 0; j < width; ++j)
            CHECK(
                cudaMemcpyAsync(out[j], data + j * stride, n * 4, cudaMemcpyDeviceToHost, ctx->stream));
        return cudaSuccess;
    }
    for (size_t start = 0; start < width; start += chunk) {
        size_t count = std::min(chunk, width - start);
        CHECK(cudaMemcpy2DAsync(ctx->staging, n * 4, data + start * stride, stride * 4, n * 4, count,
                                cudaMemcpyDeviceToHost, ctx->stream));
        CHECK(cudaStreamSynchronize(ctx->stream));
        for (size_t j = 0; j < count; ++j)
            memcpy(out[start + j], ctx->staging + j * n, n * 4);
    }
    return cudaSuccess;
}

static cudaError_t build_tree(ZkholContext* ctx, uint32_t* nodes, size_t rows) {
    cudaStream_t stream = ctx->stream;
    CHECK(cudaMemsetAsync(nodes, 0, 32, stream));
    size_t k = rows / 2;
    for (; k > THREADS; k >>= 1) {
        unsigned threads = ctx->row_threads(k);
        kernel_merkle_layer<<<blocks(k, threads), threads, 0, stream>>>(nodes + 8 * k, nodes + 16 * k,
                                                                        k);
        CHECK(cudaGetLastError());
    }
    if (k) {
        merkle_top<<<1, THREADS, 0, stream>>>(nodes, k);
        CHECK(cudaGetLastError());
    }
    return cudaSuccess;
}

static cudaError_t enqueue_batch(ZkholContext* ctx, cudaStream_t stream, const ZkholBatch& b,
                                 bool logup_input = false, const uint32_t* chunks = nullptr) {
    const size_t rows = b.rows, width = b.width;
    const bool leaves = b.packed && width == 8;
    if (!rows || rows > (1u << 27) || !width || width > UINT32_MAX / rows || b.n > rows || !b.n ||
        (b.tree && (rows & (rows - 1))))
        return cudaErrorInvalidValue;
    if (b.packed) {
        if ((width != 4 && !leaves) || b.columns || b.inverse || b.forward || b.extended || !b.digests ||
            b.n != rows)
            return cudaErrorInvalidValue;
    } else if (!b.columns && !logup_input && !chunks) {
        return cudaErrorInvalidValue;
    }
    if ((b.inverse && (b.n & (b.n - 1))) || (b.forward && (rows & (rows - 1))))
        return cudaErrorInvalidValue;
    if (b.forward && !b.powers)
        return cudaErrorInvalidValue;
    const size_t matrix = leaves ? 0 : width * rows;
    const size_t hashes = b.digests ? (b.tree ? 16 : 8) * rows : 0;
    // The tree can reuse the transform scratch area.
    const bool retain = b.aux_id || b.main_id;
    if (b.offset > ctx->limit / sizeof(uint32_t) ||
        (b.main_id && (b.aux_id || logup_input || b.n < 1024 || b.offset < b.n * width)) ||
        (retain && (b.tree != 2 || !b.digests || b.packed || !b.forward || !b.inverse ||
                     rows != 4 * b.n || b.coefficients)))
        return cudaErrorInvalidValue;
    if (b.mask && (!(logup_input || b.main_id) || b.offset < b.n * width || !retain))
        return cudaErrorInvalidValue;
    const size_t length = b.n + (b.mask ? b.n / 4 : 0);
    // Retain the coefficients after the tree. The original main trace
    // follows them so LogUp can read it after global challenge sampling.
    const size_t coeffs = retain ? b.n * width : 0;
    const size_t end = b.offset + matrix + (hashes ? hashes : rows) + (retain ? length * width : 0);
    if (b.main_id) {
        if (b.pool_words < end + coeffs || b.pool_words > ctx->limit / sizeof(uint32_t))
            return cudaErrorInvalidValue;
        if (b.pool_words > ctx->allocated / sizeof(uint32_t))
            CHECK(ctx->reserve(b.pool_words));
        CHECK(ctx->reserve(end + coeffs, b.offset, coeffs));
    } else {
        CHECK(ctx->reserve(end));
    }
    uint32_t* data = ctx->pool + b.offset;
    uint32_t* scratch = data + matrix;
    // Borrow the unused tree space or the future AIR workspace. Preserve
    // the generic transform for other blowups and tight memory layouts.
    Compact compact;
    if (b.forward && rows == 4 * b.n && b.n >= 1024) {
        if (b.mask) {
            // Reuse the mask upload area and keep the tail beyond the NTT plan.
            if (b.n / 4 >= 1024 && rows + (b.n / 4) * width <= hashes) {
                compact.low = ctx->pool;
                compact.high = scratch + rows;
            }
        } else if (b.n * width + rows <= hashes) {
            compact.low = scratch + rows;
        } else if (b.n * width <= b.offset) {
            compact.low = ctx->pool;
        }
    }
    // The fused LogUp path writes contiguous columns directly after the
    // tree. Transform in place and keep the coefficients there for OOD.
    const bool packed_input = logup_input || b.main_id;
    uint32_t* input = packed_input ? scratch + hashes : data;
    const size_t pitch = packed_input ? b.n : rows;
    if (b.main_id) {
        CHECK(upload_columns(ctx, input + length * width, b.columns, width, b.n, b.n));
    } else if (chunks) {
        if (!compact.low || b.inverse || packed_input || b.columns || b.packed)
            return cudaErrorInvalidValue;
    } else if (logup_input) {
        if ((!compact.low && !b.mask) || !b.aux_id)
            return cudaErrorInvalidValue;
    } else if (!b.packed) {
        if (b.n < rows && !compact.low)
            CHECK(cudaMemsetAsync(data, 0, matrix * 4, stream));
        CHECK(upload_columns(ctx, data, b.columns, width, b.n, rows));
    } else if (!leaves) {
        CHECK(cudaMemcpyAsync(data, b.packed, matrix * 4, cudaMemcpyHostToDevice, stream));
    }
    if (b.inverse) {
        const uint32_t* trace = b.main_id ? input + length * width : nullptr;
        CHECK(transform(stream, input, b.n, pitch, width, scratch, b.inverse, ctx->early[0],
                        {}, trace, b.inv_n));
        if (b.aux_id && !logup_input)
            CHECK(cudaMemcpy2DAsync(scratch + hashes, b.n * 4, data, rows * 4, b.n * 4, width,
                                    cudaMemcpyDeviceToDevice, stream));
        if (b.coefficients)
            CHECK(download(ctx, b.coefficients, data, width, b.n, rows));
    }
    if (b.mask) {
        CHECK(cudaMemcpyAsync(ctx->pool, b.mask, (b.n / 4) * width * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream));
        if (!compact.low)
            CHECK(cudaMemsetAsync(data, 0, matrix * sizeof(uint32_t), stream));
        mask_trace<<<blocks(coeffs), THREADS, 0, stream>>>(data, input, ctx->pool, b.n, coeffs);
        CHECK(cudaGetLastError());
        // Preserve unshifted masked coefficients for both OOD evaluations.
        CHECK(cudaMemcpy2DAsync(input, length * 4, data, rows * 4, length * 4, width,
                                cudaMemcpyDeviceToDevice, stream));
    }
    if (b.forward) {
        CHECK(cudaMemcpyAsync(scratch, b.powers, length * 4, cudaMemcpyHostToDevice, stream));
        if (compact.low) {
            unsigned log_n = 0;
            for (size_t len = b.n; len > 1; len >>= 1)
                ++log_n;
            const size_t stride = compact.high ? length : chunks ? b.n : pitch;
            reverse_into<<<b.n * width / 1024, 256, 0, stream>>>(
                compact.low, chunks ? chunks : input, scratch, log_n, stride);
            if (compact.high) {
                CHECK(cudaGetLastError());
                reverse_into<<<(b.n / 4) * width / 1024, 256, 0, stream>>>(
                    compact.high, input + b.n, scratch + b.n, log_n - 2, stride);
            }
        } else if (length & (length - 1)) {
            scale_coefficients<<<blocks(length * width), THREADS, 0, stream>>>(
                data, length, rows, length * width, scratch);
        } else {
            scale_rows<<<blocks(b.n * width), THREADS, 0, stream>>>(data, b.n, rows, width, 0, scratch);
        }
        CHECK(cudaGetLastError());
        CHECK(transform(stream, data, rows, rows, width, scratch, b.forward, ctx->early[1], compact));
    }
    if (b.digests) {
        uint32_t* dst = scratch + (b.tree ? 8 * rows : 0);
        if (leaves) {
            CHECK(cudaMemcpyAsync(dst, b.packed, rows * 32, cudaMemcpyHostToDevice, stream));
        } else {
            unsigned threads = ctx->row_threads(rows);
            hash_rows<<<blocks(rows, threads), threads, 0, stream>>>(dst, data, rows, width,
                                                                     b.packed != nullptr);
            CHECK(cudaGetLastError());
        }
        if (b.tree)
            CHECK(build_tree(ctx, scratch, rows));
        if (b.tree == 2)
            CHECK(cudaMemcpyAsync(b.digests, scratch + 8, 32, cudaMemcpyDeviceToHost, stream));
        else
            CHECK(cudaMemcpyAsync(b.digests, scratch, hashes * 4, cudaMemcpyDeviceToHost, stream));
    }
    if (b.extended)
        CHECK(download(ctx, b.extended, data, width, rows, rows));
    if (b.main_id) {
        ctx->mains[ctx->next_main] = {b.main_id, b.offset, end + coeffs, width, rows, length};
        ctx->next_main = (ctx->next_main + 1) % (sizeof(ctx->mains) / sizeof(ctx->mains[0]));
    }
    if (b.aux_id) {
        // A smaller replacement can fit below an older quotient. The pair
        // must still expire together when the auxiliary generation changes.
        ctx->quotient_id = 0;
        ctx->aux_id = b.aux_id;
        ctx->aux_offset = b.offset;
        ctx->aux_width = width;
        ctx->aux_rows = rows;
        ctx->aux_coeffs = length;
    }
    return cudaSuccess;
}

int zkhol_cuda_batch(ZkholContext* ctx, const ZkholBatch* batch) {
    return submit(ctx, [&](cudaStream_t stream) { return enqueue_batch(ctx, stream, *batch); });
}

// Layout from the low end of the pool: FRI and OOD scratch, quotient
// LDE and tree, main LDE, auxiliary LDE and tree, auxiliary coefficients.
int zkhol_cuda_quotient_commit(ZkholContext* ctx, uint64_t aux_id, uint64_t id, const ZkholBatch* b) {
    if (!aux_id || aux_id != ctx->aux_id || ctx->trace_id != aux_id)
        return -1;
    if (!id || b->width != 12 || b->rows != ctx->aux_rows ||
        (b->n != b->rows / 4 && b->n != b->rows / 4 + b->rows / 16) ||
        b->tree != 2 || b->aux_id || b->main_id || b->inverse || !b->forward || !b->digests)
        return cudaErrorInvalidValue;
    if (b->offset > ctx->trace_offset || 28 * b->rows > ctx->trace_offset - b->offset)
        return -1;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(enqueue_batch(ctx, stream, *b));
        ctx->quotient_coeff_offset = 0;
        ctx->quotient_id = id;
        ctx->quotient_offset = b->offset;
        return cudaSuccess;
    });
}

#include "prover.cuh"
