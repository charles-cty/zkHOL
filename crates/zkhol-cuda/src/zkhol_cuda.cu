#include "zkhol_cuda.h"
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
                st[0] = bb_sbox7(bb_add(st[0], INT_RC[k]));
                uint32_t sum = 0;
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    sum = bb_add(sum, st[i]);
#pragma unroll
                for (int i = 0; i < 16; ++i)
                    st[i] = bb_add(sum, bb_mul(st[i], DIAG[i]));
            }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i)
            st[i] = bb_sbox7(bb_add(st[i], EXT_RC[16 * r + i]));
        external_layer(st);
    }
}

__global__ void hash_rows(uint32_t* dst, const uint32_t* src, size_t rows, size_t width, bool packed) {
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    uint32_t st[16] = {};
    st[15] = width % BB_P;
    for (size_t base = 0; base < width; base += 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            size_t c = base + i;
            if (c < width) {
                st[i] = bb_add(st[i], src[packed ? row * width + c : c * rows + row]);
            }
        }
        permute(st);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        dst[8 * row + i] = st[i];
}

__global__ void kernel_merkle_layer(uint32_t* parents, const uint32_t* children, size_t num_parents) {
    size_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_parents)
        return;

    const uint32_t* left = children + (p * 16);
    const uint32_t* right = left + 8;

    uint32_t st[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        st[i] = left[i];
        st[i + 8] = right[i];
    }

    permute(st);

    uint32_t* out = parents + (p * 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        out[i] = bb_add(st[i], left[i]);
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
    strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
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

    cudaError_t reserve(size_t words) {
        if (words > limit / sizeof(uint32_t))
            return cudaErrorMemoryAllocation;
        const size_t bytes = words * sizeof(uint32_t);
        if (bytes <= allocated)
            return cudaSuccess;
        if (pool) {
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

int zkhol_cuda_count(int* count) { return cudaGetDeviceCount(count); }
const char* zkhol_cuda_error(int code) { return cudaGetErrorString(static_cast<cudaError_t>(code)); }
size_t zkhol_cuda_allocated(const ZkholContext* ctx) { return ctx->allocated; }

int zkhol_cuda_open(int device, ZkholContext** out, size_t* limit_bytes) {
    CHECK(cudaSetDevice(device));
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, hash_rows));
    size_t available, total;
    CHECK(cudaMemGetInfo(&available, &total));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    *limit_bytes = available / 4 * 3;
    *out = new (std::nothrow) ZkholContext{device, stream, *limit_bytes, 0, nullptr};
    if (!*out) {
        cudaStreamDestroy(stream);
        return cudaErrorMemoryAllocation;
    }
    return cudaSuccess;
}

void zkhol_cuda_close(ZkholContext* ctx) {
    cudaSetDevice(ctx->device);
    cudaStreamDestroy(ctx->stream);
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
static unsigned blocks(size_t n) { return (n + THREADS - 1) / THREADS; }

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
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width)
        return;
    data += (i / n) * stride;
    i %= n;
    size_t j = __brev(static_cast<unsigned>(i)) >> (__clz(static_cast<unsigned>(n)) + 1);
    if (i < j) {
        uint32_t tmp = data[i];
        data[i] = data[j];
        data[j] = tmp;
    }
}

__global__ void scale_rows(uint32_t* data, size_t n, size_t stride, size_t width, uint32_t factor,
                           const uint32_t* powers) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * width)
        return;
    size_t j = (i / n) * stride + i % n;
    data[j] = bb_mul(data[j], powers ? powers[i % n] : factor);
}

static cudaError_t transform(cudaStream_t stream, uint32_t* data, size_t n, size_t stride, size_t width,
                             uint32_t* scratch, const uint32_t* const* twiddles) {
    if (n == 1)
        return cudaSuccess;
    reverse_rows<<<blocks(n * width), THREADS, 0, stream>>>(data, n, stride, width);
    CHECK(cudaGetLastError());
    for (size_t half = 1; half < n; half *= 2) {
        CHECK(cudaMemcpyAsync(scratch, *twiddles++, half * 4, cudaMemcpyHostToDevice, stream));
        kernel_ntt_stage<<<blocks(n / 2 * width), THREADS, 0, stream>>>(data, scratch, n, half, stride,
                                                                        width);
        CHECK(cudaGetLastError());
    }
    return cudaSuccess;
}

static cudaError_t download(cudaStream_t stream, uint32_t* const* out, const uint32_t* data, size_t n,
                            const ZkholBatch& b) {
    for (size_t j = 0; j < b.width; ++j) {
        CHECK(cudaMemcpyAsync(out[j], data + j * b.rows, n * 4, cudaMemcpyDeviceToHost, stream));
    }
    return cudaSuccess;
}

static cudaError_t enqueue_batch(ZkholContext* ctx, cudaStream_t stream, const ZkholBatch& b) {
    const size_t rows = b.rows, width = b.width;
    const bool leaves = b.packed && width == 8;
    if (!rows || rows > (1u << 27) || !width || width > UINT32_MAX / rows || b.n > rows || !b.n ||
        (b.tree && (rows & (rows - 1))))
        return cudaErrorInvalidValue;
    if (b.packed) {
        if ((width != 4 && !leaves) || b.columns || b.inverse || b.forward || b.extended || !b.digests ||
            b.n != rows)
            return cudaErrorInvalidValue;
    } else if (!b.columns) {
        return cudaErrorInvalidValue;
    }
    if ((b.inverse || b.forward) && ((b.n & (b.n - 1)) || (rows & (rows - 1))))
        return cudaErrorInvalidValue;
    if (b.forward && !b.powers)
        return cudaErrorInvalidValue;
    const size_t matrix = leaves ? 0 : width * rows;
    const size_t hashes = b.digests ? (b.tree ? 16 : 8) * rows : 0;
    // The tree can reuse the transform scratch area.
    CHECK(ctx->reserve(matrix + (hashes ? hashes : rows)));
    uint32_t* data = ctx->pool;
    uint32_t* scratch = data + matrix;
    if (!b.packed) {
        if (b.n < rows)
            CHECK(cudaMemsetAsync(data, 0, matrix * 4, stream));
        for (size_t j = 0; j < width; ++j) {
            CHECK(
                cudaMemcpyAsync(data + j * rows, b.columns[j], b.n * 4, cudaMemcpyHostToDevice, stream));
        }
    } else if (!leaves) {
        CHECK(cudaMemcpyAsync(data, b.packed, matrix * 4, cudaMemcpyHostToDevice, stream));
    }
    if (b.inverse) {
        CHECK(transform(stream, data, b.n, rows, width, scratch, b.inverse));
        scale_rows<<<blocks(b.n * width), THREADS, 0, stream>>>(data, b.n, rows, width, b.inv_n,
                                                                nullptr);
        CHECK(cudaGetLastError());
        if (b.coefficients)
            CHECK(download(stream, b.coefficients, data, b.n, b));
    }
    if (b.forward) {
        CHECK(cudaMemcpyAsync(scratch, b.powers, b.n * 4, cudaMemcpyHostToDevice, stream));
        scale_rows<<<blocks(b.n * width), THREADS, 0, stream>>>(data, b.n, rows, width, 0, scratch);
        CHECK(cudaGetLastError());
        CHECK(transform(stream, data, rows, rows, width, scratch, b.forward));
    }
    if (b.digests) {
        uint32_t* dst = scratch + (b.tree ? 8 * rows : 0);
        if (leaves) {
            CHECK(cudaMemcpyAsync(dst, b.packed, rows * 32, cudaMemcpyHostToDevice, stream));
        } else {
            hash_rows<<<blocks(rows), THREADS, 0, stream>>>(dst, data, rows, width, b.packed != nullptr);
            CHECK(cudaGetLastError());
        }
        if (b.tree) {
            CHECK(cudaMemsetAsync(scratch, 0, 32, stream));
            for (size_t k = rows / 2; k; k /= 2) {
                kernel_merkle_layer<<<blocks(k), THREADS, 0, stream>>>(scratch + 8 * k, scratch + 16 * k,
                                                                       k);
                CHECK(cudaGetLastError());
            }
        }
        CHECK(cudaMemcpyAsync(b.digests, scratch, hashes * 4, cudaMemcpyDeviceToHost, stream));
    }
    if (b.extended)
        CHECK(download(stream, b.extended, data, rows, b));
    return cudaSuccess;
}

int zkhol_cuda_batch(ZkholContext* ctx, const ZkholBatch* batch) {
    return submit(ctx, [&](cudaStream_t stream) { return enqueue_batch(ctx, stream, *batch); });
}
