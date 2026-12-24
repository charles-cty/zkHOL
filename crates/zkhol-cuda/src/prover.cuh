// Included after the context and transform helpers in zkhol_cuda.cu.
#include "rows.cuh"

static Ext read_ext(const U* host) {
    return {host[0], host[1], host[2], host[3]};
}

__global__ void sum_slots(Rows r, U first, U end) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= r.n)
        return;
    Ext sum = ext(0);
    for (U k = first; k < end; ++k)
        sum = add(sum, r.aux(k, i));
    r.out[i] = sum;
}

// In-place exclusive scan. Recursively scan the block totals, then add
// their offsets on the way back down. Partial blocks contribute zeros.
__global__ void scan_blocks(Ext* values, U n, Ext* totals) {
    __shared__ Ext buf[THREADS];
    U t = threadIdx.x, i = blockIdx.x * THREADS + t;
    Ext x = i < n ? values[i] : ext(0);
    for (U step = 1; step < THREADS; step *= 2) {
        buf[t] = x;
        __syncthreads();
        if (t >= step)
            x = add(x, buf[t - step]);
        __syncthreads();
    }
    if (t == THREADS - 1)
        totals[blockIdx.x] = x;
    if (i < n)
        values[i] = sub(x, values[i]);
}

__global__ void add_offsets(Ext* values, U n, const Ext* offsets) {
    U i = blockIdx.x * THREADS + threadIdx.x;
    if (i < n)
        values[i] = add(values[i], offsets[blockIdx.x]);
}

static cudaError_t scan(cudaStream_t stream, Ext* values, U n, U* total) {
    U count = blocks(n);
    Ext* sums = values + n;
    scan_blocks<<<count, THREADS, 0, stream>>>(values, n, sums);
    CHECK(cudaGetLastError());
    if (count == 1)
        return cudaMemcpyAsync(total, sums, sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    CHECK(scan(stream, sums, count, total));
    add_offsets<<<count, THREADS, 0, stream>>>(values, n, sums);
    return cudaGetLastError();
}

__global__ void unpack(const Ext* in, U* columns, U n) {
    U i = blockIdx.x * THREADS + threadIdx.x;
    if (i < n)
        in[i].store(columns + i, n);
}

static cudaError_t enqueue_logup(ZkholContext* ctx, const ZkholRows& b, size_t head) {
    cudaStream_t stream = ctx->stream;
    const size_t n = b.n;
    Rows r{};
    r.data = ctx->pool + head;
    r.aux_data = r.data + b.main * n;
    r.out = reinterpret_cast<Ext*>(ctx->pool);
    r.n = r.stride = n;
    r.alpha = read_ext(b.params[0]);
    r.beta = read_ext(b.params[1]);
    if (b.main_id) {
        const auto* main = ctx->find_main(b.main_id);
        if (!main)
            return cudaErrorInvalidValue;
        r.data = ctx->pool + main->offset + (main->width + 16) * main->rows + b.main * main->coeffs;
        if (b.digests)
            CHECK(upload_columns(ctx, r.aux_data, b.columns + b.main, b.digests, n, n));
    } else {
        CHECK(upload_columns(ctx, r.data, b.columns, b.main + b.digests, n, n));
    }
    CHECK(launch_rows(stream, r, b.chip, b.main, b.aux, b.digests, true, ctx->row_threads(n)));
    sum_slots<<<blocks(n), THREADS, 0, stream>>>(r, b.digests / 4, b.aux / 4 - 1);
    CHECK(cudaGetLastError());
    CHECK(scan(stream, r.out, n, b.out));
    unpack<<<blocks(n), THREADS, 0, stream>>>(r.out, r.aux_data + (b.aux - 4) * n, n);
    CHECK(cudaGetLastError());
    if (b.trace)
        return download(ctx, b.trace, r.aux_data + b.digests * n, b.aux - b.digests, n, n);
    return cudaSuccess;
}

int zkhol_cuda_logup_commit(ZkholContext* ctx, const ZkholRows* b, const ZkholBatch* batch) {
    const size_t n = b->n;
    if (batch->main_id || !batch->aux_id || batch->n != n || n < 1024 || n > (1u << 25) || (n & (n - 1)) ||
        batch->rows != 4 * n || batch->width != b->aux || b->aux < 4 || b->aux > 65536 ||
        b->main > 65536 || b->chip > 255 || b->digests > b->aux - 4 || b->stride != n ||
        b->trace || batch->offset > ctx->limit / sizeof(U) || batch->offset < n * b->aux)
        return cudaErrorInvalidValue;
    // The main input borrows unused tree space. The coefficient buffer
    // starts where the tree ends. Reserve once before writing either.
    size_t coeff = batch->offset + (b->aux + 16) * batch->rows;
    size_t length = n + (batch->mask ? n / 4 : 0);
    if (b->main_id) {
        const auto* main = ctx->find_main(b->main_id);
        if (!main || main->width != b->main || main->rows != batch->rows ||
            main->offset < coeff + b->aux * length)
            return -1;
    }
    if (coeff < (8 + b->main) * n)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(coeff + b->aux * length));
        CHECK(enqueue_logup(ctx, *b, coeff - b->main * n));
        return enqueue_batch(ctx, stream, *batch, true);
    });
}

// The upper four columns contain packed AIR values. Unpack into the
// low four columns before reusing the input for transform scratch.
static cudaError_t enqueue_inverse(ZkholContext* ctx, size_t n, const U* const* inv) {
    cudaStream_t stream = ctx->stream;
    U* data = ctx->pool;
    U* scratch = data + 4 * n;
    unpack<<<blocks(n), THREADS, 0, stream>>>(reinterpret_cast<Ext*>(scratch), data, n);
    CHECK(cudaGetLastError());
    return transform(stream, data, n, n, 4, scratch, inv, ctx->early[0]);
}

// A 4N-point interpolation has four coordinates. Check every coefficient
// in [3N, 4N) and transpose the first three chunks to chunk-major order.
__global__ void split_quotient(U* chunks, U* bad, const U* data, const U* powers,
                               U inv_n, U n) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * n)
        return;
    U row = i & (n - 1);
    U value = bb_mul(bb_mul(data[i], inv_n), powers[row]);
    U size = n / 4;
    U chunk = row / size;
    if (chunk == 3) {
        if (value)
            atomicMin(bad, i);
    } else {
        U coordinate = i / n;
        chunks[(4 * chunk + coordinate) * size + (row & (size - 1))] = value;
    }
}

static cudaError_t enqueue_quotient(ZkholContext* ctx, const ZkholRows& b) {
    const auto& plan = *b.interpolation;
    const auto& q = *b.quotient;
    const size_t n = b.n;
    cudaStream_t stream = ctx->stream;
    CHECK(enqueue_inverse(ctx, n, plan.inverse));
    U* powers = ctx->pool + 4 * n;
    U* bad = powers + n;
    // OOD needs only the bottom of the FRI scratch area. Use its top
    // for the 12 coefficient columns until the last evaluation finishes.
    const size_t offset = q.offset - 3 * n;
    U* chunks = ctx->pool + offset;
    CHECK(cudaMemcpyAsync(powers, plan.powers, n * 4, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemsetAsync(bad, 0xff, sizeof(U), stream));
    split_quotient<<<blocks(4 * n), THREADS, 0, stream>>>(chunks, bad, ctx->pool, powers, plan.inv_n, n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(b.bad, bad, sizeof(U), cudaMemcpyDeviceToHost, stream));
    CHECK(enqueue_batch(ctx, stream, q, false, chunks));
    ctx->quotient_id = b.quotient_id;
    ctx->quotient_offset = q.offset;
    ctx->quotient_coeff_offset = offset;
    return cudaSuccess;
}

static cudaError_t enqueue_interpolate(ZkholContext* ctx, size_t n, const U* const* inv, U inv_n,
                                       const U* powers, U* const* out) {
    cudaStream_t stream = ctx->stream;
    U* data = ctx->pool;
    U* scratch = data + 4 * n;
    CHECK(enqueue_inverse(ctx, n, inv));
    scale_rows<<<blocks(4 * n), THREADS, 0, stream>>>(data, n, n, 4, inv_n, nullptr);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(scratch, powers, n * 4, cudaMemcpyHostToDevice, stream));
    scale_rows<<<blocks(4 * n), THREADS, 0, stream>>>(data, n, n, 4, 0, scratch);
    CHECK(cudaGetLastError());
    return download(ctx, out, data, 4, n, n);
}

int zkhol_cuda_rows(ZkholContext* ctx, const ZkholRows* b) {
    const bool logup = b->trace != nullptr;
    const auto* plan = b->interpolation;
    if (plan && (logup || !b->aux_id || plan->n != b->n || !plan->inverse ||
                 !plan->powers || (!plan->coefficients && !b->quotient)))
        return cudaErrorInvalidValue;
    const auto* main = ctx->find_main(b->main_id);
    if (b->main_id && (logup || !b->aux_id || !main || main->rows != b->n ||
                       main->width != b->main || main->offset < ctx->aux_offset))
        return -1;
    if (b->aux_id && ctx->aux_id != b->aux_id)
        return -1;
    const size_t n = b->n, stride = b->stride;
    if (!n || n > (1u << 27) || stride < n || stride > (1u << 28) || (logup && n != stride) ||
        b->main > 65536 || b->aux > 65536 || b->digests > b->aux || b->chip > 255 ||
        (!logup && (!b->points || !b->domain || b->domain > (1u << 27) || b->blowup > n)))
        return cudaErrorInvalidValue;
    if (const auto* q = b->quotient) {
        if (!plan || !b->bad || !b->quotient_id || b->blowup != 4 || b->domain * 4 != n ||
            q->width != 12 || q->n != b->domain || q->n < 1024 || q->rows != n ||
            q->tree != 2 || !q->digests || !q->forward || q->inverse || q->main_id || q->aux_id ||
            q->offset < 9 * n)
            return cudaErrorInvalidValue;
        size_t upload = main ? 0 : b->main * n;
        if (q->offset > ctx->aux_offset || 28 * n + upload > ctx->aux_offset - q->offset)
            return -1;
    }
    return submit(ctx, [&](cudaStream_t stream) {
        size_t matrix = (b->main + b->aux) * stride;
        // The scan hierarchy above the first level needs at most n elements.
        size_t head = (logup ? 8 : 5) * n;
        // Leave room for a quotient commitment (12 columns and 16 tree
        // words per row) and the two-point reduction of either matrix.
        if (!logup && b->trace_id && stride == n) {
            size_t coeffs = b->domain;
            size_t reduction = std::max(b->main, b->aux) * (coeffs + 8 * blocks(coeffs));
            size_t workspace = std::max(28 * n, reduction);
            if (matrix + workspace <= ctx->limit / sizeof(U))
                head = workspace;
        }
        if (b->aux_id) {
            // Only host-backed main columns need a slot below the auxiliary LDE.
            const size_t uploaded = main ? 0 : b->main;
            if (logup || stride != n || ctx->aux_id != b->aux_id ||
                ctx->aux_rows != n || ctx->aux_width != b->aux ||
                ctx->aux_offset < (uploaded + (plan ? 8 : 5)) * n)
                return cudaErrorInvalidValue;
            head = ctx->aux_offset - uploaded * n;
            CHECK(ctx->reserve(ctx->aux_offset));
        } else {
            CHECK(ctx->reserve(matrix + head));
        }
        if (logup)
            return enqueue_logup(ctx, *b, head);
        U* scratch = ctx->pool;
        Rows r{};
        r.data = ctx->pool + (main ? main->offset : head);
        r.aux_data = main ? ctx->pool + ctx->aux_offset : r.data + b->main * stride;
        r.n = n;
        r.stride = stride;
        r.domain = b->domain;
        r.blowup = b->blowup;
        r.last = b->last;
        r.out = reinterpret_cast<Ext*>(plan ? scratch + 4 * n : scratch);
        r.alpha = read_ext(b->params[0]);
        r.beta = read_ext(b->params[1]);
        r.claim = read_ext(b->params[2]);
        r.zeta = read_ext(b->params[3]);
        r.lambda = read_ext(b->params[4]);
        const size_t extra = b->aux_id ? 0 : b->aux;
        if (!main)
            CHECK(upload_columns(ctx, r.data, b->columns, b->main + extra, stride, stride));
        r.points = plan ? scratch : scratch + 4 * n;
        CHECK(cudaMemcpyAsync(r.points, b->points, n * 4, cudaMemcpyHostToDevice, stream));
        CHECK(launch_rows(stream, r, b->chip, b->main, b->aux, b->digests, false, ctx->row_threads(n)));
        if (b->quotient) {
            CHECK(enqueue_quotient(ctx, *b));
        } else if (plan) {
            CHECK(enqueue_interpolate(ctx, n, plan->inverse, plan->inv_n, plan->powers,
                                      plan->coefficients));
        } else {
            CHECK(cudaMemcpyAsync(b->out, r.out, n * sizeof(Ext), cudaMemcpyDeviceToHost, stream));
        }
        ctx->trace_main_id = b->main_id;
        ctx->trace_offset = head;
        ctx->trace_words = matrix;
        ctx->trace_id = stride == n ? b->trace_id : 0;
        return cudaSuccess;
    });
}

__global__ void deep_rows(const U* main, U split, const U* data, const U* quotient, const U* points, const Ext* weights,
                          Ext* out, U n, U common, U width, Ext z, Ext gz, Ext sum, Ext next_sum, bool masked) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Ext trace = ext(0);
    for (U j = 0; j < split; ++j)
        trace = add(trace, mul(weights[j], main[j * n + i]));
    for (U j = split; j < common; ++j)
        trace = add(trace, mul(weights[j], data[(j - split) * n + i]));
    Ext full = trace;
    for (U j = common; j < width; ++j)
        full = add(full, mul(weights[j], quotient[(j - common) * n + i]));
    Ext value = add(mul(sub(full, sum), inverse(sub(points[i], z))),
                    mul(sub(trace, next_sum), inverse(sub(points[i], gz))));
    out[i] = masked ? add(out[i], value) : value;
}

static cudaError_t fri_commit(ZkholContext*, U*, size_t, U*);

// With a resident quotient, put DEEP at the start of FRI layer zero.
// The first tree overwrites points and weights only after deep_rows finishes.
static int run_deep(ZkholContext* ctx, const ZkholDeep* b, size_t extra, U* root) {
    size_t n = b->n, width = b->width;
    if (b->quotient_id && (!b->aux_id || b->quotient_id != ctx->quotient_id ||
                           width != b->common + 12 || n != ctx->aux_rows))
        return -1;
    if (root && (!b->quotient_id || 40 * n + extra > ctx->quotient_offset))
        return -1;
    const auto* main = b->aux_id ? ctx->find_main(ctx->trace_main_id) : nullptr;
    if (b->aux_id && ctx->trace_main_id && !main)
        return -1;
    // Missing columns must never be read from the host on eviction.
    if (b->aux_id && (b->aux_id != ctx->aux_id || ctx->trace_id != b->trace_id ||
                      ctx->trace_words != b->common * n))
        return -1;
    if (!n || n > (1u << 27) || !width || width > UINT32_MAX / n || b->common > width)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        const size_t scratch = (width - b->common + 5) * n + 4 * width;
        bool reuse = b->trace_id && ctx->trace_id == b->trace_id && ctx->trace_words == b->common * n &&
                     scratch <= ctx->trace_offset;
        if (b->aux_id && !reuse)
            return cudaErrorInvalidValue;
        const size_t skip = b->quotient_id ? width : (reuse ? b->common : 0);
        const size_t words = (width - skip + 5) * n + 4 * width;
        if (b->quotient_id && words > ctx->quotient_offset)
            return cudaErrorInvalidValue;
        CHECK(ctx->reserve(root ? 40 * n + extra : words));
        const U* data = ctx->pool + (reuse ? ctx->trace_offset : 0);
        const U* quotient = ctx->pool + (b->quotient_id ? ctx->quotient_offset : (b->common - skip) * n);
        U* points = ctx->pool + (root ? 4 : width - skip) * n;
        Ext* weights = reinterpret_cast<Ext*>(points + n);
        Ext* out = root ? reinterpret_cast<Ext*>(ctx->pool) : weights + width;
        if (b->additive)
            CHECK(cudaMemcpyAsync(out, b->additive, n * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        if (skip < width)
            CHECK(upload_columns(ctx, ctx->pool, b->columns + skip, width - skip, n, n));
        ctx->trace_reused += skip * n * sizeof(U);
        CHECK(cudaMemcpyAsync(points, b->points, n * 4, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(weights, b->weights, width * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        unsigned threads = ctx->row_threads(n);
        deep_rows<<<blocks(n, threads), threads, 0, stream>>>(
            main ? ctx->pool + main->offset : nullptr, main ? main->width : 0,
            data, quotient, points, weights, out, n, b->common, width, read_ext(b->params[0]),
            read_ext(b->params[1]), read_ext(b->params[2]), read_ext(b->params[3]), b->additive != nullptr);
        CHECK(cudaGetLastError());
        if (root)
            return fri_commit(ctx, ctx->pool, n, root);
        return cudaMemcpyAsync(b->out, out, n * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    });
}

int zkhol_cuda_deep(ZkholContext* ctx, const ZkholDeep* b) {
    return run_deep(ctx, b, 0, nullptr);
}

__global__ void invert(Ext* x, U n) {
    U i = blockIdx.x * THREADS + threadIdx.x;
    if (i < n)
        x[i] = inverse(x[i]);
}

__global__ void fold(const Ext* x, Ext* out, U half, Ext gamma, U first, U step) {
    U i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= half)
        return;
    Ext a = x[i], b = x[i + half];
    Ext even = mul(add(a, b), (BB_P + 1) / 2);
    Ext odd = mul(sub(a, b), mul(first, power(step, i)));
    out[i] = add(even, mul(gamma, odd));
}

int zkhol_cuda_inverse(ZkholContext* ctx, const U* in, U* out, size_t n) {
    if (!n || n > (1u << 27))
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(n * 4));
        auto x = reinterpret_cast<Ext*>(ctx->pool);
        CHECK(cudaMemcpyAsync(x, in, n * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        invert<<<blocks(n), THREADS, 0, stream>>>(x, n);
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(out, x, n * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    });
}

int zkhol_cuda_fold(ZkholContext* ctx, const U* in, U* out, size_t n, const U* gamma, U first, U step) {
    if (n < 2 || n > (1u << 27) || (n & (n - 1)))
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(n * 4));
        auto x = reinterpret_cast<Ext*>(ctx->pool);
        CHECK(cudaMemcpyAsync(x, in, n * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        fold<<<blocks(n / 2), THREADS, 0, stream>>>(x, x, n / 2, read_ext(gamma), first, step);
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(out, x, n / 2 * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    });
}

// Each warp evaluates a 128-coefficient group. Lane i reads coefficients
// i, i+32, i+64 and i+96. Combine the upper halves first, then shuffle
// the partial sums by 16, 8, 4, 2 and 1. Every load is coalesced.
struct EvalPowers {
    Ext at[2][7];
};

// Generate z^0 through z^127 once per point. Store each coordinate
// separately so a warp can load consecutive powers for each dot product.
__global__ void evaluation_powers(U* table, EvalPowers powers) {
    U i = threadIdx.x;
    Ext p = ext(1);
#pragma unroll
    for (int k = 0; k < 7; ++k)
        if (i & (1u << k))
            p = mul(p, powers.at[blockIdx.x][k]);
    p.store(table + blockIdx.x * 4 * THREADS + i, THREADS);
}

// Base-field coefficients let us reduce four terms per coordinate at
// once. Each lane sums the same four positions as the recursive kernel.
__global__ void evaluate_base(const U* in, Ext* out, U n, U groups, const U* table, U jobs) {
    U job = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (job >= jobs)
        return;
    U lane = threadIdx.x % 32;
    U offset = (job % groups) * THREADS + lane;
    in += (job / groups) * n;
    table += blockIdx.y * 4 * THREADS + lane;
    Ext values{offset < n ? in[offset] : 0,
               offset + 32 < n ? in[offset + 32] : 0,
               offset + 64 < n ? in[offset + 64] : 0,
               offset + 96 < n ? in[offset + 96] : 0};
    U result[4];
#pragma unroll
    for (U k = 0; k < 4; ++k) {
        const U* p = table + k * THREADS;
        U sum = dot4(values, p[0], p[32], p[64], p[96]);
#pragma unroll
        for (int d = 16; d; d >>= 1)
            sum = add(sum, __shfl_down_sync(0xffffffff, sum, d));
        result[k] = sum;
    }
    if (!lane)
        out[job + blockIdx.y * jobs] = {result[0], result[1], result[2], result[3]};
}

template <class T>
__global__ void evaluate(const T* in, Ext* out, U n, U groups, EvalPowers powers, bool shared_input,
                         U jobs) {
    U job = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (job >= jobs)
        return;
    U lane = threadIdx.x % 32;
    U point = blockIdx.y;
    U dst = job + point * jobs;
    U col = (shared_input ? job : dst) / groups;
    U offset = (job % groups) * 128 + lane;
    T values[4];
#pragma unroll
    for (U j = 0; j < 4; ++j) {
        U i = offset + 32 * j;
        values[j] = i < n ? in[col * n + i] : T{};
    }
    Ext z64 = point ? powers.at[1][6] : powers.at[0][6];
    Ext z32 = point ? powers.at[1][5] : powers.at[0][5];
    Ext lo = add(values[0], mul(z64, values[2]));
    Ext hi = add(values[1], mul(z64, values[3]));
    Ext sum = add(lo, mul(z32, hi));
#pragma unroll
    for (int k = 4; k >= 0; --k) {
        Ext other{__shfl_down_sync(0xffffffff, sum.a, 1 << k),
                  __shfl_down_sync(0xffffffff, sum.b, 1 << k),
                  __shfl_down_sync(0xffffffff, sum.c, 1 << k),
                  __shfl_down_sync(0xffffffff, sum.d, 1 << k)};
        Ext z = point ? powers.at[1][k] : powers.at[0][k];
        sum = add(sum, mul(z, other));
    }
    if (!lane)
        out[dst] = sum;
}

static int evaluate_many(ZkholContext* ctx, const U* const* columns, size_t width, size_t n,
                         const U* points, size_t count, U* out, uint64_t id) {
    const auto* main = ctx->find_main(id);
    bool quotient = id && id == ctx->quotient_id;
    if (id && !main && id != ctx->aux_id && !(quotient && ctx->quotient_coeff_offset))
        return -1;
    const size_t offset = quotient ? ctx->quotient_coeff_offset : main ? main->offset : ctx->aux_offset;
    if (id && ((main ? main->rows : ctx->aux_rows) != 4 * n ||
               (quotient ? 12 : main ? main->width : ctx->aux_width) != width))
        return cudaErrorInvalidValue;
    const size_t rows = 4 * n;
    if (id && !quotient)
        n = main ? main->coeffs : ctx->aux_coeffs;
    static_assert(THREADS == 128, "seven reduction stages");
    if (n < THREADS || n > (1u << 27) || !width || width > UINT32_MAX / n || !count || count > 2)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        U groups = blocks(n);
        // Ping-pong the two reduction buffers below the trace matrices.
        // A resident first pass can borrow the unused reduction buffer
        // for its power table. For uploaded columns, place it after the input.
        const bool use_table = width * groups >= THREADS;
        const size_t power_words = use_table ? 4 * THREADS * count : 0;
        const size_t first_words = id ? width * 4 * groups * count : width * n + power_words;
        const size_t words = first_words + width * 4 * groups * count;
        if (id && words > offset)
            return cudaErrorInvalidValue;
        CHECK(ctx->reserve(words));
        const U* input = ctx->pool;
        if (id)
            input += quotient ? offset : offset + (width + 16) * rows;
        else
            CHECK(upload_columns(ctx, ctx->pool, columns, width, n, n));
        Ext z[2] = {read_ext(points), count == 2 ? read_ext(points + 4) : Ext{}};
        auto dst = reinterpret_cast<Ext*>(ctx->pool + first_words);
        auto tmp = reinterpret_cast<Ext*>(ctx->pool);
        U length = n;
        bool first = true;
        for (;;) {
            EvalPowers powers{};
            for (size_t j = 0; j < count; ++j) {
                for (auto& p : powers.at[j]) {
                    p = z[j];
                    z[j] = mul(z[j], z[j]);
                }
            }
            U jobs = width * groups;
            dim3 grid(blocks(jobs, THREADS / 32), count);
            if (first && use_table) {
                U* table = ctx->pool + first_words - power_words;
                evaluation_powers<<<count, THREADS, 0, stream>>>(table, powers);
                CHECK(cudaGetLastError());
                evaluate_base<<<grid, THREADS, 0, stream>>>(input, dst, length, groups, table, jobs);
            } else if (first) {
                evaluate<<<grid, THREADS, 0, stream>>>(input, dst, length, groups, powers, true, jobs);
            } else {
                evaluate<<<grid, THREADS, 0, stream>>>(tmp, dst, length, groups, powers, false, jobs);
            }
            CHECK(cudaGetLastError());
            if (groups == 1)
                break;
            first = false;
            length = groups;
            groups = blocks(length);
            Ext* swap = dst;
            dst = tmp;
            tmp = swap;
        }
        return cudaMemcpyAsync(out, dst, count * width * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    });
}

int zkhol_cuda_evaluate_many(ZkholContext* ctx, const U* const* columns, size_t width, size_t n,
                             const U* points, size_t count, U* out) {
    return evaluate_many(ctx, columns, width, n, points, count, out, 0);
}

int zkhol_cuda_quotient_evaluate(ZkholContext* ctx, uint64_t id, size_t n,
                                 const U* point, U* out) {
    if (!id || id != ctx->quotient_id || !ctx->quotient_coeff_offset)
        return -1;
    return evaluate_many(ctx, nullptr, 12, n, point, 1, out, id);
}

int zkhol_cuda_aux_evaluate(ZkholContext* ctx, uint64_t id, size_t width, size_t n,
                            const U* points, U* out) {
    if (!id)
        return cudaErrorInvalidValue;
    return evaluate_many(ctx, nullptr, width, n, points, 2, out, id);
}

int zkhol_cuda_evaluate(ZkholContext* ctx, const U* const* columns, size_t width, size_t n,
                        const U* point, U* out) {
    return zkhol_cuda_evaluate_many(ctx, columns, width, n, point, 1, out);
}

int zkhol_cuda_interpolate(ZkholContext* ctx, const U* in, size_t n, const U* const* inv, U inv_n,
                           const U* powers, U* const* out) {
    if (!n || n > (1u << 27) || (n & (n - 1)))
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(8 * n));
        U* data = ctx->pool;
        U* scratch = data + 4 * n;
        CHECK(cudaMemcpyAsync(scratch, in, n * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        return enqueue_interpolate(ctx, n, inv, inv_n, powers, out);
    });
}

// Storage for each FRI layer of m rows: m Ext4 values, then 2m digests.
// The geometric sum is less than 40*n words. Offsets use size_t even
// when the total workspace exceeds 4 GiB.
static U* fri_layer(ZkholContext* ctx, size_t n, size_t m) {
    return ctx->pool + 40 * (n - m);
}

static cudaError_t fri_commit(ZkholContext* ctx, U* layer, size_t m, U* root) {
    cudaStream_t stream = ctx->stream;
    unsigned threads = ctx->row_threads(m);
    U* nodes = layer + 4 * m;
    hash_rows<<<blocks(m, threads), threads, 0, stream>>>(nodes + 8 * m, layer, m, 4, true);
    CHECK(cudaGetLastError());
    CHECK(build_tree(ctx, nodes, m));
    return cudaMemcpyAsync(root, nodes + 8, 32, cudaMemcpyDeviceToHost, stream);
}

int zkhol_cuda_fri_begin(ZkholContext* ctx, size_t n, size_t extra, const U* in,
                         const ZkholDeep* deep, U* root) {
    if (n < 2 || n > (1u << 27) || (n & (n - 1)) || extra > UINT32_MAX)
        return cudaErrorInvalidValue;
    if (!root || (in == nullptr) == (deep == nullptr))
        return cudaErrorInvalidValue;
    if (deep)
        return deep->n == n ? run_deep(ctx, deep, extra, root) : cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(40 * n + extra));
        CHECK(cudaMemcpyAsync(ctx->pool, in, n * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        return fri_commit(ctx, ctx->pool, n, root);
    });
}

// The preceding layer stays intact for openings. Each host synchronization
// corresponds to a transcript challenge or the handoff to the CPU.
int zkhol_cuda_fri_step(ZkholContext* ctx, size_t n, size_t m, const U* gamma, U first, U step, U* root,
                        U* tail) {
    if (m < 2 || m > n || n > (1u << 27) || (m & (m - 1)) || (n & (n - 1)) ||
        40 * n > ctx->allocated / 4 || (!root == !tail))
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        auto src = reinterpret_cast<const Ext*>(fri_layer(ctx, n, m));
        U* next = fri_layer(ctx, n, m / 2);
        fold<<<blocks(m / 2), THREADS, 0, stream>>>(src, reinterpret_cast<Ext*>(next), m / 2,
                                                    read_ext(gamma), first, step);
        CHECK(cudaGetLastError());
        if (tail)
            return cudaMemcpyAsync(tail, next, m / 2 * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
        return fri_commit(ctx, next, m / 2, root);
    });
}

// Pack a pair of values and both authentication paths for each query.
// Each block handles one (layer, query) and copies one word per lane.
__global__ void gather_fri(const U* pool, size_t n, const U* queries, U* dst, U depth, U pitch) {
    U r = blockIdx.y;
    U m = n >> r;
    U pos = queries[blockIdx.x] & (m / 2 - 1);
    U levels = depth - r;
    const U* layer = pool + 40 * (n - m);
    const U* nodes = layer + 4 * m;
    // Sum of (1 + 2*(depth-k)) digests over the preceding rounds.
    dst += 8 * (blockIdx.x * pitch + r * (2 * depth + 2 - r));
    U t = threadIdx.x;
    if (t < 8)
        dst[t] = layer[4 * (pos + (t / 4) * (m / 2)) + t % 4];
    for (; t < 16 * levels; t += blockDim.x) {
        U k = t / 8;
        U idx = m + pos + (k >= levels ? m / 2 : 0);
        U sibling = (idx >> (k % levels)) ^ 1;
        dst[8 + t] = nodes[size_t(8) * sibling + t % 8];
    }
}

int zkhol_cuda_fri_open(ZkholContext* ctx, size_t n, unsigned rounds, unsigned count, const U* indices,
                        U* out) {
    if (n < 2 || n > (1u << 27) || (n & (n - 1)) || !count || count > 256 || !rounds || rounds > 27)
        return cudaErrorInvalidValue;
    unsigned depth = 0;
    for (size_t m = n; m > 1; m >>= 1)
        ++depth;
    if (rounds > depth)
        return cudaErrorInvalidValue;
    unsigned pitch = rounds * (2 * depth + 2 - rounds);
    size_t words = 8 * count * pitch;
    if (40 * n + count + words > ctx->allocated / 4)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        U* ids = ctx->pool + 40 * n;
        U* dst = ids + count;
        CHECK(cudaMemcpyAsync(ids, indices, count * 4, cudaMemcpyHostToDevice, stream));
        gather_fri<<<dim3(count, rounds), THREADS, 0, stream>>>(ctx->pool, n, ids, dst, depth, pitch);
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(out, dst, words * 4, cudaMemcpyDeviceToHost, stream);
    });
}

// Each block gathers one row and its siblings in the original query order.
__global__ void gather_aux(const U* matrix, U rows, U width, U depth, const U* indices, U* out) {
    U idx = indices[blockIdx.x];
    const U* nodes = matrix + size_t(width) * rows;
    out += blockIdx.x * (width + 8 * depth);
    for (U j = threadIdx.x; j < width; j += blockDim.x)
        out[j] = matrix[size_t(j) * rows + idx];
    for (U j = threadIdx.x; j < 8 * depth; j += blockDim.x) {
        U sibling = ((rows + idx) >> (j / 8)) ^ 1;
        out[width + j] = nodes[size_t(sibling) * 8 + j % 8];
    }
}

int zkhol_cuda_aux_open(ZkholContext* ctx, uint64_t id, size_t rows, size_t width, size_t count,
                        const U* indices, U* out) {
    const bool quotient = ctx->quotient_id == id;
    const auto* main = ctx->find_main(id);
    if (!id || (!quotient && !main && ctx->aux_id != id))
        return -1;
    const size_t offset = main ? main->offset : quotient ? ctx->quotient_offset : ctx->aux_offset;
    if ((main ? main->width : quotient ? 12 : ctx->aux_width) != width ||
        (main ? main->rows : ctx->aux_rows) != rows || !count || count > 256)
        return cudaErrorInvalidValue;
    unsigned depth = 0;
    for (size_t n = rows; n > 1; n >>= 1)
        ++depth;
    size_t words = count * (width + 8 * depth);
    if (words + count > offset)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        CHECK(ctx->reserve(words + count));
        CHECK(cudaMemcpyAsync(ctx->pool, indices, count * 4, cudaMemcpyHostToDevice, stream));
        gather_aux<<<count, THREADS, 0, stream>>>(ctx->pool + offset, rows, width, depth,
                                                  ctx->pool, ctx->pool + count);
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(out, ctx->pool + count, words * 4, cudaMemcpyDeviceToHost, stream);
    });
}
