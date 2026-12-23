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

int zkhol_cuda_rows(ZkholContext* ctx, const ZkholRows* b) {
    const bool logup = b->trace != nullptr;
    const size_t n = b->n, stride = b->stride;
    if (!n || n > (1u << 27) || stride < n || stride > (1u << 28) || (logup && n != stride) ||
        b->main > 65536 || b->aux > 65536 || b->digests > b->aux || b->chip > 255 ||
        (!logup && (!b->points || !b->domain || b->domain > (1u << 27) || b->blowup > n)))
        return cudaErrorInvalidValue;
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
        CHECK(ctx->reserve(matrix + head));
        U* scratch = ctx->pool;
        Rows r{};
        r.data = ctx->pool + head;
        r.aux_data = r.data + b->main * stride;
        r.n = n;
        r.stride = stride;
        r.domain = b->domain;
        r.blowup = b->blowup;
        r.last = b->last;
        r.out = reinterpret_cast<Ext*>(scratch);
        r.alpha = read_ext(b->params[0]);
        r.beta = read_ext(b->params[1]);
        r.claim = read_ext(b->params[2]);
        r.zeta = read_ext(b->params[3]);
        r.lambda = read_ext(b->params[4]);
        CHECK(upload_columns(ctx, r.data, b->columns, b->main + (logup ? b->digests : b->aux), stride,
                             stride));
        if (!logup) {
            r.points = scratch + 4 * n;
            CHECK(cudaMemcpyAsync(r.points, b->points, n * 4, cudaMemcpyHostToDevice, stream));
        }
        CHECK(launch_rows(stream, r, b->chip, b->main, b->aux, b->digests, logup, ctx->row_threads(n)));
        if (!logup) {
            CHECK(cudaMemcpyAsync(b->out, r.out, n * sizeof(Ext), cudaMemcpyDeviceToHost, stream));
            ctx->trace_offset = head;
            ctx->trace_words = matrix;
            ctx->trace_id = stride == n ? b->trace_id : 0;
            return cudaSuccess;
        }
        sum_slots<<<blocks(n), THREADS, 0, stream>>>(r, b->digests / 4, b->aux / 4 - 1);
        CHECK(cudaGetLastError());
        CHECK(scan(stream, r.out, n, b->out));
        unpack<<<blocks(n), THREADS, 0, stream>>>(r.out, r.aux_data + (b->aux - 4) * n, n);
        CHECK(cudaGetLastError());
        return download(ctx, b->trace, r.aux_data + b->digests * n, b->aux - b->digests, n, n);
    });
}

__global__ void deep_rows(const U* data, const U* quotient, const U* points, const Ext* weights,
                          Ext* out, U n, U common, U width, Ext z, Ext gz, Ext sum, Ext next_sum) {
    U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    Ext trace = ext(0);
    for (U j = 0; j < common; ++j)
        trace = add(trace, mul(weights[j], data[j * n + i]));
    Ext full = trace;
    for (U j = common; j < width; ++j)
        full = add(full, mul(weights[j], quotient[(j - common) * n + i]));
    out[i] = add(mul(sub(full, sum), inverse(sub(points[i], z))),
                 mul(sub(trace, next_sum), inverse(sub(points[i], gz))));
}

int zkhol_cuda_deep(ZkholContext* ctx, const ZkholDeep* b) {
    size_t n = b->n, width = b->width;
    if (!n || n > (1u << 27) || !width || width > UINT32_MAX / n || b->common > width)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        const size_t scratch = (width - b->common + 5) * n + 4 * width;
        bool reuse = b->trace_id && ctx->trace_id == b->trace_id && ctx->trace_words == b->common * n &&
                     scratch <= ctx->trace_offset;
        const size_t skip = reuse ? b->common : 0;
        CHECK(ctx->reserve((width - skip + 5) * n + 4 * width));
        const U* data = ctx->pool + (reuse ? ctx->trace_offset : 0);
        const U* quotient = ctx->pool + (b->common - skip) * n;
        U* points = ctx->pool + (width - skip) * n;
        Ext* weights = reinterpret_cast<Ext*>(points + n);
        Ext* out = weights + width;
        CHECK(upload_columns(ctx, ctx->pool, b->columns + skip, width - skip, n, n));
        ctx->trace_reused += skip * n * sizeof(U);
        CHECK(cudaMemcpyAsync(points, b->points, n * 4, cudaMemcpyHostToDevice, stream));
        CHECK(cudaMemcpyAsync(weights, b->weights, width * sizeof(Ext), cudaMemcpyHostToDevice, stream));
        unsigned threads = ctx->row_threads(n);
        deep_rows<<<blocks(n, threads), threads, 0, stream>>>(
            data, quotient, points, weights, out, n, b->common, width, read_ext(b->params[0]),
            read_ext(b->params[1]), read_ext(b->params[2]), read_ext(b->params[3]));
        CHECK(cudaGetLastError());
        return cudaMemcpyAsync(b->out, out, n * sizeof(Ext), cudaMemcpyDeviceToHost, stream);
    });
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

// Every block reduces one 128-coefficient group. All lanes use the same
// seven powers in a pass. Compute them once per point on the host.
struct EvalPowers {
    Ext at[2][7];
};

template <class T>
__global__ void evaluate(const T* in, Ext* out, U n, U groups, EvalPowers powers, bool shared_input) {
    __shared__ Ext values[THREADS];
    U t = threadIdx.x;
    U point = blockIdx.y;
    U block = blockIdx.x + point * gridDim.x;
    U col = (shared_input ? blockIdx.x : block) / groups;
    U offset = (blockIdx.x % groups) * THREADS + t;
    values[t] = offset < n ? ext(in[col * n + offset]) : ext(0);
#pragma unroll
    for (U k = 0; k < 7; ++k) {
        __syncthreads();
        U step = 1u << k;
        if (t < THREADS / (2 * step)) {
            U i = 2 * step * t;
            Ext z = point ? powers.at[1][k] : powers.at[0][k];
            values[i] = add(values[i], mul(values[i + step], z));
        }
    }
    if (!t)
        out[block] = values[0];
}

int zkhol_cuda_evaluate_many(ZkholContext* ctx, const U* const* columns, size_t width, size_t n,
                             const U* points, size_t count, U* out) {
    static_assert(THREADS == 128, "seven reduction stages");
    if (n < THREADS || n > (1u << 27) || !width || width > UINT32_MAX / n || !count || count > 2)
        return cudaErrorInvalidValue;
    return submit(ctx, [&](cudaStream_t stream) {
        U groups = blocks(n);
        CHECK(ctx->reserve(width * (n + 4 * groups * count)));
        CHECK(upload_columns(ctx, ctx->pool, columns, width, n, n));
        Ext z[2] = {read_ext(points), count == 2 ? read_ext(points + 4) : Ext{}};
        auto dst = reinterpret_cast<Ext*>(ctx->pool + width * n);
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
            dim3 grid(width * groups, count);
            if (first)
                evaluate<<<grid, THREADS, 0, stream>>>(ctx->pool, dst, length, groups, powers, true);
            else
                evaluate<<<grid, THREADS, 0, stream>>>(tmp, dst, length, groups, powers, false);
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
        unpack<<<blocks(n), THREADS, 0, stream>>>(reinterpret_cast<Ext*>(scratch), data, n);
        CHECK(cudaGetLastError());
        CHECK(transform(stream, data, n, n, 4, scratch, inv, ctx->early[0]));
        scale_rows<<<blocks(4 * n), THREADS, 0, stream>>>(data, n, n, 4, inv_n, nullptr);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(scratch, powers, n * 4, cudaMemcpyHostToDevice, stream));
        scale_rows<<<blocks(4 * n), THREADS, 0, stream>>>(data, n, n, 4, 0, scratch);
        CHECK(cudaGetLastError());
        return download(ctx, out, data, 4, n, n);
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

int zkhol_cuda_fri_begin(ZkholContext* ctx, size_t n, size_t extra, const U* in, U* root) {
    if (n < 2 || n > (1u << 27) || (n & (n - 1)) || extra > UINT32_MAX)
        return cudaErrorInvalidValue;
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
