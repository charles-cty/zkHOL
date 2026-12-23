#pragma once
#include <cuda_runtime.h>
#include "ext4.cuh"

using namespace zkhol;
struct Rows {
    U *data, *aux_data, *points;
    Ext* out;
    U n, stride, domain, blowup, last;
    Ext alpha, beta, claim, zeta, lambda;

    __device__ U main(size_t k, U i) const { return data[k * stride + i]; }
    __device__ Ext aux(size_t k, U i) const {
        auto p = aux_data + 4 * k * stride + i;
        return {p[0], p[stride], p[2 * stride], p[3 * stride]};
    }
    template <class G, class M, class D>
    __device__ void slot(size_t k, U i, G gate, M mult, D denom) const {
        Ext q = ext(0);
        if (!ext(gate).zero() && !ext(mult).zero())
            q = mul(mult, inverse(ext(denom)));
        q.store(aux_data + 4 * k * stride + i, stride);
    }
};
cudaError_t launch_rows(cudaStream_t, Rows, unsigned, unsigned, unsigned, unsigned, bool, unsigned);
