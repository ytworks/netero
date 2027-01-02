#pragma once
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace netero::cuda_native {

__device__ inline float ozWarpMaxAbs(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ inline int8_t ozSplitByte(float u, int8_t& q1, int8_t& q2) {
    int i0 = __float2int_rn(u * 256.f);
    float r1 = u - float(i0) * (1.f / 256.f);
    int i1 = __float2int_rn(r1 * 65536.f);
    float r2 = r1 - float(i1) * (1.f / 65536.f);
    int i2 = __float2int_rn(r2 * 16777216.f);
    if (i2 == 128) { i1 += 1; i2 = -128; }
    if (i1 == 128) { i0 += 1; i1 = -128; }
    q1 = int8_t(i1);
    q2 = int8_t(i2);
    return int8_t(i0);
}

// Pure-FP32 exact recombination of (s0*2^-16 + s1*2^-24 + s2*2^-32 + s3*2^-40) * 2^exp2.
// Splits s0 and m1 at 8-bit boundaries so every intermediate fits exactly in FP32 (0 FP64 ops).
// Uses IEEE bit-exact power-of-2 multiply for normal exponents (avoids slow ldexpf call).
__device__ inline float ozCombineF32(int32_t s0, int32_t s1, int32_t s2, int32_t s3, int exp2) {
    int32_t s0_hi = s0 >> 8;
    int32_t s0_lo = s0 - (s0_hi << 8);
    int32_t m1 = (s0_lo << 8) + s1;
    int32_t m1_hi = m1 >> 8;
    int32_t m1_lo = m1 - (m1_hi << 8);
    int32_t m2 = (m1_lo << 8) + s2;
    float v = float(s0_hi) * (1.f / 256.f)
            + (float(m1_hi) * (1.f / 65536.f)
            + (float(m2) * (1.f / 4294967296.f)
            + float(s3) * (1.f / 1099511627776.f)));
    if (exp2 >= -126 && exp2 <= 127)
        return v * __uint_as_float(uint32_t(exp2 + 127) << 23);
    return ldexpf(v, exp2);
}

// Transpose [rows, cols] -> [cols, rows] (used once at warmup for backward weight pre-quantization).
__global__ void transposeF32(const float* __restrict__ in, float* __restrict__ out, int rows, int cols) {
    __shared__ float tile[16][17];
    int x = blockIdx.x * 16 + threadIdx.x;
    int y = blockIdx.y * 16 + threadIdx.y;
    if (x < cols && y < rows) tile[threadIdx.y][threadIdx.x] = in[size_t(y) * cols + x];
    __syncthreads();
    int ox = blockIdx.y * 16 + threadIdx.x;
    int oy = blockIdx.x * 16 + threadIdx.y;
    if (ox < rows && oy < cols) out[size_t(oy) * rows + ox] = tile[threadIdx.x][threadIdx.y];
}

// Per-row 3-slice radix-256 INT8 decomposition into 3 contiguous slabs [3, rows, k].
// 1 block of 128 threads (4 warps) per row; caches up to 4 float4s/thread in registers
// so k <= 2048 reads input only once from global memory.
__global__ void quantize3Slabs(const float* __restrict__ in, int8_t* __restrict__ out,
                               int* __restrict__ exps, int rows, int k) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int k4 = k >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(in + size_t(r) * k);
    float4 cached[4];
    float mx = 0.f;
    if (k4 <= 512) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = tid + p * 128;
            if (i < k4) {
                float4 v = row4[i];
                cached[p] = v;
                mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
    } else {
        for (int i = tid; i < k4; i += 128) {
            float4 v = row4[i];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    mx = ozWarpMaxAbs(mx);
    __shared__ float sh[4];
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    float rowMax = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    int ex = 0;
    float scale = 0.5f;
    if (rowMax > 0.f && isfinite(rowMax)) {
        ex = ilogbf(rowMax) + 1;
        scale = ldexpf(1.f, -(ex + 1));
        if (rowMax * scale >= 126.f / 256.f) {
            ++ex;
            scale *= 0.5f;
        }
    } else if (!isfinite(rowMax)) {
        scale = 0.f;
    }
    if (tid == 0) exps[r] = ex;

    size_t slab = size_t(rows) * k4;
    char4* s0 = reinterpret_cast<char4*>(out) + size_t(r) * k4;
    char4* s1 = s0 + slab;
    char4* s2 = s1 + slab;
    if (k4 <= 512) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int i = tid + p * 128;
            if (i < k4) {
                float4 v = cached[p];
                char4 c0, c1, c2;
                c0.x = ozSplitByte(v.x * scale, c1.x, c2.x);
                c0.y = ozSplitByte(v.y * scale, c1.y, c2.y);
                c0.z = ozSplitByte(v.z * scale, c1.z, c2.z);
                c0.w = ozSplitByte(v.w * scale, c1.w, c2.w);
                s0[i] = c0; s1[i] = c1; s2[i] = c2;
            }
        }
    } else {
        for (int i = tid; i < k4; i += 128) {
            float4 v = row4[i];
            char4 c0, c1, c2;
            c0.x = ozSplitByte(v.x * scale, c1.x, c2.x);
            c0.y = ozSplitByte(v.y * scale, c1.y, c2.y);
            c0.z = ozSplitByte(v.z * scale, c1.z, c2.z);
            c0.w = ozSplitByte(v.w * scale, c1.w, c2.w);
            s0[i] = c0; s1[i] = c1; s2[i] = c2;
        }
    }
}

// Recombine [3*m, 3*n] INT32 Gram blocks into [m, n] FP32 with optional fused bias, alpha, add.
template<bool HasBias, bool Add>
__global__ void combine3Mx3N(const int32_t* __restrict__ buf, const int* __restrict__ exX,
                             const int* __restrict__ exW, const float* __restrict__ bias,
                             float* __restrict__ out, float alpha, int m, int n) {
    int n4 = n >> 2;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = size_t(m) * n4;
    if (idx >= total4) return;
    int r = int(idx / n4), c4 = int(idx - size_t(r) * n4);
    int exx = exX[r] + 2;
    int4 ew = reinterpret_cast<const int4*>(exW)[c4];
    const int4* r0 = reinterpret_cast<const int4*>(buf + size_t(r) * 3 * n);
    const int4* r1 = reinterpret_cast<const int4*>(buf + size_t(m + r) * 3 * n);
    const int4* r2 = reinterpret_cast<const int4*>(buf + size_t(2 * m + r) * 3 * n);
    int4 a00 = r0[c4], a01 = r0[n4 + c4], a02 = r0[2 * n4 + c4];
    int4 a10 = r1[c4], a11 = r1[n4 + c4], a12 = r1[2 * n4 + c4];
    int4 a20 = r2[c4], a21 = r2[n4 + c4];
    float4 y;
    y.x = ozCombineF32(a00.x, a01.x + a10.x, a02.x + a11.x + a20.x, a12.x + a21.x, exx + ew.x);
    y.y = ozCombineF32(a00.y, a01.y + a10.y, a02.y + a11.y + a20.y, a12.y + a21.y, exx + ew.y);
    y.z = ozCombineF32(a00.z, a01.z + a10.z, a02.z + a11.z + a20.z, a12.z + a21.z, exx + ew.z);
    y.w = ozCombineF32(a00.w, a01.w + a10.w, a02.w + a11.w + a20.w, a12.w + a21.w, exx + ew.w);
    if (alpha != 1.f) { y.x *= alpha; y.y *= alpha; y.z *= alpha; y.w *= alpha; }
    if constexpr (HasBias) {
        float4 bv = reinterpret_cast<const float4*>(bias)[c4];
        y.x += bv.x; y.y += bv.y; y.z += bv.z; y.w += bv.w;
    }
    if constexpr (Add) {
        float4 prev = reinterpret_cast<const float4*>(out)[idx];
        y.x += prev.x; y.y += prev.y; y.z += prev.z; y.w += prev.w;
    }
    reinterpret_cast<float4*>(out)[idx] = y;
}

struct OzakiWeight {
    int8_t* w3 = nullptr;
    int* exW = nullptr;
    OzakiWeight() = default;
    OzakiWeight(const OzakiWeight&) = delete;
    OzakiWeight& operator=(const OzakiWeight&) = delete;
    ~OzakiWeight() {
        if (w3) cudaFree(w3);
        if (exW) cudaFree(exW);
    }
    bool build(const float* srcW, bool transpose, int outN, int k, cudaStream_t stream) {
        size_t wBytes = size_t(3) * outN * k;
        if (cudaMalloc(&w3, wBytes) != cudaSuccess) { cudaGetLastError(); return false; }
        if (cudaMalloc(&exW, size_t(outN) * sizeof(int)) != cudaSuccess) {
            cudaGetLastError(); cudaFree(w3); w3 = nullptr; return false;
        }
        if (transpose) {
            float* tmp = nullptr;
            if (cudaMalloc(&tmp, size_t(outN) * k * sizeof(float)) != cudaSuccess) {
                cudaGetLastError(); cudaFree(w3); cudaFree(exW); w3 = nullptr; exW = nullptr; return false;
            }
            dim3 grid((outN + 15) / 16, (k + 15) / 16);
            transposeF32<<<grid, dim3(16, 16), 0, stream>>>(srcW, tmp, k, outN);
            quantize3Slabs<<<outN, 128, 0, stream>>>(tmp, w3, exW, outN, k);
            cudaStreamSynchronize(stream);
            cudaFree(tmp);
        } else {
            quantize3Slabs<<<outN, 128, 0, stream>>>(srcW, w3, exW, outN, k);
        }
        return cudaPeekAtLastError() == cudaSuccess;
    }
};

struct OzakiScratch {
    int8_t* x3 = nullptr;
    int* exX = nullptr;
    int32_t* pBuf = nullptr;
    size_t xCap = 0, exCap = 0, pCap = 0;
    OzakiScratch() = default;
    OzakiScratch(const OzakiScratch&) = delete;
    OzakiScratch& operator=(const OzakiScratch&) = delete;
    ~OzakiScratch() {
        if (x3) cudaFree(x3);
        if (exX) cudaFree(exX);
        if (pBuf) cudaFree(pBuf);
    }
    bool ensure(int m, int n, int k) {
        size_t needX = size_t(3) * m * k;
        size_t needEx = size_t(m);
        size_t needP = size_t(9) * m * n;
        if (needX > xCap) {
            int8_t* next = nullptr;
            if (cudaMalloc(&next, needX) != cudaSuccess) { cudaGetLastError(); return false; }
            if (x3) cudaFree(x3);
            x3 = next; xCap = needX;
        }
        if (needEx > exCap) {
            int* next = nullptr;
            if (cudaMalloc(&next, needEx * sizeof(int)) != cudaSuccess) { cudaGetLastError(); return false; }
            if (exX) cudaFree(exX);
            exX = next; exCap = needEx;
        }
        if (needP > pCap) {
            int32_t* next = nullptr;
            if (cudaMalloc(&next, needP * sizeof(int32_t)) != cudaSuccess) { cudaGetLastError(); return false; }
            if (pBuf) cudaFree(pBuf);
            pBuf = next; pCap = needP;
        }
        return true;
    }
};

struct OzakiPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t lw{}, lx{}, ly{};
    cublasLtMatmulAlgo_t algo{};
    const OzakiWeight* weight = nullptr;
    const float* bias = nullptr;
    int m = 0, n = 0, k = 0;
    ~OzakiPlan() {
        if (lw) cublasLtMatrixLayoutDestroy(lw);
        if (lx) cublasLtMatrixLayoutDestroy(lx);
        if (ly) cublasLtMatrixLayoutDestroy(ly);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    bool create(int m_, int n_, int k_, const OzakiWeight* w_, const float* bias_) {
        m = m_; n = n_; k = k_; weight = w_; bias = bias_;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t t = CUBLAS_OP_T;
        if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lw, CUDA_R_8I, k, 3 * n, k) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&lx, CUDA_R_8I, k, 3 * m, k) != CUBLAS_STATUS_SUCCESS) return false;
        if (cublasLtMatrixLayoutCreate(&ly, CUDA_R_32I, 3 * n, 3 * m, 3 * n) != CUBLAS_STATUS_SUCCESS) return false;
        return true;
    }
    cublasStatus_t runGemm(cublasLtHandle_t h, const OzakiScratch& sc, const cublasLtMatmulAlgo_t& a,
                           void* ws, size_t wsBytes, cudaStream_t stream) const {
        int32_t iAlpha = 1, iBeta = 0;
        return cublasLtMatmul(h, op, &iAlpha, weight->w3, lw, sc.x3, lx, &iBeta,
                              sc.pBuf, ly, sc.pBuf, ly, &a, ws, wsBytes, stream);
    }
    void run(cublasLtHandle_t h, const float* input, float* dest, float alpha, bool add,
             const OzakiScratch& sc, void* ws, size_t wsBytes, cudaStream_t stream) const {
        quantize3Slabs<<<m, 128, 0, stream>>>(input, sc.x3, sc.exX, m, k);
        auto st = runGemm(h, sc, algo, ws, wsBytes, stream);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLASLt Ozaki INT8 failure " + std::to_string(int(st)));
        int blocks = int((size_t(m) * (n >> 2) + 255) / 256);
        if (bias) {
            if (add) combine3Mx3N<true, true><<<blocks, 256, 0, stream>>>(sc.pBuf, sc.exX, weight->exW, bias, dest, alpha, m, n);
            else combine3Mx3N<true, false><<<blocks, 256, 0, stream>>>(sc.pBuf, sc.exX, weight->exW, bias, dest, alpha, m, n);
        } else {
            if (add) combine3Mx3N<false, true><<<blocks, 256, 0, stream>>>(sc.pBuf, sc.exX, weight->exW, nullptr, dest, alpha, m, n);
            else combine3Mx3N<false, false><<<blocks, 256, 0, stream>>>(sc.pBuf, sc.exX, weight->exW, nullptr, dest, alpha, m, n);
        }
    }
};

inline bool ozakiEligible(int m, int n, int k) {
    return (m & 3) == 0 && (n & 3) == 0 && (k & 15) == 0 &&
           k >= 256 && k <= 16384 &&
           size_t(m) * size_t(n) * size_t(k) >= 32000000ull;
}

}
