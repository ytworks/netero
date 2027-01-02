#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace netero::cuda_native {

// Device-predicated strict-IEEE FP32 NN GEMM kernels for SM120:
//   C[M, N] = X[M, K] * Wt[K, N] (+ bias[N])
// Both X and Wt are row-major (Wt is pre-transposed W^T for forward, or raw W
// for backward). Every CTA checks `bm >= min(M, *activeM)` at entry so a flat,
// conditional-free CUDA Graph skips inactive/padding edge rows with zero host
// syncs and zero conditional-graph dispatch overhead.

template<int STAGES>
__global__ void __launch_bounds__(128, 3)
sgemm128x64_nn(const float* __restrict__ X, const float* __restrict__ Wt,
               float* __restrict__ C, const float* __restrict__ bias,
               int M, int N, int K, int splitK,
               const int* __restrict__ activeM, int tuneM) {
    int mLimit = activeM ? min(M, *activeM) : tuneM;
    int gridN = N >> 7;
    int gridM = (M + 63) >> 6;
    int lin = blockIdx.x;
    constexpr int SW = 4;
    int superN = gridN * SW;
    int grp = lin / superN;
    int rem = lin - grp * superN;
    int curSw = min(SW, gridM - grp * SW);
    int bnTile = rem / curSw;
    int bmTile = grp * SW + (rem - bnTile * curSw);

    int bm = bmTile * 64;
    if (bm >= mLimit) return;
    int bn = bnTile * 128;
    int sk = blockIdx.z;

    int kTotal = K >> 3;
    int kBeg = (sk * kTotal / splitK) * 8;
    int kEnd = ((sk + 1) * kTotal / splitK) * 8;
    int nTiles = (kEnd - kBeg) >> 3;
    if (nTiles <= 0) return;

    __shared__ __align__(16) float sA[STAGES][8][128];
    __shared__ __align__(16) float sB[STAGES][8][68];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warpN = (warp & 1) * 64;
    int warpM = (warp >> 1) * 32;
    int tx = lane & 7;
    int ty = lane >> 3;
    int aOff0 = warpN + tx * 4;
    int aOff1 = warpN + 32 + tx * 4;
    int bOff0 = warpM + ty * 4;
    int bOff1 = warpM + 16 + ty * 4;

    int aRow0 = tid >> 5;
    int aCol  = (tid & 31) * 4;
    int bRow  = tid >> 1;
    int bCol  = (tid & 1) * 4;
    int grB   = bm + bRow;
    bool bValid = grB < mLimit;

    auto issueA = [&](int st, int kBase) {
        uint32_t dstA0 = __cvta_generic_to_shared(&sA[st][aRow0][aCol]);
        uint32_t dstA1 = __cvta_generic_to_shared(&sA[st][aRow0 + 4][aCol]);
        const float* srcA0 = Wt + size_t(kBase + aRow0) * N + bn + aCol;
        const float* srcA1 = Wt + size_t(kBase + aRow0 + 4) * N + bn + aCol;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstA0), "l"(srcA0));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstA1), "l"(srcA1));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto loadB = [&](int kBase) -> float4 {
        return bValid ? *reinterpret_cast<const float4*>(X + size_t(grB) * K + kBase + bCol)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto storeB = [&](int st, float4 bx) {
        sB[st][bCol + 0][bRow] = bx.x;
        sB[st][bCol + 1][bRow] = bx.y;
        sB[st][bCol + 2][bRow] = bx.z;
        sB[st][bCol + 3][bRow] = bx.w;
    };

    constexpr int PIPE = STAGES - 1;
    int preload = min(PIPE, nTiles);
    for (int p = 0; p < preload; ++p) {
        issueA(p, kBeg + p * 8);
        storeB(p, loadB(kBeg + p * 8));
    }

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

    if (preload == 1) asm volatile("cp.async.wait_group 0;\n" ::);
    else if (preload == 2) asm volatile("cp.async.wait_group 1;\n" ::);
    else asm volatile("cp.async.wait_group 2;\n" ::);
    __syncthreads();

    float4 aReg0[2], aReg1[2], bReg0[2], bReg1[2];
    aReg0[0] = *reinterpret_cast<const float4*>(&sA[0][0][aOff0]);
    aReg1[0] = *reinterpret_cast<const float4*>(&sA[0][0][aOff1]);
    bReg0[0] = *reinterpret_cast<const float4*>(&sB[0][0][bOff0]);
    bReg1[0] = *reinterpret_cast<const float4*>(&sB[0][0][bOff1]);

    for (int t = 0; t < nTiles; ++t) {
        int st = t % STAGES;
        int nextK = t + PIPE;
        int nextSt = nextK % STAGES;
        float4 nextBx = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nextK < nTiles) {
            issueA(nextSt, kBeg + nextK * 8);
            nextBx = loadB(kBeg + nextK * 8);
        }

        #pragma unroll
        for (int z = 0; z < 8; ++z) {
            int cur = z & 1, nxt = cur ^ 1;
            if (z < 7) {
                aReg0[nxt] = *reinterpret_cast<const float4*>(&sA[st][z + 1][aOff0]);
                aReg1[nxt] = *reinterpret_cast<const float4*>(&sA[st][z + 1][aOff1]);
                bReg0[nxt] = *reinterpret_cast<const float4*>(&sB[st][z + 1][bOff0]);
                bReg1[nxt] = *reinterpret_cast<const float4*>(&sB[st][z + 1][bOff1]);
            }
            float bs[8] = {bReg0[cur].x, bReg0[cur].y, bReg0[cur].z, bReg0[cur].w,
                           bReg1[cur].x, bReg1[cur].y, bReg1[cur].z, bReg1[cur].w};
            float4 a0 = aReg0[cur], a1 = aReg1[cur];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] += bs[i] * a0.x; acc[i][1] += bs[i] * a0.y;
                acc[i][2] += bs[i] * a0.z; acc[i][3] += bs[i] * a0.w;
                acc[i][4] += bs[i] * a1.x; acc[i][5] += bs[i] * a1.y;
                acc[i][6] += bs[i] * a1.z; acc[i][7] += bs[i] * a1.w;
            }
        }
        if (nextK < nTiles) storeB(nextSt, nextBx);
        if (t + 1 < nTiles) {
            int rem = min(PIPE, nTiles - 1 - t);
            if (rem == 1) asm volatile("cp.async.wait_group 0;\n" ::);
            else if (rem == 2) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 2;\n" ::);
            __syncthreads();
            int st1 = (t + 1) % STAGES;
            aReg0[0] = *reinterpret_cast<const float4*>(&sA[st1][0][aOff0]);
            aReg1[0] = *reinterpret_cast<const float4*>(&sA[st1][0][aOff1]);
            bReg0[0] = *reinterpret_cast<const float4*>(&sB[st1][0][bOff0]);
            bReg1[0] = *reinterpret_cast<const float4*>(&sB[st1][0][bOff1]);
        }
    }

    float4 bv0 = make_float4(0.f, 0.f, 0.f, 0.f), bv1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (bias && splitK == 1) {
        bv0 = *reinterpret_cast<const float4*>(bias + bn + aOff0);
        bv1 = *reinterpret_cast<const float4*>(bias + bn + aOff1);
    }
    float* dstBase = (splitK > 1) ? (C + size_t(sk) * M * N) : C;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gr = bm + (i < 4 ? (bOff0 + i) : (bOff1 + (i - 4)));
        if (gr < mLimit) {
            float4 o0 = make_float4(acc[i][0]+bv0.x, acc[i][1]+bv0.y, acc[i][2]+bv0.z, acc[i][3]+bv0.w);
            float4 o1 = make_float4(acc[i][4]+bv1.x, acc[i][5]+bv1.y, acc[i][6]+bv1.z, acc[i][7]+bv1.w);
            *reinterpret_cast<float4*>(dstBase + size_t(gr) * N + bn + aOff0) = o0;
            *reinterpret_cast<float4*>(dstBase + size_t(gr) * N + bn + aOff1) = o1;
        }
    }
}

template<int STAGES>
__global__ void __launch_bounds__(128, 4)
sgemm128x32_nn(const float* __restrict__ X, const float* __restrict__ Wt,
               float* __restrict__ C, const float* __restrict__ bias,
               int M, int N, int K, int splitK,
               const int* __restrict__ activeM, int tuneM) {
    int mLimit = activeM ? min(M, *activeM) : tuneM;
    int gridN = N >> 7;
    int gridM = (M + 31) >> 5;
    int lin = blockIdx.x;
    constexpr int SW = 4;
    int superN = gridN * SW;
    int grp = lin / superN;
    int rem = lin - grp * superN;
    int curSw = min(SW, gridM - grp * SW);
    int bnTile = rem / curSw;
    int bmTile = grp * SW + (rem - bnTile * curSw);

    int bm = bmTile * 32;
    if (bm >= mLimit) return;
    int bn = bnTile * 128;
    int sk = blockIdx.z;

    int kTotal = K >> 3;
    int kBeg = (sk * kTotal / splitK) * 8;
    int kEnd = ((sk + 1) * kTotal / splitK) * 8;
    int nTiles = (kEnd - kBeg) >> 3;
    if (nTiles <= 0) return;

    __shared__ __align__(16) float sA[STAGES][8][128];
    __shared__ __align__(16) float sB[STAGES][8][36];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int warpN = (warp & 1) * 64;
    int warpM = (warp >> 1) * 16;
    int tx = lane & 7;
    int ty = lane >> 3;
    int aOff0 = warpN + tx * 4;
    int aOff1 = warpN + 32 + tx * 4;
    int bOff0 = warpM + ty * 4;

    int aRow0 = tid >> 5;
    int aCol  = (tid & 31) * 4;
    int bRow  = tid >> 1;
    int bCol  = (tid & 1) * 4;
    int grB   = bm + bRow;
    bool bDo  = (tid < 64);
    bool bValid = bDo && (grB < mLimit);

    auto issueA = [&](int st, int kBase) {
        uint32_t dstA0 = __cvta_generic_to_shared(&sA[st][aRow0][aCol]);
        uint32_t dstA1 = __cvta_generic_to_shared(&sA[st][aRow0 + 4][aCol]);
        const float* srcA0 = Wt + size_t(kBase + aRow0) * N + bn + aCol;
        const float* srcA1 = Wt + size_t(kBase + aRow0 + 4) * N + bn + aCol;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstA0), "l"(srcA0));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstA1), "l"(srcA1));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto loadB = [&](int kBase) -> float4 {
        return bValid ? *reinterpret_cast<const float4*>(X + size_t(grB) * K + kBase + bCol)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto storeB = [&](int st, float4 bx) {
        if (bDo) {
            sB[st][bCol + 0][bRow] = bx.x;
            sB[st][bCol + 1][bRow] = bx.y;
            sB[st][bCol + 2][bRow] = bx.z;
            sB[st][bCol + 3][bRow] = bx.w;
        }
    };

    constexpr int PIPE = STAGES - 1;
    int preload = min(PIPE, nTiles);
    for (int p = 0; p < preload; ++p) {
        issueA(p, kBeg + p * 8);
        storeB(p, loadB(kBeg + p * 8));
    }

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

    if (preload == 1) asm volatile("cp.async.wait_group 0;\n" ::);
    else if (preload == 2) asm volatile("cp.async.wait_group 1;\n" ::);
    else asm volatile("cp.async.wait_group 2;\n" ::);
    __syncthreads();

    float4 aReg0[2], aReg1[2], bReg0[2];
    aReg0[0] = *reinterpret_cast<const float4*>(&sA[0][0][aOff0]);
    aReg1[0] = *reinterpret_cast<const float4*>(&sA[0][0][aOff1]);
    bReg0[0] = *reinterpret_cast<const float4*>(&sB[0][0][bOff0]);

    for (int t = 0; t < nTiles; ++t) {
        int st = t % STAGES;
        int nextK = t + PIPE;
        int nextSt = nextK % STAGES;
        float4 nextBx = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nextK < nTiles) {
            issueA(nextSt, kBeg + nextK * 8);
            nextBx = loadB(kBeg + nextK * 8);
        }

        #pragma unroll
        for (int z = 0; z < 8; ++z) {
            int cur = z & 1, nxt = cur ^ 1;
            if (z < 7) {
                aReg0[nxt] = *reinterpret_cast<const float4*>(&sA[st][z + 1][aOff0]);
                aReg1[nxt] = *reinterpret_cast<const float4*>(&sA[st][z + 1][aOff1]);
                bReg0[nxt] = *reinterpret_cast<const float4*>(&sB[st][z + 1][bOff0]);
            }
            float bs[4] = {bReg0[cur].x, bReg0[cur].y, bReg0[cur].z, bReg0[cur].w};
            float4 a0 = aReg0[cur], a1 = aReg1[cur];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0] += bs[i] * a0.x; acc[i][1] += bs[i] * a0.y;
                acc[i][2] += bs[i] * a0.z; acc[i][3] += bs[i] * a0.w;
                acc[i][4] += bs[i] * a1.x; acc[i][5] += bs[i] * a1.y;
                acc[i][6] += bs[i] * a1.z; acc[i][7] += bs[i] * a1.w;
            }
        }
        if (nextK < nTiles) storeB(nextSt, nextBx);
        if (t + 1 < nTiles) {
            int rem = min(PIPE, nTiles - 1 - t);
            if (rem == 1) asm volatile("cp.async.wait_group 0;\n" ::);
            else if (rem == 2) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 2;\n" ::);
            __syncthreads();
            int st1 = (t + 1) % STAGES;
            aReg0[0] = *reinterpret_cast<const float4*>(&sA[st1][0][aOff0]);
            aReg1[0] = *reinterpret_cast<const float4*>(&sA[st1][0][aOff1]);
            bReg0[0] = *reinterpret_cast<const float4*>(&sB[st1][0][bOff0]);
        }
    }

    float4 bv0 = make_float4(0.f, 0.f, 0.f, 0.f), bv1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (bias && splitK == 1) {
        bv0 = *reinterpret_cast<const float4*>(bias + bn + aOff0);
        bv1 = *reinterpret_cast<const float4*>(bias + bn + aOff1);
    }
    float* dstBase = (splitK > 1) ? (C + size_t(sk) * M * N) : C;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int gr = bm + bOff0 + i;
        if (gr < mLimit) {
            float4 o0 = make_float4(acc[i][0]+bv0.x, acc[i][1]+bv0.y, acc[i][2]+bv0.z, acc[i][3]+bv0.w);
            float4 o1 = make_float4(acc[i][4]+bv1.x, acc[i][5]+bv1.y, acc[i][6]+bv1.z, acc[i][7]+bv1.w);
            *reinterpret_cast<float4*>(dstBase + size_t(gr) * N + bn + aOff0) = o0;
            *reinterpret_cast<float4*>(dstBase + size_t(gr) * N + bn + aOff1) = o1;
        }
    }
}

template<int STAGES>
__global__ void __launch_bounds__(128, 4)
sgemm64x64_nn(const float* __restrict__ X, const float* __restrict__ Wt,
              float* __restrict__ C, const float* __restrict__ bias,
              int M, int N, int K, int splitK,
              const int* __restrict__ activeM, int tuneM) {
    int mLimit = activeM ? min(M, *activeM) : tuneM;
    int gridN = N >> 6;
    int gridM = (M + 63) >> 6;
    int lin = blockIdx.x;
    constexpr int SW = 4;
    int superN = gridN * SW;
    int grp = lin / superN;
    int rem = lin - grp * superN;
    int curSw = min(SW, gridM - grp * SW);
    int bnTile = rem / curSw;
    int bmTile = grp * SW + (rem - bnTile * curSw);

    int bm = bmTile * 64;
    if (bm >= mLimit) return;
    int bn = bnTile * 64;
    int sk = blockIdx.z;

    int kTotal = K >> 3;
    int kBeg = (sk * kTotal / splitK) * 8;
    int kEnd = ((sk + 1) * kTotal / splitK) * 8;
    int nTiles = (kEnd - kBeg) >> 3;
    if (nTiles <= 0) return;

    // sA: [STAGES][8][64] (2048 B), sB: [STAGES][8][68] (2176 B) -> 4224 B/stage -> 16896 B for STAGES=4
    __shared__ __align__(16) float sA[STAGES][8][64];
    __shared__ __align__(16) float sB[STAGES][8][68];

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    // 2x2 warps: warpN = (warp & 1) * 32, warpM = (warp >> 1) * 32
    // Inside warp: 8x4 threads: tx = lane & 7 (1x float4 = 4 cols), ty = lane >> 3 (2x float4 = 8 rows)
    int warpN = (warp & 1) * 32;
    int warpM = (warp >> 1) * 32;
    int tx = lane & 7;
    int ty = lane >> 3;
    int aOff0 = warpN + tx * 4;
    int bOff0 = warpM + ty * 4;
    int bOff1 = warpM + 16 + ty * 4;

    // A [8 x 64] = 128 float4s: 1 float4 per thread!
    int aRow = tid >> 4;           // 0..7
    int aCol = (tid & 15) * 4;     // 0..60
    // B [64 x 8] = 128 float4s: 1 float4 per thread!
    int bRow = tid >> 1;           // 0..63
    int bCol = (tid & 1) * 4;      // 0 or 4
    int grB  = bm + bRow;
    bool bValid = grB < mLimit;

    auto issueA = [&](int st, int kBase) {
        uint32_t dstA = __cvta_generic_to_shared(&sA[st][aRow][aCol]);
        const float* srcA = Wt + size_t(kBase + aRow) * N + bn + aCol;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstA), "l"(srcA));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    auto loadB = [&](int kBase) -> float4 {
        return bValid ? *reinterpret_cast<const float4*>(X + size_t(grB) * K + kBase + bCol)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    auto storeB = [&](int st, float4 bx) {
        sB[st][bCol + 0][bRow] = bx.x;
        sB[st][bCol + 1][bRow] = bx.y;
        sB[st][bCol + 2][bRow] = bx.z;
        sB[st][bCol + 3][bRow] = bx.w;
    };

    constexpr int PIPE = STAGES - 1;
    int preload = min(PIPE, nTiles);
    for (int p = 0; p < preload; ++p) {
        issueA(p, kBeg + p * 8);
        storeB(p, loadB(kBeg + p * 8));
    }

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

    if (preload == 1) asm volatile("cp.async.wait_group 0;\n" ::);
    else if (preload == 2) asm volatile("cp.async.wait_group 1;\n" ::);
    else asm volatile("cp.async.wait_group 2;\n" ::);
    __syncthreads();

    float4 aReg[2], bReg0[2], bReg1[2];
    aReg[0] = *reinterpret_cast<const float4*>(&sA[0][0][aOff0]);
    bReg0[0] = *reinterpret_cast<const float4*>(&sB[0][0][bOff0]);
    bReg1[0] = *reinterpret_cast<const float4*>(&sB[0][0][bOff1]);

    for (int t = 0; t < nTiles; ++t) {
        int st = t % STAGES;
        int nextK = t + PIPE;
        int nextSt = nextK % STAGES;
        float4 nextBx = make_float4(0.f, 0.f, 0.f, 0.f);
        if (nextK < nTiles) {
            issueA(nextSt, kBeg + nextK * 8);
            nextBx = loadB(kBeg + nextK * 8);
        }

        #pragma unroll
        for (int z = 0; z < 8; ++z) {
            int cur = z & 1, nxt = cur ^ 1;
            if (z < 7) {
                aReg[nxt] = *reinterpret_cast<const float4*>(&sA[st][z + 1][aOff0]);
                bReg0[nxt] = *reinterpret_cast<const float4*>(&sB[st][z + 1][bOff0]);
                bReg1[nxt] = *reinterpret_cast<const float4*>(&sB[st][z + 1][bOff1]);
            }
            float bs[8] = {bReg0[cur].x, bReg0[cur].y, bReg0[cur].z, bReg0[cur].w,
                           bReg1[cur].x, bReg1[cur].y, bReg1[cur].z, bReg1[cur].w};
            float4 a0 = aReg[cur];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] += bs[i] * a0.x; acc[i][1] += bs[i] * a0.y;
                acc[i][2] += bs[i] * a0.z; acc[i][3] += bs[i] * a0.w;
            }
        }
        if (nextK < nTiles) storeB(nextSt, nextBx);
        if (t + 1 < nTiles) {
            int rem = min(PIPE, nTiles - 1 - t);
            if (rem == 1) asm volatile("cp.async.wait_group 0;\n" ::);
            else if (rem == 2) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 2;\n" ::);
            __syncthreads();
            int st1 = (t + 1) % STAGES;
            aReg[0] = *reinterpret_cast<const float4*>(&sA[st1][0][aOff0]);
            bReg0[0] = *reinterpret_cast<const float4*>(&sB[st1][0][bOff0]);
            bReg1[0] = *reinterpret_cast<const float4*>(&sB[st1][0][bOff1]);
        }
    }

    float4 bv0 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (bias && splitK == 1) bv0 = *reinterpret_cast<const float4*>(bias + bn + aOff0);
    float* dstBase = (splitK > 1) ? (C + size_t(sk) * M * N) : C;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gr = bm + (i < 4 ? (bOff0 + i) : (bOff1 + (i - 4)));
        if (gr < mLimit) {
            float4 o0 = make_float4(acc[i][0]+bv0.x, acc[i][1]+bv0.y, acc[i][2]+bv0.z, acc[i][3]+bv0.w);
            *reinterpret_cast<float4*>(dstBase + size_t(gr) * N + bn + aOff0) = o0;
        }
    }
}

template<int SK>
__global__ void reduceSplitKPred(const float* __restrict__ partial, float* __restrict__ out,
                                 const float* __restrict__ bias, int M, int N,
                                 const int* __restrict__ activeM, int tuneM) {
    int mLimit = activeM ? min(M, *activeM) : tuneM;
    int n4 = N >> 2;
    size_t total4 = size_t(mLimit) * n4;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    size_t plane = size_t(M) * n4;
    const float4* p4 = reinterpret_cast<const float4*>(partial);
    float4 sum = p4[idx];
    #pragma unroll
    for (int s = 1; s < SK; ++s) {
        float4 v = p4[size_t(s) * plane + idx];
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    if (bias) {
        int c4 = int(idx % n4);
        float4 bv = reinterpret_cast<const float4*>(bias)[c4];
        sum.x += bv.x; sum.y += bv.y; sum.z += bv.z; sum.w += bv.w;
    }
    reinterpret_cast<float4*>(out)[idx] = sum;
}

// tileKind: 0 = 128x64, 1 = 128x32, 2 = 64x64
inline void launchPredSgemm(const float* input, const float* wt, float* dest,
                            const float* bias, void* ws, int m, int n, int k,
                            int splitK, int tileKind, const int* activeM, int tuneM,
                            cudaStream_t stream) {
    float* outBuf = (splitK > 1) ? static_cast<float*>(ws) : dest;
    if (tileKind == 1) {
        dim3 grid((n >> 7) * ((m + 31) >> 5), 1, splitK);
        sgemm128x32_nn<4><<<grid, 128, 0, stream>>>(
            input, wt, outBuf, bias, m, n, k, splitK, activeM, tuneM);
    } else if (tileKind == 2) {
        dim3 grid((n >> 6) * ((m + 63) >> 6), 1, splitK);
        sgemm64x64_nn<4><<<grid, 128, 0, stream>>>(
            input, wt, outBuf, bias, m, n, k, splitK, activeM, tuneM);
    } else {
        dim3 grid((n >> 7) * ((m + 63) >> 6), 1, splitK);
        sgemm128x64_nn<4><<<grid, 128, 0, stream>>>(
            input, wt, outBuf, bias, m, n, k, splitK, activeM, tuneM);
    }
    if (splitK > 1) {
        size_t total4 = size_t(m) * (n >> 2);
        int blocks = int((total4 + 255) >> 8);
        if (splitK == 2)
            reduceSplitKPred<2><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
        else if (splitK == 3)
            reduceSplitKPred<3><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
        else if (splitK == 4)
            reduceSplitKPred<4><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
        else if (splitK == 6)
            reduceSplitKPred<6><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
        else if (splitK == 8)
            reduceSplitKPred<8><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
        else
            reduceSplitKPred<12><<<blocks, 256, 0, stream>>>(outBuf, dest, bias, m, n, activeM, tuneM);
    }
}

struct PredPlan {
    const float* execW = nullptr;
    const float* bias = nullptr;
    int m = 0, n = 0, k = 0, splitK = 1, tileKind = 0;
    bool useTransposed = false;
    void run(const float* input, float* dest, void* ws,
             const int* activeM, int tuneM, cudaStream_t stream) const {
        launchPredSgemm(input, execW, dest, bias, ws, m, n, k,
                        splitK, tileKind, activeM, tuneM, stream);
    }
};

} // namespace netero::cuda_native
