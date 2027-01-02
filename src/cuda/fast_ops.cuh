#pragma once
#include "chunks.cuh"

namespace netero::cuda_native {

__device__ inline float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ inline float warpSum32(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ inline float warpDownSum32(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

// 8-warp (256-thread) float4 Segments: 8 warps per (atom, l) split edges in
// deterministic stride-8 order, reuse x and radial across all 2l+1 k-slices,
// and broadcast rot(r,l,m)[k].v once per warp.
template<bool HasRadial, bool Initial, int MaxK>
__global__ void segmentsFast(int n, Batch b, Planes x, const float* radial,
                             float* out, float cutoff) {
    if (!b.window->count) return;
    int atom = blockIdx.x;
    if (atom >= n) return;
    const auto& g = b.window->geometry;
    if (g.empty(atom, HasRadial)) return;

    int l = blockIdx.y;
    int K = 2 * l + 1;
    int lim = Initial ? 0 : (l < 2 ? l : 2);
    int c = b.c, c4 = c >> 2;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ch4 = blockIdx.z * 32 + lane;
    int ch = ch4 << 2;
    bool active = ch4 < c4;

    float4 acc[MaxK];
    #pragma unroll
    for (int k = 0; k < MaxK; ++k) acc[k] = make_float4(0.f, 0.f, 0.f, 0.f);

    constexpr int sides = HasRadial ? 2 : 1;
    for (int side = 0; side < sides; ++side) {
        const int* offsets = side ? g.srcOffsets : g.dstOffsets;
        int beg = offsets[atom], end = offsets[atom + 1];
        int chOff = HasRadial ? ((side ? 0 : c) + ch) : ch;
        for (int p = beg + warp; p < end; p += 8) {
            int r = side ? g.bySrc[p] : p;
            float envScale = 1.f;
            if constexpr (!HasRadial) {
                envScale = envelope(b.edge(r).d / cutoff) * (Initial ? 0.2f : 1.f);
            }
            for (int m = -lim; m <= lim; ++m) {
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
                if (active) {
                    a = *reinterpret_cast<const float4*>(&x.at(r, l, m, chOff));
                    if constexpr (HasRadial) {
                        float4 rad = *reinterpret_cast<const float4*>(radial + b.radial(r, l, m, chOff));
                        a = make_float4(a.x * rad.x, a.y * rad.y, a.z * rad.z, a.w * rad.w);
                    } else {
                        a = make_float4(a.x * envScale, a.y * envScale, a.z * envScale, a.w * envScale);
                    }
                }
                const Jet* d = b.rot(r, l, m);
                float rv = lane < K ? d[lane].v : 0.f;
                #pragma unroll
                for (int k = 0; k < MaxK; ++k) {
                    if (k < K) {
                        float wv = __shfl_sync(0xffffffffu, rv, k);
                        acc[k].x += a.x * wv;
                        acc[k].y += a.y * wv;
                        acc[k].z += a.z * wv;
                        acc[k].w += a.w * wv;
                    }
                }
            }
        }
    }

    __shared__ float4 sh[7][MaxK][32];
    if (warp > 0) {
        #pragma unroll
        for (int k = 0; k < MaxK; ++k) {
            if (k < K) sh[warp - 1][k][lane] = acc[k];
        }
    }
    __syncthreads();
    if (warp == 0 && active) {
        int H = (b.L + 1) * (b.L + 1);
        size_t base = (size_t(atom) * H + l * l) * c + ch;
        #pragma unroll
        for (int k = 0; k < MaxK; ++k) {
            if (k < K) {
                float4 s0 = add4(add4(acc[k], sh[0][k][lane]), add4(sh[1][k][lane], sh[2][k][lane]));
                float4 s1 = add4(add4(sh[3][k][lane], sh[4][k][lane]), add4(sh[5][k][lane], sh[6][k][lane]));
                float4* dst = reinterpret_cast<float4*>(out + base + size_t(k) * c);
                *dst = add4(*dst, add4(s0, s1));
            }
        }
    }
}

// Single-warp float4 LayerNorm+SiLU for L=0 (c <= 128, c % 4 == 0).
// Zero shared memory and zero __syncthreads(); 4 rows per 128-thread block.
template<bool HasDy, bool Add>
__global__ void normalizeL0Fast(int rows, int c, Norm weights,
                                const float* x, const float* dy, float* y) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    int c4 = c >> 2;
    bool active = lane < c4;
    size_t rowOff = size_t(row) * c;

    float4 xv = active ? reinterpret_cast<const float4*>(x + rowOff)[lane]
                       : make_float4(0.f, 0.f, 0.f, 0.f);
    float mean = warpSum32(xv.x + xv.y + xv.z + xv.w) / c;
    float4 u = active ? make_float4(xv.x - mean, xv.y - mean, xv.z - mean, xv.w - mean)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float sq = u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    float inv = 1.f / sqrtf(1.e-5f + warpSum32(sq) / c);
    float4 g = active ? reinterpret_cast<const float4*>(weights.gamma)[lane]
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b = active ? reinterpret_cast<const float4*>(weights.bias)[lane]
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 v = make_float4(inv * u.x * g.x + b.x, inv * u.y * g.y + b.y,
                           inv * u.z * g.z + b.z, inv * u.w * g.w + b.w);
    if constexpr (!HasDy) {
        v = make_float4(silu(v.x), silu(v.y), silu(v.z), silu(v.w));
    } else {
        float4 d = active ? reinterpret_cast<const float4*>(dy + rowOff)[lane]
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 a = make_float4(d.x * g.x * siluGrad(v.x), d.y * g.y * siluGrad(v.y),
                               d.z * g.z * siluGrad(v.z), d.w * g.w * siluGrad(v.w));
        float proj = warpSum32(a.x * u.x + a.y * u.y + a.z * u.z + a.w * u.w) * inv * inv / c;
        float avg = warpSum32(a.x + a.y + a.z + a.w) / c;
        v = make_float4(inv * (a.x - avg - u.x * proj), inv * (a.y - avg - u.y * proj),
                        inv * (a.z - avg - u.z * proj), inv * (a.w - avg - u.w * proj));
    }
    if (active) {
        float4* dst = reinterpret_cast<float4*>(y + rowOff) + lane;
        *dst = Add ? add4(*dst, v) : v;
    }
}

// Register-cached 256-thread float4 RMSNorm for c == 128 and L in {2, 4}.
// Reads x (and dy) once from global memory; 1 __syncthreads() fwd, 2 bwd.
template<bool HasDy, bool HasCsd, bool Add, int Ldeg>
__global__ void normalizeLFastReg(Norm weights, const float* x,
                                  const float* dy, const float* csd, float* y) {
    constexpr int H = (Ldeg + 1) * (Ldeg + 1);
    constexpr int w4 = H * 32;
    constexpr int MaxV = (w4 + 255) / 256;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    size_t base = size_t(row) * H * 128;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    const float4* dy4 = HasDy ? reinterpret_cast<const float4*>(dy + base) : nullptr;
    float4* y4 = reinterpret_cast<float4*>(y + base);
    const float4* gamma4 = reinterpret_cast<const float4*>(weights.gamma);
    const float4* bias4 = reinterpret_cast<const float4*>(weights.bias);
    const float4* csd4 = HasCsd ? reinterpret_cast<const float4*>(csd) : nullptr;

    float4 xv[MaxV];
    #pragma unroll
    for (int p = 0; p < MaxV; ++p) {
        int idx = tid + p * 256;
        xv[p] = idx < w4 ? x4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (warp == 0) {
        float mean = warpSum32(xv[0].x + xv[0].y + xv[0].z + xv[0].w) * (1.f / 128.f);
        xv[0] = make_float4(xv[0].x - mean, xv[0].y - mean, xv[0].z - mean, xv[0].w - mean);
    }
    float sq = 0.f;
    #pragma unroll
    for (int p = 0; p < MaxV; ++p) {
        int idx = tid + p * 256;
        if (idx < w4) {
            int l = degree(idx >> 5);
            float4 u = xv[p];
            sq += (u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w) / float(2 * l + 1);
        }
    }
    sq = warpDownSum32(sq);
    __shared__ float shSq[8];
    if (lane == 0) shSq[warp] = sq;
    __syncthreads();
    float totSq = (shSq[0] + shSq[1]) + (shSq[2] + shSq[3]) + (shSq[4] + shSq[5]) + (shSq[6] + shSq[7]);
    float inv = 1.f / sqrtf(1.e-5f + totSq / float((Ldeg + 1) * 128));

    if constexpr (!HasDy) {
        #pragma unroll
        for (int p = 0; p < MaxV; ++p) {
            int idx = tid + p * 256;
            if (idx < w4) {
                int h = idx >> 5, ch = idx & 31;
                int l = degree(h);
                float4 u = xv[p];
                float4 g = gamma4[l * 32 + ch];
                float4 outv = make_float4(inv * u.x * g.x, inv * u.y * g.y,
                                          inv * u.z * g.z, inv * u.w * g.w);
                if (h == 0) {
                    outv = add4(outv, bias4[ch]);
                    if constexpr (HasCsd) outv = add4(outv, csd4[ch]);
                }
                y4[idx] = Add ? add4(y4[idx], outv) : outv;
            }
        }
    } else {
        float4 av[MaxV];
        float proj = 0.f, avg = 0.f;
        #pragma unroll
        for (int p = 0; p < MaxV; ++p) {
            int idx = tid + p * 256;
            if (idx < w4) {
                int h = idx >> 5, ch = idx & 31;
                int l = degree(h);
                float4 d = dy4[idx];
                float4 g = gamma4[l * 32 + ch];
                float4 a = make_float4(d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w);
                av[p] = a;
                float4 u = xv[p];
                proj += a.x * u.x + a.y * u.y + a.z * u.z + a.w * u.w;
                if (h == 0) avg += a.x + a.y + a.z + a.w;
            }
        }
        proj = warpDownSum32(proj);
        avg = warpDownSum32(avg);
        __shared__ float shP[8], shA[8];
        if (lane == 0) { shP[warp] = proj; shA[warp] = avg; }
        __syncthreads();
        float totP = (shP[0] + shP[1]) + (shP[2] + shP[3]) + (shP[4] + shP[5]) + (shP[6] + shP[7]);
        proj = totP * inv * inv / float((Ldeg + 1) * 128);
        avg = shA[0] * (1.f / 128.f); // only warp 0 has h == 0
        #pragma unroll
        for (int p = 0; p < MaxV; ++p) {
            int idx = tid + p * 256;
            if (idx < w4) {
                int h = idx >> 5;
                int l = degree(h);
                float4 a = av[p], u = xv[p];
                float s = proj / float(2 * l + 1);
                float av0 = h == 0 ? avg : 0.f;
                float4 outv = make_float4(inv * (a.x - av0 - u.x * s), inv * (a.y - av0 - u.y * s),
                                          inv * (a.z - av0 - u.z * s), inv * (a.w - av0 - u.w * s));
                y4[idx] = Add ? add4(y4[idx], outv) : outv;
            }
        }
    }
}

// Generic vectorized float4 equivariant RMSNorm for arbitrary c % 4 == 0, L > 0.
template<bool HasDy, bool HasCsd, bool Add>
__global__ void normalizeLFast(int c, int L, Norm weights, const float* x,
                               const float* dy, const float* csd, float* y) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int H = (L + 1) * (L + 1);
    int c4 = c >> 2, w4 = H * c4;
    size_t base = size_t(row) * H * c;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    const float4* dy4 = HasDy ? reinterpret_cast<const float4*>(dy + base) : nullptr;
    float4* y4 = reinterpret_cast<float4*>(y + base);
    const float4* gamma4 = reinterpret_cast<const float4*>(weights.gamma);
    const float4* bias4 = reinterpret_cast<const float4*>(weights.bias);
    const float4* csd4 = HasCsd ? reinterpret_cast<const float4*>(csd) : nullptr;

    __shared__ float sh[4], sh2[4];
    float msum = 0.f;
    for (int i = tid; i < c4; i += 128) {
        float4 v = x4[i];
        msum += v.x + v.y + v.z + v.w;
    }
    msum = warpDownSum32(msum);
    if (lane == 0) sh[warp] = msum;
    __syncthreads();
    float mean = ((sh[0] + sh[1]) + (sh[2] + sh[3])) / c;

    float sq = 0.f;
    for (int i = tid; i < w4; i += 128) {
        int h = i / c4;
        int l = degree(h);
        float4 v = x4[i];
        if (h == 0) v = make_float4(v.x - mean, v.y - mean, v.z - mean, v.w - mean);
        sq += (v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) / float(2 * l + 1);
    }
    sq = warpDownSum32(sq);
    if (lane == 0) sh2[warp] = sq;
    __syncthreads();
    float inv = 1.f / sqrtf(1.e-5f + ((sh2[0] + sh2[1]) + (sh2[2] + sh2[3])) / ((L + 1) * c));

    float proj = 0.f, avg = 0.f;
    if constexpr (HasDy) {
        for (int i = tid; i < w4; i += 128) {
            int h = i / c4, ch = i - h * c4;
            int l = degree(h);
            float4 u = x4[i];
            if (h == 0) u = make_float4(u.x - mean, u.y - mean, u.z - mean, u.w - mean);
            float4 d = dy4[i];
            float4 g = gamma4[l * c4 + ch];
            float4 a = make_float4(d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w);
            proj += a.x * u.x + a.y * u.y + a.z * u.z + a.w * u.w;
            if (h == 0) avg += a.x + a.y + a.z + a.w;
        }
        proj = warpDownSum32(proj);
        avg = warpDownSum32(avg);
        __shared__ float shP[4], shA[4];
        if (lane == 0) { shP[warp] = proj; shA[warp] = avg; }
        __syncthreads();
        proj = ((shP[0] + shP[1]) + (shP[2] + shP[3])) * inv * inv / ((L + 1) * c);
        avg = ((shA[0] + shA[1]) + (shA[2] + shA[3])) / c;
    }

    for (int i = tid; i < w4; i += 128) {
        int h = i / c4, ch = i - h * c4;
        int l = degree(h);
        float4 u = x4[i];
        if (h == 0) u = make_float4(u.x - mean, u.y - mean, u.z - mean, u.w - mean);
        float4 g = gamma4[l * c4 + ch];
        float4 outv;
        if constexpr (HasDy) {
            float4 d = dy4[i];
            float4 a = make_float4(d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w);
            float s = proj / float(2 * l + 1);
            float av = h == 0 ? avg : 0.f;
            outv = make_float4(inv * (a.x - av - u.x * s), inv * (a.y - av - u.y * s),
                               inv * (a.z - av - u.z * s), inv * (a.w - av - u.w * s));
        } else {
            outv = make_float4(inv * u.x * g.x, inv * u.y * g.y, inv * u.z * g.z, inv * u.w * g.w);
            if (h == 0) {
                outv = add4(outv, bias4[ch]);
                if constexpr (HasCsd) outv = add4(outv, csd4[ch]);
            }
        }
        y4[i] = Add ? add4(y4[i], outv) : outv;
    }
}

// Warp-level float4 GatherRadial: 1 warp per (edge r, lm index) broadcasts
// rot(r,l,m)[k].v once across all 128 channels (for both src and dst halves).
__global__ void gatherRadialFast(Batch b, int M, const float* nodes,
                                 const float* radial, Planes out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    int total = b.rows * M;
    if (idx >= total) return;
    int r = idx / M, lm = idx - r * M;
    int l, m;
    harmonics(b.L, lm, l, m);
    int c = b.c, c4 = c >> 2;
    int ch4 = blockIdx.y * 32 + lane;
    bool active = ch4 < c4;
    int ch = ch4 << 2;

    if (r >= b.window->count) {
        if (active) {
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&out.at(r, l, m, ch)) = z;
            *reinterpret_cast<float4*>(&out.at(r, l, m, c + ch)) = z;
        }
        return;
    }
    const Edge& e = b.edge(r);
    int K = 2 * l + 1;
    const Jet* d = b.rot(r, l, m);
    float rv = lane < K ? d[lane].v : 0.f;
    int H = (b.L + 1) * (b.L + 1);
    size_t srcBase = (size_t(e.src) * H + l * l) * c + ch;
    size_t dstBase = (size_t(e.dst) * H + l * l) * c + ch;
    float4 accS = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 accD = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < K; ++k) {
        float wv = __shfl_sync(0xffffffffu, rv, k);
        if (active) {
            float4 ns = *reinterpret_cast<const float4*>(nodes + srcBase + size_t(k) * c);
            float4 nd = *reinterpret_cast<const float4*>(nodes + dstBase + size_t(k) * c);
            accS.x += wv * ns.x; accS.y += wv * ns.y; accS.z += wv * ns.z; accS.w += wv * ns.w;
            accD.x += wv * nd.x; accD.y += wv * nd.y; accD.z += wv * nd.z; accD.w += wv * nd.w;
        }
    }
    if (active) {
        float4 radS = *reinterpret_cast<const float4*>(radial + b.radial(r, l, m, ch));
        float4 radD = *reinterpret_cast<const float4*>(radial + b.radial(r, l, m, c + ch));
        *reinterpret_cast<float4*>(&out.at(r, l, m, ch)) =
            make_float4(accS.x * radS.x, accS.y * radS.y, accS.z * radS.z, accS.w * radS.w);
        *reinterpret_cast<float4*>(&out.at(r, l, m, c + ch)) =
            make_float4(accD.x * radD.x, accD.y * radD.y, accD.z * radD.z, accD.w * radD.w);
    }
}

// 4-warp-per-edge float4 GatherGrad (c <= 128, c % 4 == 0): splits j across
// 4 warps with deterministic shared-memory Vec reduction (1 __syncthreads()).
__global__ void gatherGradFast(Batch b, const float* nodes, const float* radial,
                               float* dr, Planes grad) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int c = b.c, L = b.L, c4 = c >> 2;
    if (r >= b.window->count) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* dr4 = reinterpret_cast<float4*>(dr + size_t(r) * 6 * L * c);
        int total4 = 6 * L * c4;
        for (int i = tid; i < total4; i += 128) dr4[i] = z;
        return;
    }
    bool active = lane < c4;
    int ch = lane << 2;
    const Edge& e = b.edge(r);
    int H = (L + 1) * (L + 1);
    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int j = warp; j < 3 * L; j += 4) {
        int h = j <= L ? 0 : (j <= 2 * L ? 1 : 2);
        int l = h == 0 ? j : (h == 1 ? j - L : j - 2 * L + 1);
        int K = 2 * l + 1;
        for (int side = 0; side < 2; ++side) {
            int atom = side ? e.dst : e.src;
            int chOff = side ? (c + ch) : ch;
            size_t nodeBase = (size_t(atom) * H + l * l) * c + ch;
            int ri = b.radial(r, l, h, chOff);
            float4 rad = active ? *reinterpret_cast<const float4*>(radial + ri) : make_float4(0,0,0,0);
            float4 dv = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int m = -h; m <= h; m += (h ? 2 * h : 1)) {
                const Jet* d = b.rot(r, l, m);
                float jv = lane < K ? d[lane].v : 0.f;
                float jgx = lane < K ? d[lane].g.x : 0.f;
                float jgy = lane < K ? d[lane].g.y : 0.f;
                float jgz = lane < K ? d[lane].g.z : 0.f;
                float4 u = make_float4(0,0,0,0);
                float4 vx = make_float4(0,0,0,0), vy = make_float4(0,0,0,0), vz = make_float4(0,0,0,0);
                for (int k = 0; k < K; ++k) {
                    float wv = __shfl_sync(0xffffffffu, jv, k);
                    float gx = __shfl_sync(0xffffffffu, jgx, k);
                    float gy = __shfl_sync(0xffffffffu, jgy, k);
                    float gz = __shfl_sync(0xffffffffu, jgz, k);
                    if (active) {
                        float4 a = *reinterpret_cast<const float4*>(nodes + nodeBase + size_t(k) * c);
                        u.x += a.x * wv; u.y += a.y * wv; u.z += a.z * wv; u.w += a.w * wv;
                        vx.x += a.x * gx; vx.y += a.y * gx; vx.z += a.z * gx; vx.w += a.w * gx;
                        vy.x += a.x * gy; vy.y += a.y * gy; vy.z += a.z * gy; vy.w += a.w * gy;
                        vz.x += a.x * gz; vz.y += a.y * gz; vz.z += a.z * gz; vz.w += a.w * gz;
                    }
                }
                if (active) {
                    float4 g = *reinterpret_cast<const float4*>(&grad.at(r, l, m, chOff));
                    dv.x += u.x * g.x; dv.y += u.y * g.y; dv.z += u.z * g.z; dv.w += u.w * g.w;
                    float4 cf = make_float4(g.x * rad.x, g.y * rad.y, g.z * rad.z, g.w * rad.w);
                    sx += cf.x * vx.x + cf.y * vx.y + cf.z * vx.z + cf.w * vx.w;
                    sy += cf.x * vy.x + cf.y * vy.y + cf.z * vy.z + cf.w * vy.w;
                    sz += cf.x * vz.x + cf.y * vz.y + cf.z * vz.z + cf.w * vz.w;
                }
            }
            if (active) *reinterpret_cast<float4*>(dr + ri) = dv;
        }
    }
    sx = warpDownSum32(sx);
    sy = warpDownSum32(sy);
    sz = warpDownSum32(sz);
    __shared__ float3 sh[4];
    if (lane == 0) sh[warp] = make_float3(sx, sy, sz);
    __syncthreads();
    if (tid == 0) {
        Vec prev = b.derivative[r];
        b.derivative[r] = {
            prev.x + ((sh[0].x + sh[1].x) + (sh[2].x + sh[3].x)),
            prev.y + ((sh[0].y + sh[1].y) + (sh[2].y + sh[3].y)),
            prev.z + ((sh[0].z + sh[1].z) + (sh[2].z + sh[3].z))
        };
    }
}

// 4-warp-per-edge float4 ScatterGrad (c <= 128, c % 4 == 0): splits lm across
// 4 warps with deterministic shared-memory Vec reduction (1 __syncthreads()).
template<bool Initial>
__global__ void scatterGradFast(Batch b, Planes x, Planes grad, const float* nodes, float cutoff) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int c = b.c, L = b.L, c4 = c >> 2;
    bool active = lane < c4;
    int ch = lane << 2;
    int M = Initial ? (L + 1) : (5 * L - 1);
    if (r >= b.window->count) {
        if (active) {
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int lm = warp; lm < M; lm += 4) {
                int l, m;
                harmonics(L, lm, l, m);
                *reinterpret_cast<float4*>(&grad.at(r, l, m, ch)) = z;
            }
        }
        if (tid == 0) b.derivative[r] = Vec{};
        return;
    }
    const Edge& e = b.edge(r);
    int H = (L + 1) * (L + 1);
    float a = e.d / cutoff, a2 = a * a;
    float env = envelope(a);
    float slope = a < 1.f ? -105.f * a2 * a2 * (1.f - a) * (1.f - a) / cutoff : 0.f;
    float coeff = Initial ? 0.2f : 1.f;
    float envCoeff = coeff * env;
    float sx = 0.f, sy = 0.f, sz = 0.f;
    for (int lm = warp; lm < M; lm += 4) {
        int l, m;
        harmonics(L, lm, l, m);
        int K = 2 * l + 1;
        const Jet* d = b.rot(r, l, m);
        float jv = lane < K ? d[lane].v : 0.f;
        float jgx = lane < K ? d[lane].g.x : 0.f;
        float jgy = lane < K ? d[lane].g.y : 0.f;
        float jgz = lane < K ? d[lane].g.z : 0.f;
        size_t base = (size_t(e.dst) * H + l * l) * c + ch;
        float4 v = make_float4(0,0,0,0);
        float4 dgx = make_float4(0,0,0,0), dgy = make_float4(0,0,0,0), dgz = make_float4(0,0,0,0);
        for (int k = 0; k < K; ++k) {
            float wv = __shfl_sync(0xffffffffu, jv, k);
            float gx = __shfl_sync(0xffffffffu, jgx, k);
            float gy = __shfl_sync(0xffffffffu, jgy, k);
            float gz = __shfl_sync(0xffffffffu, jgz, k);
            if (active) {
                float4 g = *reinterpret_cast<const float4*>(nodes + base + size_t(k) * c);
                v.x += g.x * wv; v.y += g.y * wv; v.z += g.z * wv; v.w += g.w * wv;
                dgx.x += g.x * gx; dgx.y += g.y * gx; dgx.z += g.z * gx; dgx.w += g.w * gx;
                dgy.x += g.x * gy; dgy.y += g.y * gy; dgy.z += g.z * gy; dgy.w += g.w * gy;
                dgz.x += g.x * gz; dgz.y += g.y * gz; dgz.z += g.z * gz; dgz.w += g.w * gz;
            }
        }
        if (active) {
            float4 xv = *reinterpret_cast<const float4*>(&x.at(r, l, m, ch));
            float4 cx = make_float4(coeff * xv.x, coeff * xv.y, coeff * xv.z, coeff * xv.w);
            sx += cx.x * (env * dgx.x + (v.x * slope) * e.u.x)
                + cx.y * (env * dgx.y + (v.y * slope) * e.u.x)
                + cx.z * (env * dgx.z + (v.z * slope) * e.u.x)
                + cx.w * (env * dgx.w + (v.w * slope) * e.u.x);
            sy += cx.x * (env * dgy.x + (v.x * slope) * e.u.y)
                + cx.y * (env * dgy.y + (v.y * slope) * e.u.y)
                + cx.z * (env * dgy.z + (v.z * slope) * e.u.y)
                + cx.w * (env * dgy.w + (v.w * slope) * e.u.y);
            sz += cx.x * (env * dgz.x + (v.x * slope) * e.u.z)
                + cx.y * (env * dgz.y + (v.y * slope) * e.u.z)
                + cx.z * (env * dgz.z + (v.z * slope) * e.u.z)
                + cx.w * (env * dgz.w + (v.w * slope) * e.u.z);
            *reinterpret_cast<float4*>(&grad.at(r, l, m, ch)) =
                make_float4(v.x * envCoeff, v.y * envCoeff, v.z * envCoeff, v.w * envCoeff);
        }
    }
    sx = warpDownSum32(sx);
    sy = warpDownSum32(sy);
    sz = warpDownSum32(sz);
    __shared__ float3 sh[4];
    if (lane == 0) sh[warp] = make_float3(sx, sy, sz);
    __syncthreads();
    if (tid == 0) {
        b.derivative[r] = {
            (sh[0].x + sh[1].x) + (sh[2].x + sh[3].x),
            (sh[0].y + sh[1].y) + (sh[2].y + sh[3].y),
            (sh[0].z + sh[1].z) + (sh[2].z + sh[3].z)
        };
    }
}

// Degree-parallel (r, l, ch4) float4 Gate for both edge planes and node tensors.
// Grid: ((rows*(c/4)+255)/256, L+1), Block: 256.
template<bool HasScalar, bool Reverse>
__global__ void gateFast(int rows, Planes in, Planes out, float* scalar, float* dscalar) {
    int c = in.c, c4 = c >> 2, L = in.L;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * c4) return;
    int r = int(idx / c4);
    int ch4 = int(idx - size_t(r) * c4);
    int ch = ch4 << 2;
    int l = blockIdx.y;
    size_t base = size_t(r) * (L + 1) * (L + 1) * c + ch;

    size_t gi = l ? (size_t(r) * L + l - 1) * c + ch : 0;
    float4 pre = make_float4(0,0,0,0), s = make_float4(0,0,0,0);
    if (l) {
        pre = HasScalar ? *reinterpret_cast<const float4*>(scalar + gi)
                        : *reinterpret_cast<const float4*>(&in.gate(r, l, ch));
        if constexpr (HasScalar) {
            s = make_float4(sigmoid(silu(pre.x)), sigmoid(silu(pre.y)),
                            sigmoid(silu(pre.z)), sigmoid(silu(pre.w)));
        } else {
            s = make_float4(sigmoid(pre.x), sigmoid(pre.y), sigmoid(pre.z), sigmoid(pre.w));
        }
    }
    float4 sum = make_float4(0,0,0,0);
    int limit = HasScalar ? l : (l > 2 ? 2 : l);
    for (int m = -limit; m <= limit; ++m) {
        size_t j = base + size_t(l * l + l + m) * c;
        float4* ap = reinterpret_cast<float4*>(HasScalar ? (in.x + j) : &in.at(r, l, m, ch));
        float4* bp = reinterpret_cast<float4*>(HasScalar ? (out.x + j) : &out.at(r, l, m, ch));
        float4 a = *ap;
        if constexpr (Reverse) {
            float4 b = *bp;
            sum.x += b.x * a.x; sum.y += b.y * a.y; sum.z += b.z * a.z; sum.w += b.w * a.w;
            if (l) {
                *ap = make_float4(b.x * s.x, b.y * s.y, b.z * s.z, b.w * s.w);
            } else {
                *ap = make_float4(b.x * siluGrad(a.x), b.y * siluGrad(a.y),
                                  b.z * siluGrad(a.z), b.w * siluGrad(a.w));
            }
        } else {
            if (l) {
                *bp = make_float4(a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w);
            } else {
                *bp = make_float4(silu(a.x), silu(a.y), silu(a.z), silu(a.w));
            }
        }
    }
    if (l && Reverse) {
        float4 g = make_float4(sum.x * s.x * (1.f - s.x), sum.y * s.y * (1.f - s.y),
                               sum.z * s.z * (1.f - s.z), sum.w * s.w * (1.f - s.w));
        if constexpr (HasScalar) {
            *reinterpret_cast<float4*>(dscalar + gi) =
                make_float4(g.x * siluGrad(pre.x), g.y * siluGrad(pre.y),
                            g.z * siluGrad(pre.z), g.w * siluGrad(pre.w));
        } else {
            *reinterpret_cast<float4*>(&in.gate(r, l, ch)) = g;
        }
    }
}

// 16 x 32 x 32 float4-vectorized SO(3) linear kernel for high SM occupancy at small N.
template<bool Back>
__global__ void so3Fast(int rows, Matrix a, const float* input, float* out, int H) {
    __shared__ float xs[16][32];
    __shared__ float ws[32][33];
    int n = Back ? a.k : a.n;
    int k = Back ? a.n : a.k;
    int h = blockIdx.z;
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 16;
    const float* wptr = a.w + size_t(degree(h)) * a.k * a.n;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int r = by + ty;
    int col = bx + tx * 4;
    for (int t = 0; t < k; t += 32) {
        int kc = t + tx * 4;
        if (r < rows && kc + 3 < k) {
            float4 xv = *reinterpret_cast<const float4*>(input + (size_t(r) * H + h) * k + kc);
            xs[ty][tx * 4 + 0] = xv.x; xs[ty][tx * 4 + 1] = xv.y;
            xs[ty][tx * 4 + 2] = xv.z; xs[ty][tx * 4 + 3] = xv.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                xs[ty][tx * 4 + j] = (r < rows && kc + j < k)
                    ? input[(size_t(r) * H + h) * k + kc + j] : 0.f;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int rowIdx = ty + p * 16;
            if constexpr (Back) {
                int wk = t + rowIdx;
                if (wk < k && col + 3 < n) {
                    float4 wv = *reinterpret_cast<const float4*>(wptr + size_t(wk) * n + col);
                    ws[rowIdx][tx * 4 + 0] = wv.x; ws[rowIdx][tx * 4 + 1] = wv.y;
                    ws[rowIdx][tx * 4 + 2] = wv.z; ws[rowIdx][tx * 4 + 3] = wv.w;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ws[rowIdx][tx * 4 + j] = (wk < k && col + j < n)
                            ? wptr[size_t(wk) * n + col + j] : 0.f;
                }
            } else {
                int wn = bx + rowIdx;
                if (wn < n && kc + 3 < k) {
                    float4 wv = *reinterpret_cast<const float4*>(wptr + size_t(wn) * k + kc);
                    ws[tx * 4 + 0][rowIdx] = wv.x; ws[tx * 4 + 1][rowIdx] = wv.y;
                    ws[tx * 4 + 2][rowIdx] = wv.z; ws[tx * 4 + 3][rowIdx] = wv.w;
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        ws[tx * 4 + j][rowIdx] = (wn < n && kc + j < k)
                            ? wptr[size_t(wn) * k + kc + j] : 0.f;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int z = 0; z < 32; ++z) {
            float xv = xs[ty][z];
            acc[0] += xv * ws[z][tx * 4 + 0];
            acc[1] += xv * ws[z][tx * 4 + 1];
            acc[2] += xv * ws[z][tx * 4 + 2];
            acc[3] += xv * ws[z][tx * 4 + 3];
        }
        __syncthreads();
    }
    if (r < rows) {
        size_t pos = (size_t(r) * H + h) * n + col;
        if (col + 3 < n) {
            float4 outv = make_float4(acc[0], acc[1], acc[2], acc[3]);
            if constexpr (!Back) {
                if (!h && a.bias) outv = add4(outv, *reinterpret_cast<const float4*>(a.bias + col));
            }
            *reinterpret_cast<float4*>(out + pos) = outv;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (col + j < n) {
                    float bias = (!Back && !h && a.bias) ? a.bias[col + j] : 0.f;
                    out[pos + j] = acc[j] + bias;
                }
            }
        }
    }
}

}
