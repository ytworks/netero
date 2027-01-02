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

// 8-warp (256-thread) float4 Segments split by (atom, k-chunk), heaviest-first:
// HasRadial=true (bandwidth-bound): cnt<=5 (7 chunks for L=4, 3 for L=2, 17.9 KB smem).
// HasRadial=false (compute/latency-bound): cnt<=3 (10 chunks for L=4, 4 for L=2, 10.8 KB smem).
struct SegChunk { uint8_t l, k0, cnt; };
__device__ __constant__ SegChunk kSegChunks5[7] = {
    {0, 0, 1}, {1, 0, 3}, {2, 0, 5},
    {3, 0, 4}, {3, 4, 3},
    {4, 0, 5}, {4, 5, 4}
};
__device__ __constant__ SegChunk kSegChunks3[10] = {
    {0, 0, 1}, {1, 0, 3}, {2, 0, 3}, {2, 3, 2},
    {3, 0, 3}, {3, 3, 3}, {3, 6, 1},
    {4, 0, 3}, {4, 3, 3}, {4, 6, 3}
};
inline int segChunkCount(int L, bool hasRadial) {
    if (hasRadial) return L == 0 ? 1 : L == 1 ? 2 : L == 2 ? 3 : L == 3 ? 5 : 7;
    return L == 0 ? 1 : L == 1 ? 2 : L == 2 ? 4 : L == 3 ? 7 : 10;
}

template<bool HasRadial, bool Initial, bool Overwrite>
__global__ void segmentsFast(int n, Batch b, Planes x, const float* radial,
                             const float* radBias, const float* baseIn,
                             float* out, float cutoff) {
    constexpr int MaxK = HasRadial ? 5 : 3;
    int atom = blockIdx.x;
    if (atom >= n) return;
    int chunkIdx = (gridDim.y - 1) - blockIdx.y;
    SegChunk sc = HasRadial ? kSegChunks5[chunkIdx] : kSegChunks3[chunkIdx];
    int l = sc.l, k0 = sc.k0, cnt = sc.cnt;
    int c = b.c, c4 = c >> 2;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ch4 = blockIdx.z * 32 + lane;
    int ch = ch4 << 2;
    bool active = ch4 < c4;
    int H = (b.L + 1) * (b.L + 1);
    size_t basePos = (size_t(atom) * H + l * l + k0) * c + ch;

    const auto& g = b.window->geometry;
    if (!b.window->count || g.empty(atom, HasRadial)) {
        if constexpr (Overwrite) {
            if (warp == 0 && active) {
                #pragma unroll
                for (int dk = 0; dk < MaxK; ++dk) {
                    if (dk < cnt) {
                        size_t pos = basePos + size_t(dk) * c;
                        *reinterpret_cast<float4*>(out + pos) =
                            baseIn ? *reinterpret_cast<const float4*>(baseIn + pos)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                }
            }
        }
        return;
    }

    int lim = Initial ? 0 : (l < 2 ? l : 2);
    float4 acc[MaxK];
    #pragma unroll
    for (int dk = 0; dk < MaxK; ++dk) acc[dk] = make_float4(0.f, 0.f, 0.f, 0.f);

    if constexpr (HasRadial) {
        for (int side = 0; side < 2; ++side) {
            const int* offsets = side ? g.srcOffsets : g.dstOffsets;
            int beg = offsets[atom], end = offsets[atom + 1];
            int chOff = (side ? 0 : c) + ch;
            for (int p = beg + warp; p < end; p += 8) {
                int r = side ? g.bySrc[p] : p;
                for (int mh = 0; mh <= lim; ++mh) {
                    float4 rad = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (active) {
                        rad = *reinterpret_cast<const float4*>(radial + b.radial(r, l, mh, chOff));
                        if (radBias)
                            rad = add4(rad, *reinterpret_cast<const float4*>(radBias + b.radial(0, l, mh, chOff)));
                    }
                    if (mh == 0) {
                        const Jet* d0 = b.rot(r, l, 0) + k0;
                        float w[MaxK];
                        #pragma unroll
                        for (int dk = 0; dk < MaxK; ++dk) w[dk] = dk < cnt ? d0[dk].v : 0.f;
                        if (active) {
                            float4 a0 = *reinterpret_cast<const float4*>(&x.at(r, l, 0, chOff));
                            float4 ar = make_float4(a0.x * rad.x, a0.y * rad.y, a0.z * rad.z, a0.w * rad.w);
                            #pragma unroll
                            for (int dk = 0; dk < MaxK; ++dk) {
                                if (dk < cnt) {
                                    acc[dk].x += ar.x * w[dk]; acc[dk].y += ar.y * w[dk];
                                    acc[dk].z += ar.z * w[dk]; acc[dk].w += ar.w * w[dk];
                                }
                            }
                        }
                    } else {
                        const Jet* dp = b.rot(r, l, mh) + k0;
                        const Jet* dm = b.rot(r, l, -mh) + k0;
                        float wp[MaxK], wm[MaxK];
                        #pragma unroll
                        for (int dk = 0; dk < MaxK; ++dk) {
                            wp[dk] = dk < cnt ? dp[dk].v : 0.f;
                            wm[dk] = dk < cnt ? dm[dk].v : 0.f;
                        }
                        if (active) {
                            float4 ap = *reinterpret_cast<const float4*>(&x.at(r, l, mh, chOff));
                            float4 am = *reinterpret_cast<const float4*>(&x.at(r, l, -mh, chOff));
                            float4 apr = make_float4(ap.x * rad.x, ap.y * rad.y, ap.z * rad.z, ap.w * rad.w);
                            float4 amr = make_float4(am.x * rad.x, am.y * rad.y, am.z * rad.z, am.w * rad.w);
                            #pragma unroll
                            for (int dk = 0; dk < MaxK; ++dk) {
                                if (dk < cnt) {
                                    acc[dk].x += apr.x * wp[dk] + amr.x * wm[dk];
                                    acc[dk].y += apr.y * wp[dk] + amr.y * wm[dk];
                                    acc[dk].z += apr.z * wp[dk] + amr.z * wm[dk];
                                    acc[dk].w += apr.w * wp[dk] + amr.w * wm[dk];
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        const int* offsets = g.dstOffsets;
        int beg = offsets[atom], end = offsets[atom + 1];
        for (int p = beg + warp; p < end; p += 8) {
            int r = p;
            float envScale = envelope(b.edge(r).d / cutoff) * (Initial ? 0.2f : 1.f);
            for (int m = -lim; m <= lim; ++m) {
                const Jet* dm = b.rot(r, l, m) + k0;
                float w[MaxK];
                #pragma unroll
                for (int dk = 0; dk < MaxK; ++dk) w[dk] = dk < cnt ? dm[dk].v : 0.f;
                if (active) {
                    float4 a = *reinterpret_cast<const float4*>(&x.at(r, l, m, ch));
                    float4 ae = make_float4(a.x * envScale, a.y * envScale, a.z * envScale, a.w * envScale);
                    #pragma unroll
                    for (int dk = 0; dk < MaxK; ++dk) {
                        if (dk < cnt) {
                            acc[dk].x += ae.x * w[dk]; acc[dk].y += ae.y * w[dk];
                            acc[dk].z += ae.z * w[dk]; acc[dk].w += ae.w * w[dk];
                        }
                    }
                }
            }
        }
    }

    __shared__ float4 sh[7][MaxK][32];
    if (warp > 0) {
        #pragma unroll
        for (int dk = 0; dk < MaxK; ++dk)
            if (dk < cnt) sh[warp - 1][dk][lane] = acc[dk];
    }
    __syncthreads();
    if (warp == 0 && active) {
        #pragma unroll
        for (int dk = 0; dk < MaxK; ++dk) {
            if (dk < cnt) {
                float4 s0 = add4(add4(acc[dk], sh[0][dk][lane]), add4(sh[1][dk][lane], sh[2][dk][lane]));
                float4 s1 = add4(add4(sh[3][dk][lane], sh[4][dk][lane]), add4(sh[5][dk][lane], sh[6][dk][lane]));
                float4 sum = add4(s0, s1);
                size_t pos = basePos + size_t(dk) * c;
                float4* dst = reinterpret_cast<float4*>(out + pos);
                if constexpr (Overwrite) {
                    *dst = baseIn ? add4(*reinterpret_cast<const float4*>(baseIn + pos), sum) : sum;
                } else {
                    *dst = add4(*dst, sum);
                }
            }
        }
    }
}

// Batched single-warp float4 LayerNorm+SiLU across all radial layers in 1 launch,
// fusing preceding linear bias addition and optional [rows, batch*c] output packing.
template<bool HasDy, bool PackOut>
__global__ void batchedNormalizeL0Fast(int rows, int c, int batch,
                                       const float* __restrict__ x,
                                       const float* __restrict__ inBias,
                                       const float* __restrict__ gamma,
                                       const float* __restrict__ normBias,
                                       const float* __restrict__ dy,
                                       float* __restrict__ y) {
    int l = blockIdx.y;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows || l >= batch) return;
    int c4 = c >> 2;
    bool active = lane < c4;
    size_t rowOff = (size_t(l) * rows + row) * c;
    size_t pOff = size_t(l) * c;

    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active) {
        xv = add4(reinterpret_cast<const float4*>(x + rowOff)[lane],
                  reinterpret_cast<const float4*>(inBias + pOff)[lane]);
    }
    float mean = warpSum32(xv.x + xv.y + xv.z + xv.w) / c;
    float4 u = active ? make_float4(xv.x - mean, xv.y - mean, xv.z - mean, xv.w - mean)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float sq = u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    float inv = 1.f / sqrtf(1.e-5f + warpSum32(sq) / c);
    float4 g = active ? reinterpret_cast<const float4*>(gamma + pOff)[lane]
                      : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b = active ? reinterpret_cast<const float4*>(normBias + pOff)[lane]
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
        size_t outOff = PackOut ? (size_t(row) * batch + l) * c : rowOff;
        reinterpret_cast<float4*>(y + outOff)[lane] = v;
    }
}

// Vectorized 128-thread FeatureGrad reading shared features (stride basis+2*c)
// and summed basis adjoints dx (stride basis).
__global__ void featureGradFast(Batch b, int basis, const float* __restrict__ x,
                                const float* __restrict__ dx) {
    int r = blockIdx.x;
    if (r >= b.window->count) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int b4 = basis >> 2, half = basis >> 1;
    float step = 6.f / (basis - 1);
    float d = b.edge(r).d;
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(r) * (basis + 2 * b.c));
    const float4* dx4 = reinterpret_cast<const float4*>(dx + size_t(r) * basis);
    float s = 0.f;
    for (int i4 = tid; i4 < b4; i4 += 128) {
        float4 fx = x4[i4], gx = dx4[i4];
        int j = i4 << 2;
        float dr0 = d - (j + 0 < half ? (j + 0) * step : 6.f - (basis - 1 - (j + 0)) * step);
        float dr1 = d - (j + 1 < half ? (j + 1) * step : 6.f - (basis - 1 - (j + 1)) * step);
        float dr2 = d - (j + 2 < half ? (j + 2) * step : 6.f - (basis - 1 - (j + 2)) * step);
        float dr3 = d - (j + 3 < half ? (j + 3) * step : 6.f - (basis - 1 - (j + 3)) * step);
        s += gx.x * fx.x * dr0 + gx.y * fx.y * dr1 + gx.z * fx.z * dr2 + gx.w * fx.w * dr3;
    }
    s = warpDownSum32(s);
    __shared__ float sh[4];
    if (lane == 0) sh[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]);
        float coeff = -0.25f * tot / (step * step);
        b.derivative[r] = b.derivative[r] + coeff * b.edge(r).u;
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
                                 const float* radial, const float* radBias, Planes out) {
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
        if (radBias) {
            radS = add4(radS, *reinterpret_cast<const float4*>(radBias + b.radial(0, l, m, ch)));
            radD = add4(radD, *reinterpret_cast<const float4*>(radBias + b.radial(0, l, m, c + ch)));
        }
        *reinterpret_cast<float4*>(&out.at(r, l, m, ch)) =
            make_float4(accS.x * radS.x, accS.y * radS.y, accS.z * radS.z, accS.w * radS.w);
        *reinterpret_cast<float4*>(&out.at(r, l, m, c + ch)) =
            make_float4(accD.x * radD.x, accD.y * radD.y, accD.z * radD.z, accD.w * radD.w);
    }
}

// 8-warp-per-edge low-register balanced float4 GatherGrad (c <= 128, c % 4 == 0):
// splits all 6*L (j, side) work items across 8 warps in descending-cost snake order.
__device__ __constant__ uint8_t kGatherJOrd12[12] = {11, 8, 10, 7, 9, 6, 4, 3, 5, 2, 1, 0};

__global__ void gatherGradFast(Batch b, const float* nodes, const float* radial,
                               const float* radBias, float* dr, Planes grad) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    int c = b.c, L = b.L, c4 = c >> 2;
    if (r >= b.window->count) {
        float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        float4* dr4 = reinterpret_cast<float4*>(dr + size_t(r) * 6 * L * c);
        int total4 = 6 * L * c4;
        for (int i = tid; i < total4; i += 256) dr4[i] = z;
        return;
    }
    bool active = lane < c4;
    int ch = lane << 2;
    const Edge& e = b.edge(r);
    int H = (L + 1) * (L + 1);
    float sx = 0.f, sy = 0.f, sz = 0.f;
    int totalItems = 6 * L;
    for (int step = 0; ; ++step) {
        int item;
        if (totalItems == 24) {
            if (step >= 3) break;
            item = step == 0 ? warp : (step == 1 ? (15 - warp) : (16 + warp));
        } else {
            item = step * 8 + warp;
            if (item >= totalItems) break;
        }
        int j = totalItems == 24 ? int(kGatherJOrd12[item >> 1]) : (item >> 1);
        int side = item & 1;
        int h = j <= L ? 0 : (j <= 2 * L ? 1 : 2);
        int l = h == 0 ? j : (h == 1 ? j - L : j - 2 * L + 1);
        int K = 2 * l + 1;
        int atom = side ? e.dst : e.src;
        int chOff = side ? (c + ch) : ch;
        size_t nodeBase = (size_t(atom) * H + l * l) * c + ch;
        int ri = b.radial(r, l, h, chOff);
        float4 rad = make_float4(0.f, 0.f, 0.f, 0.f);
        if (active) {
            rad = *reinterpret_cast<const float4*>(radial + ri);
            if (radBias)
                rad = add4(rad, *reinterpret_cast<const float4*>(radBias + b.radial(0, l, h, chOff)));
        }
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
    sx = warpDownSum32(sx);
    sy = warpDownSum32(sy);
    sz = warpDownSum32(sz);
    __shared__ float3 sh[8];
    if (lane == 0) sh[warp] = make_float3(sx, sy, sz);
    __syncthreads();
    if (tid == 0) {
        Vec prev = b.derivative[r];
        b.derivative[r] = {
            prev.x + (((sh[0].x + sh[1].x) + (sh[2].x + sh[3].x)) + ((sh[4].x + sh[5].x) + (sh[6].x + sh[7].x))),
            prev.y + (((sh[0].y + sh[1].y) + (sh[2].y + sh[3].y)) + ((sh[4].y + sh[5].y) + (sh[6].y + sh[7].y))),
            prev.z + (((sh[0].z + sh[1].z) + (sh[2].z + sh[3].z)) + ((sh[4].z + sh[5].z) + (sh[6].z + sh[7].z)))
        };
    }
}

// 8-warp-per-edge float4 ScatterGrad (c <= 128, c % 4 == 0) with optional derivative accumulation.
template<bool Initial, bool AddDeriv>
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
            for (int lm = warp; lm < M; lm += 8) {
                int l, m;
                harmonics(L, lm, l, m);
                *reinterpret_cast<float4*>(&grad.at(r, l, m, ch)) = z;
            }
        }
        if constexpr (!AddDeriv) {
            if (tid == 0) b.derivative[r] = Vec{};
        }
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
    for (int lm = warp; lm < M; lm += 8) {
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
    __shared__ float3 sh[8];
    if (lane == 0) sh[warp] = make_float3(sx, sy, sz);
    __syncthreads();
    if (tid == 0) {
        Vec s = {
            ((sh[0].x + sh[1].x) + (sh[2].x + sh[3].x)) + ((sh[4].x + sh[5].x) + (sh[6].x + sh[7].x)),
            ((sh[0].y + sh[1].y) + (sh[2].y + sh[3].y)) + ((sh[4].y + sh[5].y) + (sh[6].y + sh[7].y)),
            ((sh[0].z + sh[1].z) + (sh[2].z + sh[3].z)) + ((sh[4].z + sh[5].z) + (sh[6].z + sh[7].z))
        };
        if constexpr (AddDeriv) {
            Vec prev = b.derivative[r];
            b.derivative[r] = {prev.x + s.x, prev.y + s.y, prev.z + s.z};
        } else {
            b.derivative[r] = s;
        }
    }
}

// Degree-parallel (r, l, ch4) float4 Gate for both edge planes and node tensors.
// Grid: ((rows*(c/4)+255)/256, L+1), Block: 256.
template<bool HasScalar, bool Reverse>
__global__ void gateFast(int rows, Planes in, Planes out, float* scalar, float* dscalar,
                         const int* activeM = nullptr) {
    int c = in.c, c4 = c >> 2, L = in.L;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * c4) return;
    int r = int(idx / c4);
    if constexpr (!HasScalar) {
        if (activeM && r >= *activeM) return;
    }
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

// 16 x 32 x 32 float4-vectorized SO(3) linear kernel with optional fused residual add.
template<bool Back, bool AddRes = false>
__global__ void so3Fast(int rows, Matrix a, const float* input, float* out,
                        const float* residual, int H) {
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
                if constexpr (AddRes) outv = add4(outv, *reinterpret_cast<const float4*>(residual + pos));
            }
            *reinterpret_cast<float4*>(out + pos) = outv;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (col + j < n) {
                    float bias = (!Back && !h && a.bias) ? a.bias[col + j] : 0.f;
                    float res = (!Back && AddRes) ? residual[pos + j] : 0.f;
                    out[pos + j] = acc[j] + bias + res;
                }
            }
        }
    }
}

// Degree-grouped 16 x 32 x 32 cp.async double-buffered NN SO(3) linear kernel.
// Packs all 2l+1 harmonics of degree l into M_l = rows * (2l+1) contiguous rows,
// sharing W_l across harmonics with 0 bank conflicts, 0 stack frame, LDS.128, and 1 wave on 188 SMs.
struct So3DegMap {
    int o1, o2, o3, o4, total;
};
inline So3DegMap makeSo3DegMap(int rows, int L) {
    int c0 = (rows * 1 + 15) / 16;
    int c1 = L >= 1 ? (rows * 3 + 15) / 16 : 0;
    int c2 = L >= 2 ? (rows * 5 + 15) / 16 : 0;
    int c3 = L >= 3 ? (rows * 7 + 15) / 16 : 0;
    int c4 = L >= 4 ? (rows * 9 + 15) / 16 : 0;
    int o1 = c0, o2 = o1 + c1, o3 = o2 + c2, o4 = o3 + c3, tot = o4 + c4;
    return {o1, o2, o3, o4, tot};
}

template<bool Back, bool AddRes = false>
__global__ void so3GroupedFast(int rows, int L, So3DegMap map,
                               const float* __restrict__ wNN,
                               const float* __restrict__ bias,
                               const float* __restrict__ input,
                               float* __restrict__ out,
                               const float* __restrict__ residual,
                               int n, int k) {
    int mTile = blockIdx.y;
    int l = 0, baseTile = 0;
    if (L >= 4 && mTile >= map.o4) { l = 4; baseTile = map.o4; }
    else if (L >= 3 && mTile >= map.o3) { l = 3; baseTile = map.o3; }
    else if (L >= 2 && mTile >= map.o2) { l = 2; baseTile = map.o2; }
    else if (L >= 1 && mTile >= map.o1) { l = 1; baseTile = map.o1; }
    int tx = threadIdx.x, ty = threadIdx.y;
    int S = 2 * l + 1;
    int H = (L + 1) * (L + 1);
    int localRow = (mTile - baseTile) * 16 + ty;
    bool rowValid = localRow < rows * S;
    int r = rowValid ? (localRow / S) : 0;
    int h = rowValid ? (l * l + (localRow - r * S)) : 0;
    size_t inRowOff = (size_t(r) * H + h) * k;
    size_t outRowOff = (size_t(r) * H + h) * n;
    int col = (blockIdx.x << 5) + (tx << 2);
    const float* wBase = wNN + size_t(l) * k * n;

    __shared__ __align__(16) float xs[2][16][36];
    __shared__ __align__(16) float ws[2][32][36];
    if (!rowValid) {
        *reinterpret_cast<float4*>(&xs[0][ty][tx << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(&xs[1][ty][tx << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    auto issue = [&](int st, int t) {
        int kb = t << 5;
        if (rowValid) {
            uint32_t dstX = __cvta_generic_to_shared(&xs[st][ty][tx << 2]);
            const float* srcX = input + inRowOff + kb + (tx << 2);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstX), "l"(srcX));
        }
        uint32_t dstW0 = __cvta_generic_to_shared(&ws[st][ty][tx << 2]);
        uint32_t dstW1 = __cvta_generic_to_shared(&ws[st][ty + 16][tx << 2]);
        const float* srcW0 = wBase + size_t(kb + ty) * n + col;
        const float* srcW1 = wBase + size_t(kb + ty + 16) * n + col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW0), "l"(srcW0));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW1), "l"(srcW1));
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int nTiles = k >> 5;
    issue(0, 0);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int t = 0; t < nTiles; ++t) {
        int st = t & 1;
        if (t + 1 < nTiles) issue(st ^ 1, t + 1);
        #pragma unroll
        for (int z = 0; z < 32; ++z) {
            float xv = xs[st][ty][z];
            float4 wv = *reinterpret_cast<const float4*>(&ws[st][z][tx << 2]);
            acc0 += xv * wv.x;
            acc1 += xv * wv.y;
            acc2 += xv * wv.z;
            acc3 += xv * wv.w;
        }
        if (t + 1 < nTiles) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
    }

    if (rowValid) {
        float4 outv = make_float4(acc0, acc1, acc2, acc3);
        if constexpr (!Back) {
            if (l == 0 && bias) outv = add4(outv, *reinterpret_cast<const float4*>(bias + col));
            if constexpr (AddRes) outv = add4(outv, *reinterpret_cast<const float4*>(residual + outRowOff + col));
        }
        *reinterpret_cast<float4*>(out + outRowOff + col) = outv;
    }
}

// Fast 16 x 32 x 32 cp.async double-buffered NN GEMM for small-M node projections
// (block.scalar, head[0..1]). Supports strided input (fusing Scalar extract) and
// fused SiLU forward / backward epilogues.
// ActMode: 0 = plain (+bias), 1 = SiLU (+save preOut), 2 = multiply by siluGrad(preIn).
template<int ActMode>
__global__ void smallLinearFast(int rows, int n, int k, int inStride,
                                const float* __restrict__ input,
                                const float* __restrict__ wNN,
                                const float* __restrict__ bias,
                                const float* __restrict__ preIn,
                                float* __restrict__ preOut,
                                float* __restrict__ out) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int r = (blockIdx.y << 4) + ty;
    bool rowValid = r < rows;
    int col = (blockIdx.x << 5) + (tx << 2);
    size_t inRowOff = size_t(r) * inStride;
    size_t outRowOff = size_t(r) * n;

    __shared__ __align__(16) float xs[2][16][36];
    __shared__ __align__(16) float ws[2][32][36];
    if (!rowValid) {
        *reinterpret_cast<float4*>(&xs[0][ty][tx << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(&xs[1][ty][tx << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    auto issue = [&](int st, int t) {
        int kb = t << 5;
        if (rowValid) {
            uint32_t dstX = __cvta_generic_to_shared(&xs[st][ty][tx << 2]);
            const float* srcX = input + inRowOff + kb + (tx << 2);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstX), "l"(srcX));
        }
        uint32_t dstW0 = __cvta_generic_to_shared(&ws[st][ty][tx << 2]);
        uint32_t dstW1 = __cvta_generic_to_shared(&ws[st][ty + 16][tx << 2]);
        const float* srcW0 = wNN + size_t(kb + ty) * n + col;
        const float* srcW1 = wNN + size_t(kb + ty + 16) * n + col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW0), "l"(srcW0));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW1), "l"(srcW1));
        asm volatile("cp.async.commit_group;\n" ::);
    };

    int nTiles = k >> 5;
    issue(0, 0);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int t = 0; t < nTiles; ++t) {
        int st = t & 1;
        if (t + 1 < nTiles) issue(st ^ 1, t + 1);
        #pragma unroll
        for (int z = 0; z < 32; ++z) {
            float xv = xs[st][ty][z];
            float4 wv = *reinterpret_cast<const float4*>(&ws[st][z][tx << 2]);
            acc0 += xv * wv.x;
            acc1 += xv * wv.y;
            acc2 += xv * wv.z;
            acc3 += xv * wv.w;
        }
        if (t + 1 < nTiles) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
    }

    if (rowValid) {
        float4 v = make_float4(acc0, acc1, acc2, acc3);
        if constexpr (ActMode != 2) {
            if (bias) v = add4(v, *reinterpret_cast<const float4*>(bias + col));
        }
        if constexpr (ActMode == 1) {
            if (preOut) *reinterpret_cast<float4*>(preOut + outRowOff + col) = v;
            v = make_float4(silu(v.x), silu(v.y), silu(v.z), silu(v.w));
        } else if constexpr (ActMode == 2) {
            float4 p = *reinterpret_cast<const float4*>(preIn + outRowOff + col);
            v = make_float4(v.x * siluGrad(p.x), v.y * siluGrad(p.y),
                            v.z * siluGrad(p.z), v.w * siluGrad(p.w));
        }
        *reinterpret_cast<float4*>(out + outRowOff + col) = v;
    }
}

// 4-way in-block K-split 16 x 32 x 32 NN GEMM for small-M, large-K projections
// (block.scalar backward: M=27, K=512 or 256, N=128). 512 threads, 27.6 KB static smem,
// deterministic shared-memory tree reduction, 0 workspace, 1 launch.
__global__ void smallLinearSplitK4Fast(int rows, int n, int k,
                                       const float* __restrict__ input,
                                       const float* __restrict__ wNN,
                                       const float* __restrict__ bias,
                                       float* __restrict__ out) {
    int tx = threadIdx.x, ty = threadIdx.y, ks = threadIdx.z;
    int r = (blockIdx.y << 4) + ty;
    bool rowValid = r < rows;
    int col = (blockIdx.x << 5) + (tx << 2);
    size_t inRowOff = size_t(r) * k;
    size_t outRowOff = size_t(r) * n;

    __shared__ __align__(16) float xs[4][16][36];
    __shared__ __align__(16) float ws[4][32][36];
    if (!rowValid)
        *reinterpret_cast<float4*>(&xs[ks][ty][tx << 2]) = make_float4(0.f, 0.f, 0.f, 0.f);

    int tilesPerSlice = k >> 7;
    int tBeg = ks * tilesPerSlice;
    int tEnd = tBeg + tilesPerSlice;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int t = tBeg; t < tEnd; ++t) {
        int kb = t << 5;
        if (rowValid) {
            uint32_t dstX = __cvta_generic_to_shared(&xs[ks][ty][tx << 2]);
            const float* srcX = input + inRowOff + kb + (tx << 2);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstX), "l"(srcX));
        }
        uint32_t dstW0 = __cvta_generic_to_shared(&ws[ks][ty][tx << 2]);
        uint32_t dstW1 = __cvta_generic_to_shared(&ws[ks][ty + 16][tx << 2]);
        const float* srcW0 = wNN + size_t(kb + ty) * n + col;
        const float* srcW1 = wNN + size_t(kb + ty + 16) * n + col;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW0), "l"(srcW0));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dstW1), "l"(srcW1));
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        #pragma unroll
        for (int z = 0; z < 32; ++z) {
            float xv = xs[ks][ty][z];
            float4 wv = *reinterpret_cast<const float4*>(&ws[ks][z][tx << 2]);
            acc0 += xv * wv.x;
            acc1 += xv * wv.y;
            acc2 += xv * wv.z;
            acc3 += xv * wv.w;
        }
        __syncthreads();
    }
    *reinterpret_cast<float4*>(&xs[ks][ty][tx << 2]) = make_float4(acc0, acc1, acc2, acc3);
    __syncthreads();
    if (ks == 0 && rowValid) {
        float4 v0 = *reinterpret_cast<const float4*>(&xs[0][ty][tx << 2]);
        float4 v1 = *reinterpret_cast<const float4*>(&xs[1][ty][tx << 2]);
        float4 v2 = *reinterpret_cast<const float4*>(&xs[2][ty][tx << 2]);
        float4 v3 = *reinterpret_cast<const float4*>(&xs[3][ty][tx << 2]);
        float4 sum = add4(add4(v0, v1), add4(v2, v3));
        if (bias) sum = add4(sum, *reinterpret_cast<const float4*>(bias + col));
        *reinterpret_cast<float4*>(out + outRowOff + col) = sum;
    }
}

// Single-warp-per-atom dot product for head[2] energy projection (c == 128).
__global__ void headEnergyDotFast(int n, int c, const float* __restrict__ x,
                                  const float* __restrict__ w, const float* __restrict__ bias,
                                  float* __restrict__ out) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 4 + warp;
    if (r >= n) return;
    int c4 = c >> 2;
    float acc = 0.f;
    if (lane < c4) {
        float4 xv = reinterpret_cast<const float4*>(x + size_t(r) * c)[lane];
        float4 wv = reinterpret_cast<const float4*>(w)[lane];
        acc = xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    acc = warpDownSum32(acc);
    if (lane == 0) out[r] = acc + (bias ? bias[0] : 0.f);
}

// Fused Seed + head[2] backward + SiLU backward: out[r, j] = scale * w2[j] * siluGrad(gates[r, j]).
__global__ void headBackSeedActFast(int n, int c, float scale, const float* __restrict__ w2,
                                    const float* __restrict__ gates, float* __restrict__ out) {
    int c4 = c >> 2;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(n) * c4) return;
    int ch4 = int(idx % c4);
    float4 wv = reinterpret_cast<const float4*>(w2)[ch4];
    float4 gv = reinterpret_cast<const float4*>(gates)[idx];
    reinterpret_cast<float4*>(out)[idx] = make_float4(
        (scale * wv.x) * siluGrad(gv.x),
        (scale * wv.y) * siluGrad(gv.y),
        (scale * wv.z) * siluGrad(gv.z),
        (scale * wv.w) * siluGrad(gv.w));
}

// Register-cached head RMSNorm backward where dy is non-zero only on l == 0 (dy0[n, 128]).
// Eliminates cudaMemsetAsync(a.delta) + Scalar scatter + reading 96% zero delta entries.
template<int Ldeg>
__global__ void normalizeLHeadBackFast(Norm weights, const float* __restrict__ x,
                                       const float* __restrict__ dy0, float* __restrict__ y) {
    constexpr int H = (Ldeg + 1) * (Ldeg + 1);
    constexpr int w4 = H * 32;
    constexpr int MaxV = (w4 + 255) / 256;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    size_t base = size_t(row) * H * 128;
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    float4* y4 = reinterpret_cast<float4*>(y + base);
    const float4* gamma4 = reinterpret_cast<const float4*>(weights.gamma);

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
    __shared__ float shSq[8], shP, shA;
    if (lane == 0) shSq[warp] = sq;
    __syncthreads();
    float totSq = (shSq[0] + shSq[1]) + (shSq[2] + shSq[3]) + (shSq[4] + shSq[5]) + (shSq[6] + shSq[7]);
    float inv = 1.f / sqrtf(1.e-5f + totSq / float((Ldeg + 1) * 128));

    float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp == 0) {
        float4 d = reinterpret_cast<const float4*>(dy0 + size_t(row) * 128)[lane];
        float4 g = gamma4[lane];
        a0 = make_float4(d.x * g.x, d.y * g.y, d.z * g.z, d.w * g.w);
        float psum = warpDownSum32(a0.x * xv[0].x + a0.y * xv[0].y + a0.z * xv[0].z + a0.w * xv[0].w);
        float asum = warpDownSum32(a0.x + a0.y + a0.z + a0.w);
        if (lane == 0) {
            shP = psum * inv * inv / float((Ldeg + 1) * 128);
            shA = asum * (1.f / 128.f);
        }
    }
    __syncthreads();
    float proj = shP;
    float avg = shA;
    #pragma unroll
    for (int p = 0; p < MaxV; ++p) {
        int idx = tid + p * 256;
        if (idx < w4) {
            int h = idx >> 5;
            int l = degree(h);
            float4 u = xv[p];
            float s = proj / float(2 * l + 1);
            if (p == 0 && warp == 0) {
                y4[idx] = make_float4(inv * (a0.x - avg - u.x * s), inv * (a0.y - avg - u.y * s),
                                      inv * (a0.z - avg - u.z * s), inv * (a0.w - avg - u.w * s));
            } else {
                y4[idx] = make_float4(-inv * u.x * s, -inv * u.y * s,
                                      -inv * u.z * s, -inv * u.w * s);
            }
        }
    }
}

// Single-block 3-warp Balance for UMA-S (L == 2, n <= 32): zero barriers, zero smem.
__global__ void balanceSmallN(int n, int w, float* __restrict__ x, float target) {
    int ch = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float v = lane < n ? x[size_t(lane) * w + ch] : 0.f;
    float mean = (warpSum32(v) - target) / n;
    if (lane < n) x[size_t(lane) * w + ch] = v - mean;
}

}
