#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define OZ_HD __host__ __device__
#else
#define OZ_HD
#endif

namespace netero::cuda_native {

OZ_HD inline int ozRoundInt(float v) {
#ifdef __CUDA_ARCH__
    return __float2int_rn(v);
#else
    return static_cast<int>(std::nearbyintf(v));
#endif
}

OZ_HD inline float ozPow2(int exp2) {
    uint32_t bits = uint32_t(exp2 + 127) << 23;
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

OZ_HD inline float ozRowScale(float rowMax, int& ex) {
    ex = 0;
    float scale = 0.5f;
    if (rowMax > 0.f && std::isfinite(rowMax)) {
        ex = std::ilogbf(rowMax) + 1;
        scale = std::ldexp(1.f, -(ex + 1));
        if (rowMax * scale >= 126.f / 256.f) {
            ++ex;
            scale *= 0.5f;
        }
    } else if (!std::isfinite(rowMax)) {
        scale = 0.f;
    }
    return scale;
}

OZ_HD inline int8_t ozSplitByte(float u, int8_t& q1, int8_t& q2) {
    int i0 = ozRoundInt(u * 256.f);
    float r1 = u - float(i0) * (1.f / 256.f);
    int i1 = ozRoundInt(r1 * 65536.f);
    float r2 = r1 - float(i1) * (1.f / 65536.f);
    int i2 = ozRoundInt(r2 * 16777216.f);
    if (i2 == 128) { i1 += 1; i2 = -128; }
    if (i1 == 128) { i0 += 1; i1 = -128; }
    q1 = int8_t(i1);
    q2 = int8_t(i2);
    return int8_t(i0);
}

// Pure-FP32 recombination of (s0*2^-16 + s1*2^-24 + s2*2^-32 + s3*2^-40 + s4*2^-48) * 2^exp2.
// Splits s0 and m1 at 8-bit boundaries so every intermediate fits exactly in FP32 (0 FP64 ops).
// Uses IEEE bit-exact power-of-2 multiply for normal exponents (avoids slow ldexpf call).
OZ_HD inline float ozCombineF32(int32_t s0, int32_t s1, int32_t s2, int32_t s3, int32_t s4, int exp2) {
    int32_t s0_hi = s0 >> 8;
    int32_t s0_lo = s0 - (s0_hi << 8);
    int32_t m1 = (s0_lo << 8) + s1;
    int32_t m1_hi = m1 >> 8;
    int32_t m1_lo = m1 - (m1_hi << 8);
    int32_t m2 = (m1_lo << 8) + s2;
    float v = float(s0_hi) * (1.f / 256.f)
            + (float(m1_hi) * (1.f / 65536.f)
            + (float(m2) * (1.f / 4294967296.f)
            + (float(s3) * (1.f / 1099511627776.f)
            + float(s4) * (1.f / 281474976710656.f))));
    if (exp2 >= -126 && exp2 <= 127)
        return v * ozPow2(exp2);
    return std::ldexp(v, exp2);
}

}
