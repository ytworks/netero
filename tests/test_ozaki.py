"""Verify Ozaki 3-slice host/device math on normal and extreme dynamic-range dot products."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


class OzakiMathTests(unittest.TestCase):
    def test_counterexamples_and_normal_dot_product(self):
        with TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'ozaki_math_test'
            subprocess.run(['c++', '-std=c++17', '-O2', '-Isrc/cuda', '-x', 'c++', '-', '-o', str(exe)],
                           check=True, text=True, input=r"""
#include "ozaki_math.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace netero::cuda_native;

static float ozDot(const std::vector<float>& x, const std::vector<float>& w) {
    int k = int(x.size());
    float mxX = 0.f, mxW = 0.f;
    for (int i = 0; i < k; ++i) {
        mxX = std::fmax(mxX, std::fabs(x[i]));
        mxW = std::fmax(mxW, std::fabs(w[i]));
    }
    int exX = 0, exW = 0;
    float scX = ozRowScale(mxX, exX);
    float scW = ozRowScale(mxW, exW);
    int32_t a[3][3] = {};
    for (int i = 0; i < k; ++i) {
        int8_t xq[3], wq[3];
        xq[0] = ozSplitByte(x[i] * scX, xq[1], xq[2]);
        wq[0] = ozSplitByte(w[i] * scW, wq[1], wq[2]);
        for (int p = 0; p < 3; ++p)
            for (int q = 0; q < 3; ++q)
                a[p][q] += int32_t(xq[p]) * int32_t(wq[q]);
    }
    return ozCombineF32(
        a[0][0],
        a[0][1] + a[1][0],
        a[0][2] + a[1][1] + a[2][0],
        a[1][2] + a[2][1],
        a[2][2],
        exX + exW + 2
    );
}

int main() {
    constexpr int K = 2048;

    // Counterexample 2: a22 is the sole non-zero product; must be recovered exactly.
    {
        std::vector<float> x(K, 0.f), w(K, 0.f);
        x[0] = 1024.f; x[2] = 1.f / 64.f;
        w[1] = 1024.f; w[2] = 1.f / 64.f;
        float got = ozDot(x, w);
        float expected = std::ldexp(1.f, -12);
        assert(got == expected);
    }

    // Counterexample 1: 3-slice fixed-point scaling drops entries at 2^-23 relative to rowMax=1.
    // This confirms why Ozaki is never auto-selected in strict math_mode="fp32".
    {
        std::vector<float> x(K, std::ldexp(1.f, -23)), w(K, 1.f);
        x[0] = 1.f;
        w[0] = 0.f;
        float fp32 = 0.f;
        for (int i = 0; i < K; ++i) fp32 += x[i] * w[i];
        float got = ozDot(x, w);
        assert(std::fabs(fp32 - 2047.f * std::ldexp(1.f, -23)) < 1e-9f);
        assert(got == 0.f);
    }

    // Ordinary bounded-range vectors agree with FP64 reference to ~1e-6 relative error.
    {
        std::vector<float> x(K), w(K);
        double ref = 0.0;
        for (int i = 0; i < K; ++i) {
            x[i] = std::sin(0.013f * float(i + 1)) * (1.f + 0.25f * std::cos(0.07f * float(i)));
            w[i] = std::cos(0.019f * float(i + 3)) * 0.1f;
            ref += double(x[i]) * double(w[i]);
        }
        float got = ozDot(x, w);
        assert(std::fabs(double(got) - ref) / std::fabs(ref) < 1e-6);
    }
    return 0;
}
""")
            subprocess.run([str(exe)], check=True)
