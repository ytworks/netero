#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace netero {
enum Opcode { Constant, EdgeFeatures, Linear, Add, Multiply, Silu, Sigmoid, Slice,
              Concat, LayerNorm, RmsNorm, Gather, Scatter, Balance, Gate };

struct Op {
    uint32_t code, edge, width, a, b, p, q, count;
    float coeff;
};
struct Instruction : Op {
    std::vector<float> weights;
};
struct Spec {
    int n, l, c, maxNeighbors;
    float cutoff;
};
struct Model : Spec {
    double scale, offset;
    std::vector<Instruction> ops;
    Model(const std::string&, const std::vector<int>&, const std::string&, int, int);
};
struct Layout {
    // Offsets into a common arena of floats. Linear intermediates can die
    // immediately after their last read when computing a forward pass.
    std::vector<size_t> value, grad;
    std::vector<std::vector<int>> clear;
    std::vector<int> recompute;
    size_t size;
    Layout(const Model&, size_t capacity, bool forces);
};
}
