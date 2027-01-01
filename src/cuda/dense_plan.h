#pragma once
#include <stdexcept>

namespace netero::cuda_native {
enum class LtRoute {Plain, FusedBias, SeparateBias, Tiles};

// Each attempt creates a fresh descriptor and exercises the chosen algorithm
// outside graph capture. Only an unsupported plan returns false. Exceptions
// (e.g. an allocation failure) must not be mistaken for unsupported shapes.
template<class Attempt>
LtRoute selectLtPlan(bool bias,bool forceSeparate,bool tf32,Attempt attempt) {
    if (bias && !forceSeparate && attempt(true)) return LtRoute::FusedBias;
    if (attempt(false)) return bias?LtRoute::SeparateBias:LtRoute::Plain;
    if (tf32) throw std::runtime_error("no cuBLASLt TF32 algorithm for shape");
    return LtRoute::Tiles;
}
}
