#include "dense_plan.h"
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

using namespace netero::cuda_native;

int main() {
    for (bool tf32 : {false, true}) {
        std::vector<bool> calls;
        auto accept=[&](bool fused) {calls.push_back(fused); return true;};
        auto noFused=[&](bool fused) {calls.push_back(fused); return !fused;};
        auto noAlgorithm=[&](bool fused) {calls.push_back(fused); return false;};

        assert(selectLtPlan(true,false,tf32,accept)==LtRoute::FusedBias);
        assert(calls==std::vector<bool>{true});
        calls.clear();
        // Bias on the final energy projection can be unsupported for N=6, n=1.
        assert(selectLtPlan(true,false,tf32,noFused)==LtRoute::SeparateBias);
        assert((calls==std::vector<bool>{true,false}));
        calls.clear();
        assert(selectLtPlan(true,true,tf32,accept)==LtRoute::SeparateBias);
        assert(calls==std::vector<bool>{false});
        calls.clear();
        // Both an input without bias and the coordinate adjoint use a plain GEMM.
        assert(selectLtPlan(false,false,tf32,accept)==LtRoute::Plain);
        assert(calls==std::vector<bool>{false});
        calls.clear();
        bool failed=false;
        try {
            auto route=selectLtPlan(true,false,tf32,noAlgorithm);
            assert(route==LtRoute::Tiles);
        } catch (const std::runtime_error&) {failed=true;}
        assert(failed==tf32);
        assert((calls==std::vector<bool>{true,false}));
        calls.clear();
        try {
            selectLtPlan(true,false,tf32,[&](bool fused)->bool {
                calls.push_back(fused);
                throw std::runtime_error("allocation failed");
            });
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(std::string(error.what())=="allocation failed");
            assert(calls==std::vector<bool>{true});
        }
    }
}
