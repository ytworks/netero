#pragma once
#include <stdexcept>

namespace netero::cuda_native {
struct DeviceOutOfMemory : std::runtime_error {
    DeviceOutOfMemory():std::runtime_error("UMA CUDA: insufficient device memory for workspace") {}
};

// Only retry an allocation error, and only if there is optional storage
// to reclaim. A second failure leaves the old working tile usable.
template<class Build,class Release>
auto growWorkspace(bool cached,Build build,Release release) {
    try {return build();}
    catch (const DeviceOutOfMemory&) {
        if (!cached) throw;
        release();
        return build();
    }
}
}
