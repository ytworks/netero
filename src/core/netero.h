#pragma once
#include <memory>
#include <string>
#include <vector>

namespace netero {
// Each Context owns an Engine. Inputs use angstroms, eV and row-major box vectors.
class Engine {
    struct Impl;
    std::unique_ptr<Impl> state;
public:
    Engine(const std::string&, const std::vector<int>&, const std::string&, int, int, int chunkSize=4096,
           int geometryCacheMiB=256);
    ~Engine();
    double evaluate(const double* xyz, const double* box, double* forces);
    size_t edges() const;
    size_t rebuilds() const;
    size_t geometryCacheBytes() const;
    int geometryCachedChunks() const;
    long long geometryBuildCount() const;
    long long geometryReuseCount() const;
    // Diagnostics are opt-in. The caller receives rows in native (node or edge) order.
    void trace(const std::string& directory);
};
}
