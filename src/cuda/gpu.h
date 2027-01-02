#pragma once
#include <memory>
#include <string>
#include <vector>

namespace netero {
class GpuEngine {
    struct Impl;
    std::unique_ptr<Impl> state;
public:
    GpuEngine(const std::string&, const std::vector<int>&, const std::string&, int, int,
              void* stream, bool graph, const std::string& backend,
              const std::string& mathMode, int chunkSize, int geometryCacheMiB);
    ~GpuEngine();
    void checkCompletion() const;
    double evaluate(const float* xyz, const float* box, float* forces, void* stream, bool energy, const float* hostBox);
    long long captures() const;
    long long replays() const;
    long long recaptures() const;
    long long fallbacks() const;
    long long separateBiasCount() const;
    long long geometryCacheBytes() const;
    long long geometryCachedChunks() const;
    long long geometryBuildCount() const;
    long long geometryReuseCount() const;
    long long syncs() const;
    long long edges() const;
    std::string edgeCheckpointing() const;
    std::string gemmPlanSummary() const;
    const int* deviceFailure() const;
};
}
