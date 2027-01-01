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
              void* stream, bool graph, const std::string& backend);
    ~GpuEngine();
    double evaluate(const float* xyz, const float* box, float* forces, void* stream, bool energy);
    long long captures() const;
    long long replays() const;
    long long recaptures() const;
    long long edges() const;
};
}
