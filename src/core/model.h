#pragma once

#include <map>
#include <string>
#include <vector>

namespace netero {

struct Spec {
    int n, l, c, maxNeighbors;
    float cutoff;
};

// A model file contains every task, element, and unmerged expert. Construct
// this compact specialization once, using the ordered ML atoms of one Context.
struct Model : Spec {
    int layers, basis, charge, spin;
    bool isolatedLookup = false;
    bool isolatedAvailable = false;
    double isolatedEnergy = 0, scale = 0, offset = 0;
    std::vector<float> csd, alpha;
    std::vector<int> z;
    std::map<std::string, std::vector<float>> tensors;

    Model(const std::string& path, const std::vector<int>& atoms, const std::string& task,
          int charge, int spin);
};

} // namespace netero
