// A CPU-only view of the actual specialized loader, independent of the MD engine.
#include "model.h"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc < 7) throw std::runtime_error("model_probe model output task charge spin z...");
        std::vector<int> z;
        for (int i = 6; i < argc; ++i) z.push_back(std::stoi(argv[i]));
        netero::Model model(argv[1], z, argv[3], std::stoi(argv[4]), std::stoi(argv[5]));
        std::ofstream output(argv[2], std::ios::binary);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        std::cout << std::setprecision(17) << model.n << ' ' << model.layers << ' ' << model.c
                  << ' ' << model.basis << ' ' << model.scale << ' ' << model.offset
                  << ' ' << model.isolatedLookup << ' ' << model.isolatedAvailable
                  << ' ' << model.isolatedEnergy << '\n';
        auto save = [&](const std::string& key, const std::vector<float>& values) {
            std::cout << key << ' ' << values.size() << '\n';
            output.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(float));
        };
        save("alpha", model.alpha);
        save("csd", model.csd);
        for (const auto& [name, values] : model.tensors) save(name, values);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
