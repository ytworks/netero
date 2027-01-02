#include "model.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace netero {
namespace {
using Matrix = std::vector<float>;
using Names = std::vector<std::string>;

void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("Invalid UMA model: " + reason);
}

// NETUMA02 is little-endian. Read a fixed schema and validate every extent
// against the selected architecture before allocating any tensor storage.
class Reader {
    std::ifstream input;
    uint64_t remaining;
    uint32_t records = 0;

    void bytes(void* to, size_t size) {
        check(size <= remaining && (size == 0 || input.read(static_cast<char*>(to), size)),
              "truncated file");
        remaining -= size;
    }

    void floats(float* to, size_t count, const std::string& name) {
        bytes(to, count * sizeof(float));
        if (!std::all_of(to, to + count, [](float value) { return std::isfinite(value); }))
            check(false, "nonfinite tensor " + name);
    }

public:
    explicit Reader(const std::string& path) : input(path, std::ios::binary | std::ios::ate) {
        const uint16_t one = 1;
        check(*reinterpret_cast<const unsigned char*>(&one) == 1, "little-endian host required");
        check(input.good() && input.tellg() >= 0, "cannot open " + path);
        remaining = uint64_t(input.tellg());
        input.seekg(0);
        char magic[8];
        bytes(magic, sizeof(magic));
        check(std::string(magic, 8) == "NETUMA02", "expected NETUMA02, reconvert original checkpoint");
    }

    template<class T> T read() {
        T value;
        bytes(&value, sizeof(value));
        return value;
    }

    std::string text() {
        auto n = read<uint32_t>();
        check(n <= 256, "name length");
        std::string value(n, 0);
        bytes(value.data(), n);
        return value;
    }

    void startTensors() { records = read<uint32_t>(); }

    void finish() const {
        check(records == 0 && remaining == 0, "missing or unhandled tensors / trailing data");
    }

    // All dimensions are derived from the whitelisted family, not file lengths.
    size_t tensor(const std::string& name, std::initializer_list<int> dims) {
        check(records > 0 && text() == name, "expected tensor " + name);
        --records;
        check(read<uint32_t>() == dims.size(), "rank of " + name);
        size_t count = 1;
        for (int d : dims) {
            check(read<uint32_t>() == uint32_t(d), "extent of " + name);
            count *= d;
        }
        uint64_t size = read<uint64_t>();
        check(size == count * sizeof(float) && size <= remaining, "payload size of " + name);
        return count;
    }

    Matrix matrix(const std::string& name, std::initializer_list<int> dims) {
        Matrix value(tensor(name, dims));
        floats(value.data(), value.size(), name);
        return value;
    }

    // No copy of the original expert stack survives initialization. Biases
    // are shared and read separately. Retain the original real/imag row order.
    Matrix mix(const std::string& name, const Matrix& alpha, int out, int in) {
        tensor(name, {int(alpha.size()), out, in});
        Matrix result(size_t(out) * in, 0);
        Matrix part(std::min<size_t>(result.size(), 65536));
        for (float a : alpha) {
            for (size_t j = 0; j < result.size(); j += part.size()) {
                size_t count = std::min(part.size(), result.size() - j);
                floats(part.data(), count, name);
                for (size_t p = 0; p < count; ++p) result[j+p] += a * part[p];
            }
        }
        check(std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }),
              "MoLE overflow in " + name);
        return result;
    }
};

void constants(Reader& r, const Names& tasks, int index, Model& model) {
    check(r.read<uint32_t>() == tasks.size(), "task count");
    for (int t = 0; t < int(tasks.size()); ++t) {
        check(r.text() == tasks[t], "task order");
        double scale = r.read<double>(), mean = r.read<double>();
        check(scale > 0 && std::isfinite(scale) && std::isfinite(mean), "normalization");
        auto count = r.read<uint32_t>();
        check(count && count <= 99, "element reference count");
        std::array<double, 100> refs;
        refs.fill(std::numeric_limits<double>::quiet_NaN());
        for (unsigned i = 0; i < count; ++i) {
            auto z = r.read<uint32_t>();
            double energy = r.read<double>();
            check(z && z < refs.size() && std::isnan(refs[z]) && std::isfinite(energy),
                  "duplicate or invalid element reference");
            refs[z] = energy;
        }
        if (t == index) {
            model.scale = scale;
            model.offset = mean;
            for (int z : model.z) model.offset += refs[z];
            check(std::isfinite(model.offset), "missing element reference for task " + tasks[t]);
        }
        // 101 denotes a charge-independent table. Per-element tables specify
        // either individual charge states or this wildcard, never both.
        auto entries = r.read<uint32_t>();
        check(entries <= 99 * 201 && (!entries || model.l == 4), "isolated atom table");
        int prevZ = 0, prevQ = 0;
        for (unsigned i = 0; i < entries; ++i) {
            int z = r.read<int32_t>(), q = r.read<int32_t>();
            float energy = r.read<float>();
            check(z > 0 && z < 100 && q >= -100 && q <= 101 && std::isfinite(energy)
                  && (z > prevZ || (z == prevZ && q > prevQ && q != 101)),
                  "isolated atom lookup key or energy");
            prevZ = z;
            prevQ = q;
            if (t == index && model.isolatedLookup && z == model.z[0]
                && (q == 101 || q == model.charge)) {
                model.isolatedAvailable = true;
                model.isolatedEnergy = energy;
            }
        }
    }
}

Matrix denseSilu(Reader& r, const std::string& name, const Matrix& input, int out) {
    Matrix w = r.matrix(name + ".weight", {out, int(input.size())});
    Matrix b = r.matrix(name + ".bias", {out});
    for (int row = 0; row < out; ++row) {
        float sum = 0;
        for (size_t i = 0; i < input.size(); ++i) sum += input[i] * w[row*input.size()+i];
        sum += b[row];
        check(std::isfinite(sum), "overflow in " + name);
        b[row] = sum / (1.f + std::exp(-sum));
    }
    return b;
}

void condition(Reader& r, const Names& tasks, int index, int experts, Model& model) {
    const int c = model.c;
    Matrix csd(3*c);
    auto copyRow = [&](const Matrix& table, int row, int slot) {
        std::copy_n(table.begin() + row*c, c, csd.begin() + slot*c);
    };
    copyRow(r.matrix("backbone.charge_embedding.rand_emb.weight", {201, c}), model.charge + 100, 0);
    copyRow(r.matrix("backbone.spin_embedding.rand_emb.weight", {101, c}), model.spin, 1);
    for (int i = 0; i < int(tasks.size()); ++i) {
        auto name = "backbone.dataset_embedding.dataset_emb_dict." + tasks[i] + ".weight";
        auto value = r.matrix(name, {1, c});
        if (i == index) copyRow(value, 0, 2);
    }
    model.csd = denseSilu(r, "backbone.mix_csd", csd, c);
    Matrix elements = r.matrix("backbone.composition_embedding.weight", {100, c});
    Matrix input(2*c);
    for (int z : model.z)
        for (int i = 0; i < c; ++i) input[i] += elements[z*c+i];
    for (int i = 0; i < c; ++i) input[i] /= model.n;
    std::copy(model.csd.begin(), model.csd.end(), input.begin()+c);
    for (int layer : {0, 2, 4})
        input = denseSilu(r, "backbone.routing_mlp." + std::to_string(layer), input,
                          layer == 4 ? experts : 2*experts);
    float max = *std::max_element(input.begin(), input.end()), sum = 0;
    for (float& value : input) {
        value = std::exp(value - max);
        sum += value;
    }
    // FAIR-Chem adds its floor after softmax, without renormalizing it.
    for (float value : input) model.alpha.push_back(value / sum + 0.005f);
}

} // namespace

Model::Model(const std::string& path, const std::vector<int>& atoms, const std::string& task,
             int charge, int spin) : charge(charge), spin(spin), z(atoms) {
    check(!z.empty() && z.size() <= 10000000, "atom count");
    for (int atom : z) check(atom >= 1 && atom < 100, "atomic number outside 1..99");
    check(charge >= -100 && charge <= 100 && spin >= 0 && spin <= 100, "charge or spin");
    n = int(z.size());
    Reader r(path);
    const auto family = r.text();
    const bool small = family == "uma-s-1p2p1";
    check(small || family == "uma-m-1p1", "family");
    check(r.text() == "c08e91316ec1cf4ded774442c5518e7fa7635506", "FAIR-Chem revision");
    const std::string checkpoint = r.text();
    check(checkpoint.empty() || (checkpoint.size() == 64 &&
          checkpoint.find_first_not_of("0123456789abcdef") == std::string::npos), "checkpoint digest");
    l = r.read<int32_t>();
    layers = r.read<int32_t>();
    c = r.read<int32_t>();
    int k = r.read<int32_t>();
    basis = r.read<int32_t>();
    maxNeighbors = r.read<int32_t>();
    cutoff = r.read<float>();
    check(l == (small ? 2 : 4) && layers == (small ? 4 : 10)
          && ((c == 128 && k == (small ? 64 : 32) && basis == (small ? 32 : 128))
          || (c == 8 && k == 4 && basis == 8)), "architecture");
    check(cutoff == 6.f && maxNeighbors == 300, "cutoff or max neighbors");
    const Names tasks = small ? Names{"oc20", "oc22", "oc25", "odac", "omat", "omc", "omol"}
                              : Names{"oc20", "odac", "omat", "omc", "omol"};
    auto found = std::find(tasks.begin(), tasks.end(), task);
    check(found != tasks.end(), "unsupported task " + task);
    const int index = int(found - tasks.begin());
    isolatedLookup = n == 1 && !small;
    constants(r, tasks, index, *this);
    r.startTensors();
    condition(r, tasks, index, k, *this);

    auto read = [&](const std::string& name, std::initializer_list<int> dims) {
        tensors.emplace(name, r.matrix(name, dims));
    };
    auto linear = [&](const std::string& path, int out, int in) {
        read(path + ".weight", {out, in});
        read(path + ".bias", {out});
    };
    auto radial = [&](const std::string& path, int out) {
        linear(path + ".net.0", c, basis + 2*c);
        linear(path + ".net.3", c, c);
        linear(path + ".net.6", out, c);
        for (int i : {1, 4}) {
            auto prefix = path + ".net." + std::to_string(i);
            read(prefix + ".weight", {c});
            read(prefix + ".bias", {c});
        }
    };
    auto rms = [&](const std::string& path) {
        read(path + ".affine_weight", {l+1, c});
        read(path + ".affine_bias", {c});
    };
    for (std::string name : {"sphere", "source", "target"})
        read("backbone." + name + "_embedding.weight", {100, c});
    radial("backbone.edge_degree_embedding.rad_func", (l+1)*c);
    for (int i = 0; i < layers; ++i) {
        const std::string block = "backbone.blocks." + std::to_string(i);
        rms(block + ".norm_1");
        rms(block + ".norm_2");
        for (int j : {1, 2}) {
            const auto conv = block + ".edge_wise.so2_conv_" + std::to_string(j);
            const int in = j == 1 ? 2*c : c;
            if (j == 1) radial(conv + ".rad_func", 3*l*in);
            for (int m = 0; m <= 2; ++m) {
                const auto fc = conv + (m ? ".so2_m_conv." + std::to_string(m-1) + ".fc" : ".fc_m0");
                const int levels = l+1-m;
                const int out = (m ? 2*levels : levels + (j == 1 ? l : 0))*c;
                tensors.emplace(fc + ".weights", r.mix(fc + ".weights", alpha, out, levels*in));
                if (!m) read(fc + ".bias", {out});
            }
        }
        linear(block + ".atom_wise.scalar_mlp.0", l*c, c);
        for (int j : {1, 2}) {
            const auto path = block + ".atom_wise.so3_linear_" + std::to_string(j);
            read(path + ".weight", {l+1, c, c});
            read(path + ".bias", {c});
        }
    }
    rms("backbone.norm");
    for (int i : {0, 2, 4}) {
        int out = i == 4 ? 1 : c;
        const auto head = "output_heads.energyandforcehead.head.energy_block." + std::to_string(i);
        if (small) {
            const auto name = head + ".weights";
            auto all = r.matrix(name, {int(tasks.size()), out, c});
            auto row = all.begin() + index * out * c;
            tensors.emplace(name, Matrix(row, row + out*c));
            read(head + ".bias", {out});
        } else {
            linear(head, out, c);
        }
    }
    r.finish();
}

} // namespace netero
