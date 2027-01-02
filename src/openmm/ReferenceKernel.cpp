#include "UmaKernel.h"
#include "netero.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/reference/ReferencePlatform.h"
#include <memory>
#include <mutex>

using namespace OpenMM;

namespace netero {
void registerUmaProxy();

class ReferenceUmaKernel final : public UmaKernel {
public:
    using UmaKernel::UmaKernel;

    void initialize(const System&, const UmaForce& force) override {
        if (force.getMathMode() != "fp32")
            throw OpenMMException("Reference supports fp32 only. Explicit tf32 or ozaki requires CUDA cuBLASLt.");
        for (int i = 0; i < force.getNumParticles(); ++i)
            particles.push_back(force.getParticle(i));
        periodic = force.usesPeriodicBoundaryConditions();
        xyz.resize(3 * particles.size());
        gradients.resize(xyz.size());
        engine = std::make_unique<Engine>(force.getModelPath(), force.getAtomicNumbers(),
                                          force.getTask(), force.getCharge(), force.getSpin(),
                                          force.getChunkSize(), force.getGeometryCacheMiB());
    }

    double execute(ContextImpl& context, bool forces, bool energy) override {
        auto* data = static_cast<ReferencePlatform::PlatformData*>(context.getPlatformData());
        for (size_t i = 0; i < particles.size(); ++i) {
            const Vec3& position = (*data->positions)[particles[i]];
            for (int d = 0; d < 3; ++d)
                xyz[3*i+d] = position[d] * lengthScale;
        }
        double cell[9];
        if (periodic) {
            for (int i = 0; i < 3; ++i)
                for (int d = 0; d < 3; ++d)
                    cell[3*i+d] = data->periodicBoxVectors[i][d] * lengthScale;
        }
        // Engine returns F = -dE/dr. Virtual-site contributions stay on their
        // sites until OpenMM redistributes the sum of all forces to parents.
        double value = engine->evaluate(xyz.data(), periodic ? cell : nullptr,
                                        forces ? gradients.data() : nullptr);
        if (forces) {
            for (size_t i = 0; i < particles.size(); ++i)
                for (int d = 0; d < 3; ++d)
                    (*data->forces)[particles[i]][d] += gradients[3*i+d] * forceScale;
        }
        return energy ? value * energyScale : 0;
    }

    long long captures() const override { return 0; }
    long long replays() const override { return 0; }
    long long recaptures() const override { return 0; }
    long long fallbacks() const override { return 0; }
    long long separateBiasCount() const override { return 0; }
    long long geometryCacheBytes() const override {
        return static_cast<long long>(engine->geometryCacheBytes());
    }
    long long geometryCachedChunks() const override { return engine->geometryCachedChunks(); }
    long long geometryBuildCount() const override { return engine->geometryBuildCount(); }
    long long geometryReuseCount() const override { return engine->geometryReuseCount(); }
    long long syncs() const override { return 0; }
    long long edges() const override { return static_cast<long long>(engine->edges()); }
    std::string edgeCheckpointing() const override { return "recompute_per_chunk"; }
    std::string gemmPlanSummary() const override { return "backend=reference;math=fp32;ozaki_plans=0;batched_plans=0"; }
    int reordered(const UmaForce&) const override { return 0; }

private:
    bool periodic;
    std::vector<int> particles;
    std::vector<double> xyz, gradients;
    std::unique_ptr<Engine> engine;
};

class ReferenceUmaFactory final : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl&) const override {
        if (name != UmaKernel::Name())
            throw OpenMMException("Unknown UMA kernel: " + name);
        return new ReferenceUmaKernel(name, platform);
    }
};

} // namespace netero

extern "C" void registerPlatforms() {}

extern "C" void registerKernelFactories() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (Platform::getOpenMMVersion() != "8.6.1")
            throw OpenMMException("Netero requires OpenMM 8.6.1");
        netero::registerUmaProxy();
        Platform::getPlatformByName("Reference").registerKernelFactory(
            netero::UmaKernel::Name(), new netero::ReferenceUmaFactory());
    });
}
