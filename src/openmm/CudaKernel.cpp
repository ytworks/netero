#include "Adapter.h"
#include "UmaKernel.h"
#include "gpu.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/common/ContextSelector.h"
#include "openmm/cuda/CudaContext.h"
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>

using namespace OpenMM;

namespace netero {
namespace {

template<class T>
T* ptr(CudaArray& array) {
    return reinterpret_cast<T*>(array.getDevicePointer());
}

// OpenMM's molecule sorting can only interchange particles that agree in
// every force. Keep the MM particles separate from each ML element.
struct SelectionInfo final : ComputeForceInfo {
    explicit SelectionInfo(const System& system, const UmaForce& force)
        : elements(system.getNumParticles(), 0) {
        for (int i = 0; i < force.getNumParticles(); ++i)
            elements[force.getParticle(i)] = force.getAtomicNumber(i);
    }
    bool areParticlesIdentical(int a, int b) override { return elements[a] == elements[b]; }
    std::vector<int> elements;
};

struct Workspace {
    Workspace() { check(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming)); }
    ~Workspace() {
        if (recorded)
            cudaEventSynchronize(complete);
        cudaEventDestroy(complete);
    }
    void begin(cudaStream_t stream) {
        if (recorded && stream != previous)
            check(cudaStreamWaitEvent(stream, complete, 0));
    }
    void finish(cudaStream_t stream) {
        check(cudaEventRecord(complete, stream));
        previous = stream;
        recorded = true;
    }
    CudaArray mlSlot, current, xyz, forces, box;
    std::unique_ptr<GpuEngine> engine;
private:
    static void check(cudaError_t status) {
        if (status != cudaSuccess)
            throw OpenMMException(std::string("UMA adapter event: ") + cudaGetErrorString(status));
    }
    cudaEvent_t complete = nullptr;
    cudaStream_t previous = nullptr;
    bool recorded = false;
};

class CudaUmaKernel final : public UmaKernel {
public:
    CudaUmaKernel(const std::string& name, const Platform& platform, CudaContext& cu)
        : UmaKernel(name, platform), cu(cu) {}
    ~CudaUmaKernel() override {
        ContextSelector selector(cu);
        data.reset();
    }
    void initialize(const System& system, const UmaForce& force) override {
        ContextSelector selector(cu);
        total = system.getNumParticles();
        count = force.getNumParticles();
        periodic = force.usesPeriodicBoundaryConditions();
        std::vector<int> slots(total, -1);
        for (int i = 0; i < count; ++i)
            slots[force.getParticle(i)] = i;

        data = std::make_unique<Workspace>();
        data->mlSlot.initialize<int>(cu, total, "umaSlot");
        data->mlSlot.upload(slots);
        data->current.initialize<int>(cu, count, "umaCurrent");
        data->xyz.initialize<float>(cu, count*3, "umaPositions");
        data->forces.initialize<float>(cu, count*3, "umaForces");
        if (periodic)
            data->box.initialize<float>(cu, 9, "umaBox");
        data->engine = std::make_unique<GpuEngine>(
            force.getModelPath(), force.getAtomicNumbers(), force.getTask(), force.getCharge(),
            force.getSpin(), cu.getCurrentStream(), force.getUseGraph(), force.getBackend(),
            force.getMathMode(), force.getChunkSize(), force.getGeometryCacheMiB());
        cu.addForce(new SelectionInfo(system, force));
    }

    double execute(ContextImpl&, bool forces, bool energy) override {
        ContextSelector selector(cu);
        auto stream = cu.getCurrentStream();
        // Include gather and scatter in the workspace lifetime across queue
        // changes. The engine's internal event covers only its own tensors.
        data->begin(stream);
        BoxVectors cell{};
        if (periodic) {
            // Barostat retries and rejected moves can restore a previous box.
            // Always use the current three vectors, including the tilt terms.
            Vec3 vectors[3];
            cu.getPeriodicBoxVectors(vectors[0], vectors[1], vectors[2]);
            for (int i = 0; i < 3; ++i)
                for (int d = 0; d < 3; ++d)
                    cell.angstrom[3*i+d] = static_cast<float>(vectors[i][d] * lengthScale);
        }
        auto* box = periodic ? ptr<float>(data->box) : nullptr;
        auto* xyz = ptr<float>(data->xyz);
        auto* output = forces ? ptr<float>(data->forces) : nullptr;
        auto* current = ptr<int>(data->current);
        double value;
        try {
            gather(total, ptr<int>(cu.getAtomIndexArray()), ptr<int>(data->mlSlot), ptr<void>(cu.getPosq()),
                   cu.getUseMixedPrecision() ? ptr<void>(cu.getPosqCorrection()) : nullptr,
                   cu.getUseDoublePrecision(), cell, current, xyz, box, stream);
            value = data->engine->evaluate(xyz, box, output, stream, energy,
                                            periodic ? cell.angstrom : nullptr);
            if (forces)
                scatter(count, cu.getPaddedNumAtoms(), current, output, forceScale,
                        ptr<unsigned long long>(cu.getForce()), data->engine->deviceFailure(), stream);
        } catch (...) {
            // Gather may already have been submitted on the new stream.
            data->finish(stream);
            throw;
        }
        data->finish(stream);
        return energy ? value * energyScale : 0.0;
    }
    long long captures() const override { return diagnostic(&GpuEngine::captures); }
    long long replays() const override { return diagnostic(&GpuEngine::replays); }
    long long recaptures() const override { return diagnostic(&GpuEngine::recaptures); }
    long long fallbacks() const override { return diagnostic(&GpuEngine::fallbacks); }
    long long separateBiasCount() const override { return diagnostic(&GpuEngine::separateBiasCount); }
    long long geometryCacheBytes() const override { return diagnostic(&GpuEngine::geometryCacheBytes); }
    long long geometryCachedChunks() const override { return diagnostic(&GpuEngine::geometryCachedChunks); }
    long long geometryBuildCount() const override { return diagnostic(&GpuEngine::geometryBuildCount); }
    long long geometryReuseCount() const override { return diagnostic(&GpuEngine::geometryReuseCount); }
    long long syncs() const override { return diagnostic(&GpuEngine::syncs); }
    long long edges() const override { return diagnostic(&GpuEngine::edges); }
    std::string edgeCheckpointing() const override { return diagnosticString(&GpuEngine::edgeCheckpointing); }
    std::string gemmPlanSummary() const override { return diagnosticString(&GpuEngine::gemmPlanSummary); }
    int reordered(const UmaForce& force) const override {
        ContextSelector selector(cu);
        data->engine->checkCompletion();
        const auto& mapping = cu.getAtomIndex();
        int remapped = 0;
        for (int m = 0; m < count; ++m) {
            int i = force.getParticle(m);
            remapped += mapping.at(i) != i;
        }
        return remapped;
    }

private:
    // Explicit counter reads, including host-only counters, acknowledge a
    // pending force-only failure. No such wait occurs on the execute path.
    long long diagnostic(long long (GpuEngine::*query)() const) const {
        ContextSelector selector(cu);
        data->engine->checkCompletion();
        return (data->engine.get()->*query)();
    }
    std::string diagnosticString(std::string (GpuEngine::*query)() const) const {
        ContextSelector selector(cu);
        data->engine->checkCompletion();
        return (data->engine.get()->*query)();
    }
    CudaContext& cu;
    int total, count;
    bool periodic;
    std::unique_ptr<Workspace> data;
};

class CudaUmaFactory final : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        auto* data = static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (name != UmaKernel::Name() || data->contexts.size() != 1)
            throw OpenMMException("UMA requires a single OpenMM CUDA context");
        return new CudaUmaKernel(name, platform, *data->contexts.front());
    }
};

} // namespace
} // namespace netero

extern "C" void registerPlatforms() {}

extern "C" void registerKernelFactories() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (Platform::getOpenMMVersion() != "8.6.1")
            throw OpenMMException("Netero requires OpenMM 8.6.1");
        Platform::getPlatformByName("CUDA").registerKernelFactory(
            netero::UmaKernel::Name(), new netero::CudaUmaFactory());
    });
}
