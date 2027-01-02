#pragma once

#include "openmm/Force.h"
#include <string>
#include <vector>

namespace netero {

// A NETUMA02 file can be reused with different compositions and conditions.
// The selection and inference settings below are fixed for each force.
class UmaForce final : public OpenMM::Force {
public:
    UmaForce(const std::string& modelPath, const std::vector<int>& atomicNumbers,
             const std::vector<int>& particles, const std::string& task, int charge,
             int spin, bool periodic, bool graph = true, const std::string& backend = "cublaslt",
             const std::string& sha256 = "", const std::string& mathMode = "fp32",
             int chunkSize = 4096, int geometryCacheMiB = 256);

    const std::string& getModelPath() const { return path; }
    const std::string& getModelSha256() const { return digest; }
    const std::string& getTask() const { return task; }
    const std::string& getBackend() const { return backend; }
    const std::string& getMathMode() const { return mathMode; }
    int getChunkSize() const { return chunkSize; }
    int getGeometryCacheMiB() const { return geometryCacheMiB; }
    int getCharge() const { return charge; }
    int getSpin() const { return spin; }
    bool usesPeriodicBoundaryConditions() const override { return periodic; }
    bool getUseGraph() const { return graph; }
    int getNumParticles() const { return static_cast<int>(particles.size()); }
    int getParticle(int index) const { return particles.at(index); }
    int getAtomicNumber(int index) const { return atomicNumbers.at(index); }
    const std::vector<int>& getAtomicNumbers() const { return atomicNumbers; }

    long long getGraphCaptures(OpenMM::Context& context) const;
    long long getGraphReplays(OpenMM::Context& context) const;
    long long getGraphRecaptures(OpenMM::Context& context) const;
    // Cumulative plan counts. These are not kernel invocation counters.
    long long getFallbackCount(OpenMM::Context& context) const;
    long long getSeparateBiasCount(OpenMM::Context& context) const;
    // Geometry diagnostics. Bytes count extra allocations only.
    // Chunks, builds and reuses refer to the last evaluation.
    long long getGeometryCacheBytes(OpenMM::Context& context) const;
    long long getGeometryCachedChunks(OpenMM::Context& context) const;
    long long getGeometryBuildCount(OpenMM::Context& context) const;
    long long getGeometryReuseCount(OpenMM::Context& context) const;
    long long getHostSyncCount(OpenMM::Context& context) const;
    long long getEdgeCount(OpenMM::Context& context) const;
    std::string getEdgeCheckpointing(OpenMM::Context& context) const;
    std::string getGemmPlanSummary(OpenMM::Context& context) const;
    int getReorderedParticleCount(OpenMM::Context& context) const;
protected:
    OpenMM::ForceImpl* createImpl() const override;
private:
    std::string path, digest, task, backend, mathMode;
    std::vector<int> atomicNumbers, particles;
    int charge, spin, chunkSize, geometryCacheMiB;
    bool periodic, graph;
};

} // namespace netero
