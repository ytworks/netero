#pragma once

#include "UmaForce.h"
#include "openmm/KernelImpl.h"
#include "openmm/internal/ContextImpl.h"

namespace netero {

// OpenMM-ML 1.9 asepotential.py uses 1 / (ase.units.kJ / ase.units.mol)
// with the default ASE CODATA 2014 constants.
constexpr double energyScale = 96.48533288249877;
constexpr double lengthScale = 10.0;
constexpr double forceScale = energyScale * lengthScale;

class UmaKernel : public OpenMM::KernelImpl {
public:
    static std::string Name() { return "NeteroCalcUmaForce"; }
    using OpenMM::KernelImpl::KernelImpl;
    virtual void initialize(const OpenMM::System& system, const UmaForce& force) = 0;
    virtual double execute(OpenMM::ContextImpl& context, bool forces, bool energy) = 0;
    virtual long long captures() const = 0;
    virtual long long replays() const = 0;
    virtual long long recaptures() const = 0;
    virtual long long fallbacks() const = 0;
    virtual long long separateBiasCount() const = 0;
    virtual long long geometryCacheBytes() const = 0;
    virtual long long geometryCachedChunks() const = 0;
    virtual long long geometryBuildCount() const = 0;
    virtual long long geometryReuseCount() const = 0;
    virtual long long syncs() const = 0;
    virtual long long edges() const = 0;
    virtual std::string edgeCheckpointing() const = 0;
    virtual std::string gemmPlanSummary() const = 0;
    virtual int reordered(const UmaForce& force) const = 0;
};

} // namespace netero
