#include "Adapter.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace netero {
namespace {

template<class Position, bool Mixed>
__global__ void gatherPositions(int n, const int* atomIndex, const int* mlSlot,
                                const Position* posq, const float4* correction, BoxVectors cell,
                                int* current, float* xyz, float* box) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (box && i < 9)
        box[i] = cell.angstrom[i];
    if (i >= n)
        return;
    int m = mlSlot[atomIndex[i]];
    if (m < 0)
        return;
    current[m] = i;
    Position p = posq[i];
    float4 c = Mixed ? correction[i] : make_float4(0, 0, 0, 0);
    // Sum mixed precision parts before the final conversion to FP32 angstroms.
    xyz[3*m]   = static_cast<float>(10.0 * (static_cast<double>(p.x) + c.x));
    xyz[3*m+1] = static_cast<float>(10.0 * (static_cast<double>(p.y) + c.y));
    xyz[3*m+2] = static_cast<float>(10.0 * (static_cast<double>(p.z) + c.z));
}

__global__ void addForces(int count, int padded, const int* current,
                          const float* forces, double scale, unsigned long long* output,
                          const int* failure) {
    int m = blockDim.x * blockIdx.x + threadIdx.x;
    if (m >= count || *failure)
        return;
    // OpenMM stores signed 32.32 fixed-point components in three padded planes.
    // Unsigned atomic addition preserves the two's-complement representation.
    for (int d = 0; d < 3; ++d) {
        long long value = __double2ll_rz(forces[3*m+d] * scale * 4294967296.0);
        atomicAdd(output + d*padded + current[m], static_cast<unsigned long long>(value));
    }
}

void checkLaunch(const char* operation) {
    auto code = cudaGetLastError();
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code));
}

} // namespace

void gather(int n, const int* atomIndex, const int* mlSlot, const void* posq,
            const void* correction, bool fp64, BoxVectors cell, int* current,
            float* xyz, float* box, void* stream) {
    auto queue = static_cast<cudaStream_t>(stream);
    int blocks = (n+127)/128;
    if (fp64)
        gatherPositions<double4, false><<<blocks, 128, 0, queue>>>(
            n, atomIndex, mlSlot, static_cast<const double4*>(posq), nullptr, cell, current, xyz, box);
    else if (correction)
        gatherPositions<float4, true><<<blocks, 128, 0, queue>>>(
            n, atomIndex, mlSlot, static_cast<const float4*>(posq),
            static_cast<const float4*>(correction), cell, current, xyz, box);
    else
        gatherPositions<float4, false><<<blocks, 128, 0, queue>>>(
            n, atomIndex, mlSlot, static_cast<const float4*>(posq), nullptr, cell, current, xyz, box);
    checkLaunch("UMA position gather");
}

void scatter(int count, int padded, const int* current, const float* forces,
             double scale, unsigned long long* destination, const int* failure, void* stream) {
    addForces<<<(count+127)/128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        count, padded, current, forces, scale, destination, failure);
    checkLaunch("UMA force scatter");
}

} // namespace netero
