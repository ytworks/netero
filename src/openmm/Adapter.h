#pragma once

namespace netero {

struct BoxVectors {
    float angstrom[9];
};

// atomIndex[current] maps to the System index, mlSlot[system] to the
// ordered model input. Store the inverse in current for the force scatter.
void gather(int n, const int* atomIndex, const int* mlSlot, const void* posq,
            const void* correction, bool fp64, BoxVectors cell, int* current,
            float* xyz, float* box, void* stream);
void scatter(int count, int padded, const int* current, const float* force,
             double scale, unsigned long long* destination, const int* failure, void* stream);

} // namespace netero
