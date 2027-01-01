#pragma once
#include "geometry.h"

namespace netero::cuda_native {
enum SearchFault { BadCoordinates=1, BadCell, DegreeOverflow, EdgeOverflow };

UMA_HD bool validPosition(Vec p) {
    // A finite FP32 coordinate may still overflow the distance calculation.
    return dot(p,p)<=3.402823466e38f;
}

struct SearchStatus {
    int rebuild,degree,total,invalid;

    // The first fault survives all queued replays until the host reports it.
    UMA_HD void begin() {total=0;}
    UMA_HD void finish(int offset,int count,int stride,int capacity) {
        if (!invalid && degree>stride) invalid=DegreeOverflow;
        if (!invalid && (offset<0 || count<0 || offset>capacity || count>capacity-offset))
            invalid=EdgeOverflow;
        total=invalid?0:offset+count;
        rebuild=invalid?1:0;
    }
};
}
