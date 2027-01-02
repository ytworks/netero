#pragma once
#include "geometry.h"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace netero {
// A slot contains geometry shared by all layer passes over the same edge
// interval. Edge activations and their adjoints always use rolling scratch.
struct Geometry {
    Jet* rotations;
    int *bySrc,*srcOffsets,*dstOffsets;
    UMA_HD bool empty(int atom,bool both) const {
        return dstOffsets[atom]==dstOffsets[atom+1] &&
               (!both || srcOffsets[atom]==srcOffsets[atom+1]);
    }
};

struct Window {
    int start,count;
    Geometry geometry{};
    bool build=true;
    UMA_HD static Window cover(int first,int total,int rows) {
        int left=total-first;
        return {first,left<rows?left:rows};
    }
};

struct GeometryStats {
    int cachedChunks=0;
    long long builds=0,reuses=0;
};

// Use rows equal to the physical width, even on the short final interval.
// The extra slab is bounded independently of the mandatory working tile.
struct GeometryPlan {
    int atoms,L,rows,slots;
    bool reuse;
    size_t stride;
    unsigned char* extra;
    Geometry scratch;

    GeometryPlan(int n,int degree,int width,int limitMiB,bool enable)
        :atoms(n),L(degree),rows(width),slots(0),reuse(enable),extra(nullptr),scratch{} {
        if (limitMiB<0) throw std::invalid_argument("negative geometry cache size");
        if (size_t(limitMiB)>std::numeric_limits<size_t>::max()/(1u<<20))
            throw std::overflow_error("geometry cache size overflow");
        stride=(size_t(rows)*rotationSize(L)*sizeof(Jet)
                +(size_t(rows)+2*(size_t(atoms)+1))*sizeof(int)+63)/64*64;
        if (reuse) slots=int(std::min(size_t(INT32_MAX),size_t(limitMiB)*(1u<<20)/stride));
    }

    UMA_HD int chunks(int total) const {return total?1+(total-1)/rows:0;}
    int needed(int capacity) const {return std::min(slots,std::max(0,chunks(capacity)-1));}
    UMA_HD int retained(int total) const {
        int count=chunks(total);
        // If the last chunk fits in the working tile it stays there. On
        // overflow that tile is repeatedly overwritten and never reusable.
        return !reuse?0:count-1<=slots?count:slots;
    }
    UMA_HD Geometry at(int i) const {
        unsigned char* p=extra+size_t(i)*stride;
        int* order=reinterpret_cast<int*>(p+size_t(rows)*rotationSize(L)*sizeof(Jet));
        return {reinterpret_cast<Jet*>(p),order,order+rows,order+rows+atoms+1};
    }
    UMA_HD Window select(int start,int total,bool first) const {
        Window w=Window::cover(start,total,rows);
        int index=start/rows;
        w.geometry=index<slots && index<chunks(total)-1 ? at(index):scratch;
        w.build=first || index>=retained(total);
        return w;
    }
};
}
