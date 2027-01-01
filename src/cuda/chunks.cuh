#pragma once
#include "neighbors.cuh"
#include "network.h"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <climits>

namespace netero::cuda_native {
struct Team {
    int rank;
    static constexpr int size=128;
    __device__ float sum(float v) const {
        __shared__ float partial[size/32];
        for (int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
        if (!(rank%32)) partial[rank/32]=v;
        __syncthreads();
        if (rank<32) {
            v=rank<size/32?partial[rank]:0;
            for (int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
            if (!rank) partial[0]=v;
        }
        __syncthreads();
        v=partial[0];
        __syncthreads();
        return v;
    }
    __device__ Vec vectorSum(Vec v) const {
        return {sum(v.x),sum(v.y),sum(v.z)};
    }
};
template<class F> __global__ void bulk(int n,int w,F f) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<size_t(n)*w) f(int(i/w),int(i%w));
}
template<class F> __global__ void perRow(F f) {
    f(blockIdx.x,Team{int(threadIdx.x)});
}
__global__ void reduceEnergy(const float* input,double* output,int n,double scale,double offset) {
    __shared__ double partial[256];
    int tid=threadIdx.x;
    double value=0;
    for (int j=tid;j<n;j+=blockDim.x) value+=input[j];
    partial[tid]=value;
    __syncthreads();
    for (int d=128;d;d>>=1) {
        if (tid<d) partial[tid]+=partial[tid+d];
        __syncthreads();
    }
    if (!tid) *output=partial[0]*scale+offset;
}
__global__ void resetState(GridState* state) {
    if (state->invalid) return;
    *state=GridState{};
    state->rebuild=1;
}
__global__ void setRebuild(GridState* state,cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,state->rebuild && !state->invalid);
}
__global__ void finishSearch(Search g,int* notice) {
    int last=g.spec.n-1;
    g.state->finish(g.offset[last],g.activeCounts[last],g.stride,g.capacity);
    if (g.state->invalid) *notice=g.state->invalid;
}
__global__ void isolatedState(GridState* state,const float* xyz,int* notice) {
    state->total=0;
    state->stats={};
    state->rebuild=1;
    if (!state->invalid && !validPosition(load(xyz))) state->invalid=BadCoordinates;
    if (state->invalid) *notice=state->invalid;
}
__device__ void useWindow(Window* w,Window value,GridState* g,int retained) {
    *w=value;
    g->stats.cachedChunks=retained;
    if (value.count && !value.build) ++g->stats.reuses;
}
__global__ void setWindow(Window* w,GridState* g,GeometryPlan plan,
                          cudaGraphConditionalHandle handle,bool begin,bool first) {
    int start=begin?0:w->start+w->count;
    useWindow(w,plan.select(start,g->total,first),g,plan.retained(g->total));
    cudaGraphSetConditional(handle,w->count!=0);
}
__global__ void setPrepare(const Window* w,cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,w->build);
}
__global__ void eagerWindow(Window* w,Window value,GridState* g,int retained) {
    useWindow(w,value,g,retained);
}
__global__ void rotations(Batch batch,const Basis* basis,int* key,int* order,GridState* g) {
    int row=threadIdx.x,i=blockIdx.x,L=batch.L;
    if (!row) {
        if (!i) ++g->stats.builds;
        order[i]=i;
        key[i]=i<batch.window->count?batch.edge(i).src:INT_MAX;
    }
    if (i>=batch.window->count || row>=5*L-1) return;
    for (int l=0;l<=L;l++) {
        int m=l<2?l:2;
        if (row<2*m+1) {
            rotateRow(batch.edge(i),l,row-m,*basis,
                      batch.window->geometry.rotations+size_t(i)*rotationSize(L));
            return;
        }
        row-=2*m+1;
    }
}
// The active edge list is already ordered by dst. A stable radix permutation
// gives the opposite direction without nondeterministic scatter-adds.
__global__ void boundaries(Batch b,int n,const int* sorted,const int* order) {
    int atom=blockIdx.x*blockDim.x+threadIdx.x;
    auto g=b.window->geometry;
    // The radix sort writes to a fixed address in the graph. Preserve its
    // permutation only for a retained slot outside the working tile.
    if (atom<b.window->count && g.bySrc!=order) g.bySrc[atom]=order[atom];
    if (atom>n) return;
    for (int side=0;side<2;side++) {
        int lo=0,hi=b.window->count;
        while (lo<hi) {
            int mid=(lo+hi)/2;
            int key=side?sorted[mid]:b.edge(mid).dst;
            if (key<atom) lo=mid+1;
            else hi=mid;
        }
        (side?g.srcOffsets:g.dstOffsets)[atom]=lo;
    }
}
}
