#pragma once
#include "neighbors.cuh"
#include "network.h"
#include <cub/device/device_scan.cuh>
#include <climits>
#include <cstdint>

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
__global__ void packComplexWeights(const float* re,const float* im,float* out,int n,int k) {
    size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=size_t(n)*k) return;
    int r=int(idx/k),c=int(idx%k);
    float rv=re[idx],iv=im[idx];
    size_t cols=size_t(2)*k;
    out[size_t(r)*cols+c]=rv;
    out[size_t(r)*cols+k+c]=-iv;
    out[size_t(n+r)*cols+c]=iv;
    out[size_t(n+r)*cols+k+c]=rv;
}
__global__ void packFirstBasis(const float* src,float* dst,int rows,int srcCols,int dstCols) {
    size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (idx>=size_t(rows)*dstCols) return;
    int r=int(idx/dstCols),c=int(idx-size_t(r)*dstCols);
    dst[idx]=src[size_t(r)*srcCols+c];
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
__global__ void setSlot(Window* w,GridState* g,GeometryPlan plan,int start,bool first) {
    Window current=start<g->total?plan.select(start,g->total,first):Window{start,0};
    useWindow(w,current,g,plan.retained(g->total));
}
__global__ void setSlotIf(Window* w,GridState* g,GeometryPlan plan,int start,bool first,
                          cudaGraphConditionalHandle handle) {
    bool active=start<g->total;
    if (active) useWindow(w,plan.select(start,g->total,first),g,plan.retained(g->total));
    cudaGraphSetConditional(handle,active);
}
struct BucketTable {
    int count;
    int limit[4];
};
__global__ void setBucketSwitch(const GridState* g,BucketTable t,cudaGraphConditionalHandle handle) {
    int total=g->total;
    unsigned idx=unsigned(t.count-1);
    for (int i=0;i<t.count-1;++i) {
        if (total<=t.limit[i]) {idx=unsigned(i); break;}
    }
    cudaGraphSetConditional(handle,idx);
}
__global__ void setSlotSingle(Window* w,GridState* g,GeometryPlan plan,int extraReuses) {
    Window current=0<g->total?plan.select(0,g->total,true):Window{0,0};
    useWindow(w,current,g,plan.retained(g->total));
    if (current.count) g->stats.reuses+=extraReuses;
}
__global__ void eagerWindow(Window* w,Window value,GridState* g,int retained) {
    useWindow(w,value,g,retained);
}
__global__ void rotations(Batch batch,const Basis* basis,GridState* g) {
    if (!batch.window->count || !batch.window->build) return;
    int row=threadIdx.x,i=blockIdx.x,L=batch.L;
    if (!row && !i) ++g->stats.builds;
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
// Stable 4-bit radix sort over one edge chunk (count <= 4096) in a single
// 256-thread block. Uses only ceil(bit_width(n)/4) passes and no CUB sort
// workspace. Output always lands in (kBuf1, vBuf1) == (sorted, order).
__global__ void sortEdges(Batch b,int n,int* kBuf0,int* kBuf1,int* vBuf0,int* vBuf1) {
    if (!b.window->count || !b.window->build) return;
    const int tid=threadIdx.x;
    const int count=b.window->count;
    int passes=0;
    unsigned maxKey=unsigned(n>0?n-1:0);
    do {++passes; maxKey>>=4;} while (maxKey);
    const int per=(count+255)>>8;
    const int lo=tid*per;
    const int hi=lo+per<count?lo+per:count;
    __shared__ uint16_t hist[16][257];
    __shared__ uint16_t bucketBase[16];
    for (int p=0;p<passes;++p) {
        const int shift=p*4;
        const bool to1=((passes-1-p)&1)==0;
        int* dstK=to1?kBuf1:kBuf0;
        int* dstV=to1?vBuf1:vBuf0;
        const int* srcK=to1?kBuf0:kBuf1;
        const int* srcV=to1?vBuf0:vBuf1;
        uint16_t local[16];
        #pragma unroll
        for (int d=0;d<16;++d) local[d]=0;
        for (int i=lo;i<hi;++i) {
            int key=p==0?b.edge(i).src:srcK[i];
            ++local[(key>>shift)&15];
        }
        #pragma unroll
        for (int d=0;d<16;++d) hist[d][tid]=local[d];
        __syncthreads();
        {
            const int d=tid>>4;
            const int chunk=tid&15;
            const int base=chunk<<4;
            uint16_t s=0;
            #pragma unroll
            for (int j=0;j<16;++j) {
                uint16_t v=hist[d][base+j];
                hist[d][base+j]=s;
                s+=v;
            }
            uint16_t sum=s;
            #pragma unroll
            for (int off=1;off<16;off<<=1) {
                uint16_t up=__shfl_up_sync(0xffffffffu,sum,off,16);
                if (chunk>=off) sum+=up;
            }
            uint16_t chunkOff=sum-s;
            if (chunk==15) bucketBase[d]=sum;
            #pragma unroll
            for (int j=0;j<16;++j) hist[d][base+j]+=chunkOff;
        }
        __syncthreads();
        if (tid<32) {
            uint16_t v=tid<16?bucketBase[tid]:0;
            uint16_t sum=v;
            #pragma unroll
            for (int off=1;off<16;off<<=1) {
                uint16_t up=__shfl_up_sync(0xffffffffu,sum,off,16);
                if ((tid&15)>=off) sum+=up;
            }
            if (tid<16) bucketBase[tid]=sum-v;
        }
        __syncthreads();
        #pragma unroll
        for (int d=0;d<16;++d) local[d]=bucketBase[d]+hist[d][tid];
        for (int i=lo;i<hi;++i) {
            int key=p==0?b.edge(i).src:srcK[i];
            int val=p==0?i:srcV[i];
            int pos=local[(key>>shift)&15]++;
            dstK[pos]=key;
            dstV[pos]=val;
        }
        __syncthreads();
    }
}
// The active edge list is already ordered by dst. A stable radix permutation
// gives the opposite direction without nondeterministic scatter-adds.
__global__ void boundaries(Batch b,int n,const int* sorted,const int* order) {
    if (!b.window->count || !b.window->build) return;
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
