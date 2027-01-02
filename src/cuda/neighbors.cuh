#pragma once
#include "ops.h"
#include "search_status.h"
#include <cub/block/block_scan.cuh>

namespace netero {
namespace cuda_native {
constexpr float padding=0.6f;
struct GridState : SearchStatus {
    Cell cell;
    GeometryStats stats;
};
struct Key {
    int x,y,z;
    __device__ unsigned hash(int bins) const {
        return ((unsigned(x)*73856093u)^(unsigned(y)*19349663u)^(unsigned(z)*83492791u))%bins;
    }
    __device__ bool matches(Key other) const {return x==other.x && y==other.y && z==other.z;}
};
__device__ inline Key keyOf(Vec p,float scale) {
    return {binIndex(p.x/scale),binIndex(p.y/scale),binIndex(p.z/scale)};
}
// The inverse cell rows bound the fractional displacement of every candidate:
// |ra.d| <= r |ra| and likewise for b,c. A fractional bin at least this wide
// needs only its two neighboring bins, including in a tilted unit cell.
__device__ inline int axisBins(Vec inverse,float radius) {
    return binIndex(1.f/(radius*sqrtf(dot(inverse,inverse))));
}
__device__ inline Key dimensions(const Cell& c,float radius) {
    if (!c.periodic) return {};
    return {axisBins(c.ra,radius),axisBins(c.rb,radius),axisBins(c.rc,radius)};
}
__device__ inline bool minimumImage(Key bins) {
    return bins.x>=2 && bins.y>=2 && bins.z>=2;
}
__device__ inline int fractionalBin(float u,int n) {
    // Clamp against roundoff at a face. The image translation uses floor(u).
    return min(n-1,binIndex((u-floorf(u))*n));
}
__device__ inline Key periodicKey(const Cell& c,Vec p,Key bins) {
    return {fractionalBin(dot(c.ra,p),bins.x),fractionalBin(dot(c.rb,p),bins.y),
            fractionalBin(dot(c.rc,p),bins.z)};
}
__device__ inline int wrapBin(int& k,int n) {
    if (k<0) {k+=n; return -1;}
    if (k>=n) {k-=n; return 1;}
    return 0;
}
struct Search {
    Spec spec;
    GridState* state;
    int stride,capacity;
    bool grid;
    int *first,*next,*counts,*offset;
    Vec *base,*shift;
    Image* candidates;
    Edge* active;
    float* limits;
    int* activeCounts;
    __device__ void candidate(const float* xyz,int i,int j,Vec tr,int& k) const {
        Vec offset=tr-shift[j];
        Vec v=load(xyz+3*j)-load(xyz+3*i)+offset;
        float radius=spec.cutoff+padding;
        if (dot(v,v)<=radius*radius) {
            if (k<stride) candidates[size_t(i)*stride+k]={j,i,offset};
            ++k;
        }
    }
    __device__ float distance2(int i,int k,const float* xyz) const {
        const Image& p=candidates[size_t(i)*stride+k];
        Vec v=load(xyz+3*p.src)-load(xyz+3*i)+p.shift;
        return dot(v,v);
    }
};
__global__ void checkBox(Search g,const float* box) {
    auto& state=*g.state;
    state.begin();
    state.stats={};
    if (state.invalid) return;
    Cell cell;
    if (!cell.init(box)) {state.invalid=BadCell; return;}
    Vec a=cell.a-state.cell.a,b=cell.b-state.cell.b,c=cell.c-state.cell.c;
    if (dot(a,a)+dot(b,b)+dot(c,c)>0 || cell.periodic!=state.cell.periodic) state.rebuild=1;
    state.cell=cell;
}
__global__ void checkMove(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=g.spec.n) return;
    Vec p=load(xyz+3*i),d=g.base[i]-p;
    if (!validPosition(p) || !g.state->cell.validImage(p))
        atomicCAS(&g.state->invalid,0,int(BadCoordinates));
    if (dot(d,d)>=padding*padding/4) atomicExch(&g.state->rebuild,1);
}
__global__ void clearGrid(Search g) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!g.state->rebuild) return;
    if (i<g.spec.n) g.first[i]=-1;
    if (i==0) g.state->degree=0;
}
__global__ void binAtoms(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!g.state->rebuild || i>=g.spec.n || g.state->invalid) return;
    const Cell& c=g.state->cell;
    Vec p=load(xyz+3*i);
    g.base[i]=p;
    g.shift[i]=c.shift(int(floorf(dot(c.ra,p))),int(floorf(dot(c.rb,p))),int(floorf(dot(c.rc,p))));
    if (g.grid) {
        float radius=g.spec.cutoff+padding;
        Key bins=dimensions(c,radius);
        Key key=minimumImage(bins)?periodicKey(c,p,bins):keyOf(p-g.shift[i],radius);
        int h=key.hash(g.spec.n);
        g.next[i]=atomicExch(g.first+h,i);
    }
}
__global__ void buildCandidates(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!g.state->rebuild || i>=g.spec.n || g.state->invalid) return;
    const Cell& c=g.state->cell;
    float r=g.spec.cutoff+padding;
    int count=0;
    Key bins=dimensions(c,r);
    if (minimumImage(bins)) {
        if (g.grid) {
            Key center=periodicKey(c,g.base[i],bins);
            for (int x=-1;x<=1;x++) for (int y=-1;y<=1;y++) for (int z=-1;z<=1;z++) {
                Key key={center.x+x,center.y+y,center.z+z};
                int a=wrapBin(key.x,bins.x),b=wrapBin(key.y,bins.y),h=wrapBin(key.z,bins.z);
                Vec t=c.shift(a,b,h)+g.shift[i];
                for (int j=g.first[key.hash(g.spec.n)];j>=0;j=g.next[j])
                    if (j!=i && key.matches(periodicKey(c,g.base[j],bins)))
                        g.candidate(xyz,i,j,t,count);
            }
        } else {
            Vec dst=g.base[i]-g.shift[i];
            for (int j=0;j<g.spec.n;++j) if (j!=i) {
                Vec d=dst-(g.base[j]-g.shift[j]);
                Vec t=c.shift(binIndex(nearbyintf(dot(c.ra,d))),binIndex(nearbyintf(dot(c.rb,d))),
                              binIndex(nearbyintf(dot(c.rc,d))));
                g.candidate(xyz,i,j,t+g.shift[i],count);
            }
        }
    } else {
        // Small periodic cells can contribute several images of the same atom.
        // The nonperiodic case falls through here with all three extents zero.
        int nx=int(ceilf(r*sqrtf(dot(c.ra,c.ra)))),ny=int(ceilf(r*sqrtf(dot(c.rb,c.rb))));
        int nz=int(ceilf(r*sqrtf(dot(c.rc,c.rc))));
        for (int x=-nx;x<=nx;x++) for (int y=-ny;y<=ny;y++) for (int z=-nz;z<=nz;z++) {
            Vec t=c.shift(x,y,z)+g.shift[i];
            if (!g.grid) {
                for (int j=0;j<g.spec.n;j++) if (i!=j || x || y || z) g.candidate(xyz,i,j,t,count);
            } else {
                Key center=keyOf(g.base[i]-t,r);
                for (int a=-1;a<=1;a++) for(int b=-1;b<=1;b++) for (int h=-1;h<=1;h++) {
                    Key key={center.x+a,center.y+b,center.z+h};
                    for (int j=g.first[key.hash(g.spec.n)];j>=0;j=g.next[j])
                        if ((i!=j || x || y || z) && key.matches(keyOf(g.base[j]-g.shift[j],r)))
                            g.candidate(xyz,i,j,t,count);
                }
            }
        }
    }
    g.counts[i]=count;
    atomicMax(&g.state->degree,count);
}
// Select the zero-based rank maxNeighbors, with FAIR-Chem's 0.01 A^2
// non-strict tie rule. Positive squared distances sort by unsigned IEEE bits.
// A parallel 8-bit histogram per pass handles any row size with bounded
// shared memory. Cache the common first 1024 distances across all four passes.
__global__ void selectLimits(Search g,const float* xyz) {
    const int i=blockIdx.x, lane=threadIdx.x;
    if (i>=g.spec.n || g.state->degree>g.stride || g.state->invalid) return;
    const int n=g.counts[i];
    const float cut=g.spec.cutoff*g.spec.cutoff;
    if (n<=g.spec.maxNeighbors) {
        if (lane==0) g.limits[i]=cut;
        return;
    }
    using Scan=cub::BlockScan<unsigned,256>;
    __shared__ Scan::TempStorage scratch;
    __shared__ unsigned histogram[256],cache[1024],rank,selected;
    if (lane==0) {rank=g.spec.maxNeighbors; selected=0;}
    unsigned mask=0;
    for (int bit=24;bit>=0;bit-=8) {
        histogram[lane]=0;
        __syncthreads();
        const unsigned want=rank, prefix=selected;
        for (int k=lane;k<n;k+=256) {
            unsigned key;
            if (bit!=24 && k<1024) key=cache[k];
            else {
                float d=g.distance2(i,k,xyz);
                key=__float_as_uint(d>0.f && d<=cut ? d : cut);
                if (k<1024) cache[k]=key;
            }
            if ((key&mask)==prefix) atomicAdd(histogram+((key>>bit)&255u),1u);
        }
        __syncthreads();
        unsigned count=histogram[lane],below;
        Scan(scratch).ExclusiveSum(count,below);
        if (below<=want && want<below+count) {
            rank=want-below;
            selected=prefix|(unsigned(lane)<<bit);
        }
        mask|=255u<<bit;
        __syncthreads();
    }
    if (lane==0) g.limits[i]=fminf(cut,__uint_as_float(selected)+0.01f);
}
template<bool Write> __global__ void compact(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=g.spec.n) return;
    if (g.state->degree>g.stride || g.state->invalid) {
        if (!Write) g.activeCounts[i]=0;
        return;
    }
    float cutoff=g.limits[i];
    int count=0;
    for (int j=0;j<g.counts[i];j++) {
        Image p=g.candidates[size_t(i)*g.stride+j];
        Vec d=load(xyz+3*p.src)-load(xyz+3*i)+p.shift;
        float rr=dot(d,d);
        if (rr>0.f && rr<=cutoff) {
            if (Write) {
                int k=g.offset[i]+count;
                if (k<g.capacity) g.active[k]={p.src,i,(1/sqrtf(rr))*d,sqrtf(rr)};
            }
            ++count;
        }
    }
    if (!Write) g.activeCounts[i]=count;
}
// Fused single-block neighbor search for small ML regions (n <= 32, !grid,
// stride <= maxNeighbors). Collapses all 11 neighbor kernels + CUB scan into
// 1 block of n warps with identical fault and edge-ordering semantics.
__global__ void neighborsSmallN(Search g,const float* xyz,const float* box,int* notice) {
    const int n=g.spec.n;
    const int tid=threadIdx.x;
    const int warp=tid>>5;
    const int lane=tid&31;
    __shared__ Cell shCell;
    __shared__ Vec shPos[32],shShift[32];
    __shared__ int shAct[32],shCand[32],shOff[32];
    __shared__ int shInvalid;
    if (tid==0) {
        auto& state=*g.state;
        state.begin();
        state.stats={};
        int inv=state.invalid;
        Cell cell;
        if (!inv) {
            if (!cell.init(box)) {inv=BadCell; state.invalid=BadCell;}
            else state.cell=cell;
        }
        shCell=state.cell;
        shInvalid=inv;
    }
    __syncthreads();
    if (shInvalid) {
        if (tid==0) {g.state->total=0; g.state->rebuild=1; *notice=shInvalid;}
        return;
    }
    const Cell c=shCell;
    if (tid<n) {
        Vec p=load(xyz+3*tid);
        if (!validPosition(p) || !c.validImage(p))
            atomicCAS(&shInvalid,0,int(BadCoordinates));
        shPos[tid]=p;
        shShift[tid]=c.shift(int(floorf(dot(c.ra,p))),int(floorf(dot(c.rb,p))),int(floorf(dot(c.rc,p))));
        g.base[tid]=p;
        g.shift[tid]=shShift[tid];
    }
    __syncthreads();
    if (shInvalid) {
        if (tid==0) {
            g.state->invalid=shInvalid;
            g.state->total=0;
            g.state->rebuild=1;
            *notice=shInvalid;
        }
        return;
    }
    const float rad=g.spec.cutoff+padding;
    const float rad2=rad*rad;
    const float cut=g.spec.cutoff*g.spec.cutoff;
    const Key bins=dimensions(c,rad);
    const bool minImg=minimumImage(bins);

    if (minImg || !c.periodic) {
        Vec v{0,0,0};
        float rr=0.f;
        bool cand=false,act=false;
        if (warp<n && lane<n && lane!=warp) {
            if (c.periodic) {
                Vec dst=shPos[warp]-shShift[warp];
                Vec d0=dst-(shPos[lane]-shShift[lane]);
                Vec t=c.shift(binIndex(nearbyintf(dot(c.ra,d0))),binIndex(nearbyintf(dot(c.rb,d0))),
                              binIndex(nearbyintf(dot(c.rc,d0))));
                Vec off=t+shShift[warp]-shShift[lane];
                v=shPos[lane]-shPos[warp]+off;
            } else {
                v=shPos[lane]-shPos[warp];
            }
            rr=dot(v,v);
            cand=(rr<=rad2);
            act=(rr>0.f && rr<=cut);
        }
        unsigned candMask=__ballot_sync(0xffffffffu,cand);
        unsigned actMask=__ballot_sync(0xffffffffu,act);
        if (warp<n && lane==0) {
            shCand[warp]=__popc(candMask);
            shAct[warp]=__popc(actMask);
        }
        __syncthreads();
        if (warp==0) {
            int cnt=lane<n?shAct[lane]:0;
            int deg=lane<n?shCand[lane]:0;
            int sum=cnt;
            #pragma unroll
            for (int off=1;off<32;off<<=1) {
                int up=__shfl_up_sync(0xffffffffu,sum,off);
                if (lane>=off) sum+=up;
            }
            int mx=deg;
            #pragma unroll
            for (int off=16;off>0;off>>=1)
                mx=max(mx,__shfl_xor_sync(0xffffffffu,mx,off));
            if (lane<n) shOff[lane]=sum-cnt;
            __syncwarp();
            if (lane==0) {
                g.state->degree=mx;
                g.state->finish(n>0?shOff[n-1]:0,n>0?shAct[n-1]:0,g.stride,g.capacity);
                shInvalid=g.state->invalid;
                if (shInvalid) *notice=shInvalid;
            }
        }
        __syncthreads();
        if (!shInvalid && act) {
            int localPos=__popc(actMask&((1u<<lane)-1u));
            int k=shOff[warp]+localPos;
            g.active[k]={lane,warp,(1.f/sqrtf(rr))*v,sqrtf(rr)};
        }
        return;
    }

    // Small periodic cell with multiple images (still bounded by stride <= maxNeighbors).
    const int nx=int(ceilf(rad*sqrtf(dot(c.ra,c.ra))));
    const int ny=int(ceilf(rad*sqrtf(dot(c.rb,c.rb))));
    const int nz=int(ceilf(rad*sqrtf(dot(c.rc,c.rc))));
    int candCnt=0,actCnt=0;
    if (warp<n) {
        for (int x=-nx;x<=nx;++x) for (int y=-ny;y<=ny;++y) for (int z=-nz;z<=nz;++z) {
            Vec t=c.shift(x,y,z)+shShift[warp];
            bool cand=false,act=false;
            if (lane<n && (warp!=lane || x || y || z)) {
                Vec off=t-shShift[lane];
                Vec v=shPos[lane]-shPos[warp]+off;
                float rr=dot(v,v);
                cand=(rr<=rad2);
                act=(rr>0.f && rr<=cut);
            }
            candCnt+=__popc(__ballot_sync(0xffffffffu,cand));
            actCnt+=__popc(__ballot_sync(0xffffffffu,act));
        }
        if (lane==0) {shCand[warp]=candCnt; shAct[warp]=actCnt;}
    }
    __syncthreads();
    if (warp==0) {
        int cnt=lane<n?shAct[lane]:0;
        int deg=lane<n?shCand[lane]:0;
        int sum=cnt;
        #pragma unroll
        for (int off=1;off<32;off<<=1) {
            int up=__shfl_up_sync(0xffffffffu,sum,off);
            if (lane>=off) sum+=up;
        }
        int mx=deg;
        #pragma unroll
        for (int off=16;off>0;off>>=1)
            mx=max(mx,__shfl_xor_sync(0xffffffffu,mx,off));
        if (lane<n) shOff[lane]=sum-cnt;
        __syncwarp();
        if (lane==0) {
            g.state->degree=mx;
            g.state->finish(n>0?shOff[n-1]:0,n>0?shAct[n-1]:0,g.stride,g.capacity);
            shInvalid=g.state->invalid;
            if (shInvalid) *notice=shInvalid;
        }
    }
    __syncthreads();
    if (shInvalid || warp>=n) return;
    int pos=shOff[warp];
    for (int x=-nx;x<=nx;++x) for (int y=-ny;y<=ny;++y) for (int z=-nz;z<=nz;++z) {
        Vec t=c.shift(x,y,z)+shShift[warp];
        Vec v{0,0,0};
        float rr=0.f;
        bool act=false;
        if (lane<n && (warp!=lane || x || y || z)) {
            Vec off=t-shShift[lane];
            v=shPos[lane]-shPos[warp]+off;
            rr=dot(v,v);
            act=(rr>0.f && rr<=cut);
        }
        unsigned actMask=__ballot_sync(0xffffffffu,act);
        if (act) {
            int localPos=__popc(actMask&((1u<<lane)-1u));
            g.active[pos+localPos]={lane,warp,(1.f/sqrtf(rr))*v,sqrtf(rr)};
        }
        pos+=__popc(actMask);
    }
}
}
}
