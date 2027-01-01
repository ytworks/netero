#pragma once
#include "ops.h"

namespace netero {
namespace cuda_native {
constexpr float padding=0.6f;
struct GridState {
    Cell cell;
    int rebuild;
    int degree;
    int total;
    int invalid;
};
struct Key {
    int x,y,z;
    __device__ unsigned hash(int bins) const {
        return ((unsigned(x)*73856093u)^(unsigned(y)*19349663u)^(unsigned(z)*83492791u))%bins;
    }
    __device__ bool matches(Key other) const {return x==other.x && y==other.y && z==other.z;}
};
__device__ inline Key keyOf(Vec p,float scale) {
    return {int(floorf(p.x/scale)),int(floorf(p.y/scale)),int(floorf(p.z/scale))};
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
    // The non-strict source rule includes all ties through rank limit+1
    // plus 0.01 square angstrom. Most rows never enter this branch.
    __device__ float limit(int i,const float* xyz) const {
        float cut=spec.cutoff*spec.cutoff;
        if (counts[i]<=spec.maxNeighbors) return cut;
        for (int k=0;k<counts[i];++k) {
            float d=distance2(i,k,xyz);
            if (!(d>0.f && d<=cut)) continue;
            int less=0,equal=0;
            for (int j=0;j<counts[i];j++) {
                float x=distance2(i,j,xyz);
                if (x>0.f && x<d) ++less;
                if (x==d) ++equal;
            }
            if (less<=spec.maxNeighbors && less+equal>spec.maxNeighbors) return fminf(cut,d+0.01f);
        }
        return cut;
    }
};
__global__ void checkBox(Search g,const float* box) {
    auto& state=*g.state;
    state.invalid=state.total=0;
    Cell cell;
    if (!cell.init(box)) {state.invalid=1; return;}
    Vec a=cell.a-state.cell.a,b=cell.b-state.cell.b,c=cell.c-state.cell.c;
    if (dot(a,a)+dot(b,b)+dot(c,c)>0 || cell.periodic!=state.cell.periodic) state.rebuild=1;
    state.cell=cell;
}
__global__ void checkMove(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=g.spec.n) return;
    Vec p=load(xyz+3*i),d=g.base[i]-p;
    if (!isfinite(dot(p,p))) atomicExch(&g.state->invalid,1);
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
        int h=keyOf(p-g.shift[i],g.spec.cutoff+padding).hash(g.spec.n);
        g.next[i]=atomicExch(g.first+h,i);
    }
}
__global__ void buildCandidates(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (!g.state->rebuild || i>=g.spec.n || g.state->invalid) return;
    const Cell& c=g.state->cell;
    float r=g.spec.cutoff+padding;
    int nx=int(ceilf(r*sqrtf(dot(c.ra,c.ra)))),ny=int(ceilf(r*sqrtf(dot(c.rb,c.rb))));
    int nz=int(ceilf(r*sqrtf(dot(c.rc,c.rc)))),count=0;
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
    g.counts[i]=count;
    atomicMax(&g.state->degree,count);
}
template<bool Write> __global__ void compact(Search g,const float* xyz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=g.spec.n || g.state->degree>g.stride || g.state->invalid) return;
    float cutoff=g.limit(i,xyz);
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
    if (!Write) g.offset[i]=count;
}
// Stable target-grouped edge order and no partially evaluated graph on overflow.
__global__ void prefix(Search g) {
    if (g.state->degree>g.stride || g.state->invalid) return;
    int k=0;
    for (int i=0;i<g.spec.n;i++) {
        int count=g.offset[i];
        g.offset[i]=k; k+=count;
    }
    g.state->total=k; g.state->rebuild=0;
}
}
}
