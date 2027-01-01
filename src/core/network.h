#pragma once
#include "ops.h"
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace netero {

inline bool reuseGeometry() {
    auto option=std::getenv("NETERO_RECOMPUTE");
    if (!option || std::string(option)=="0") return true;
    if (std::string(option)=="1") return false;
    throw std::invalid_argument("NETERO_RECOMPUTE must be 0 or 1");
}

inline int chunkLimit(int n) {
    if(n!=512 && n!=1024 && n!=2048 && n!=4096)
        throw std::invalid_argument("UMA chunk size must be 512, 1024, 2048 or 4096");
    return n;
}

// All sizes below are floats. The same layout is used by the CPU and device.
// Only node checkpoints scale with layer count. Edge storage has no E dimension.
struct Scratch {
    size_t total=0;
    float* base;
    float* take(size_t rows,size_t width) {
        size_t offset=total;
        if (rows && width>(SIZE_MAX/sizeof(float)-offset-64)/rows)
            throw std::overflow_error("UMA scratch size");
        total+=(rows*width+63)/64*64;
        return base?base+offset:nullptr;
    }
};
struct Nodes : Scratch {
    float *saved,*x,*projection,*activated,*gates,*scalar,*grad,*delta,*dgate,*ds;
    size_t stride;
    Nodes(const Parameters& p,float* memory):Scratch{0,memory} {
        int n=p.N,c=p.C;
        stride=size_t(n)*p.H*c;
        saved=take(2*p.layers.size()+1,stride);
        x=take(1,stride); projection=take(1,stride); activated=take(1,stride);
        gates=take(n,p.L*c); scalar=take(n,c);
        grad=take(1,stride); delta=take(1,stride);
        dgate=take(n,p.L*c); ds=take(n,c);
    }
};
struct Chunk : Scratch {
    float *features,*a,*b,*u,*v,*radial,*dr,*gathered,*first,*hidden,*last,*df;
    Chunk(const Parameters& p,int rows,float* memory):Scratch{0,memory} {
        int c=p.C;
        features=take(rows,p.B+2*c);
        a=take(rows,c); b=take(rows,c);
        u=take(rows,c); v=take(rows,c);
        radial=take(rows,6*p.L*c);
        dr=take(rows,6*p.L*c);
        gathered=take(rows,2*p.M*c);
        first=take(rows,(p.M+p.L)*c);
        hidden=take(rows,p.M*c);
        last=take(rows,p.M*c);
        df=take(rows,p.B+2*c);
    }
};
// Minimal per-layer forward intermediates saved for single-chunk force passes
// so backward avoids replaying the entire edge forward graph.
struct SavedEdge : Scratch {
    float *a,*b,*radial,*first,*last;
    SavedEdge(const Parameters& p,int rows,bool initial,float* memory):Scratch{0,memory} {
        int c=p.C;
        a=take(rows,c); b=take(rows,c);
        if (initial) {
            radial=take(rows,(p.L+1)*c);
            first=nullptr; last=nullptr;
        } else {
            radial=take(rows,6*p.L*c);
            first=take(rows,(p.M+p.L)*c);
            last=take(rows,p.M*c);
        }
    }
};

// Backends supply bulk primitives (GEMM, grouped SO3, team reductions, CSR windows).
// There is no opcode dispatch or per-edge tensor program. GPU capture records this
// statically shaped schedule once for a given request and workspace.
template<class Backend> class Network {
    Backend& run;
    const Parameters& p;
    Nodes a;
    float* scratch;
    Vec* force;
    int n,c,L,w;

    void linear(int rows, Matrix mat, const float* input, float* output, bool back=false,
                float alpha=1, bool add=false) {
        run.gemm(rows,mat,input,output,back,alpha,add);
    }
    void norm(int rows, Norm weights, const float* x, float* y, const float* dy=nullptr,
              const float* csd=nullptr, bool add=false, bool ln=false) {
        run.team(rows,Normalize{c,ln?0:L,weights,x,dy,csd,y,add});
    }
    void radialMLP(const Radial& m,Chunk& e,int rows,Batch b,bool back,bool recomputeBasis=false) {
        if (!back) {
            run.map(rows,p.B+2*c,Features{b,p.B,p.z,p.source,p.target,e.features});
            linear(rows,m.first,e.features,e.a);
            norm(rows,m.norm[0],e.a,e.u,nullptr,nullptr,false,true);
            linear(rows,m.second,e.u,e.b);
            norm(rows,m.norm[1],e.b,e.v,nullptr,nullptr,false,true);
            linear(rows,m.last,e.v,e.radial);
        } else {
            linear(rows,m.last,e.dr,e.v,true);
            norm(rows,m.norm[1],e.b,e.v,e.v,nullptr,false,true);
            linear(rows,m.second,e.v,e.u,true);
            norm(rows,m.norm[0],e.a,e.u,e.u,nullptr,false,true);
            linear(rows,m.first,e.u,e.df,true);
            run.team(rows,FeatureGrad{b,p.B,recomputeBasis?nullptr:e.features,e.df});
        }
    }
    void so2(const Convolution& conv, Planes in, Planes out, bool back) {
        // (R+iI)(x+iy) and its conjugate transpose. Use the pre-packed 2N x 2K
        // real block matrix on GPU to fuse 4 GEMMs into 1 without beta=1 RMW.
        int rows=in.rows;
        linear(rows,conv.m0,in.x,out.x,back);
        for (int m=1;m<=2;m++) {
            if (conv.fused[m-1].w)
                linear(rows,conv.fused[m-1],in.pair(m),out.pair(m),back);
            else
                run.so2Pair(rows,conv.positive[m-1],in.pair(m),out.pair(m),back);
        }
    }
    void edges(const Layer* layer,int layerIndex,float* output,bool reverse,bool useCache) {
        if (reverse && layer) run.zero(a.delta,a.stride);
        float* savedBuf=useCache?run.edgeCache(layerIndex):nullptr;
        run.chunks(!layer && !reverse,[&](Batch b) {
            const bool initial=layer==nullptr;
            const auto& m=initial?p.initial:layer->radial;
            int rows=b.rows;
            Chunk e(p,rows,scratch);
            if (savedBuf) {
                SavedEdge sv(p,rows,initial,savedBuf);
                e.a=sv.a; e.b=sv.b; e.radial=sv.radial;
                if (!initial) {e.first=sv.first; e.last=sv.last;}
            }
            Planes x{e.gathered,L,2*c,rows,0}, y{e.first,L,c,rows,L};
            Planes z{e.hidden,L,c,rows,0}, last{initial?e.radial:e.last,L,c,rows,0};
            if (!reverse || !savedBuf) {
                radialMLP(m,e,rows,b,false);
                if (!initial) {
                    run.map(rows,p.M*2*c,GatherRadial{b,a.x,e.radial,x});
                    so2(layer->conv[0],x,y,false);
                    run.map(rows,c,Gate{y,z,nullptr,nullptr,false});
                    so2(layer->conv[1],z,last,false);
                }
            }
            if (!reverse) {
                run.map(n,w,Segments{b,last,nullptr,output,6.f,initial});
                return;
            }
            Planes dlast=last;
            if(initial) dlast.x=e.dr;
            // Each adjoint overwrites intermediates only after their final use.
            run.team(rows,ScatterGrad{b,last,dlast,a.grad,6.f,initial});
            if (!initial) {
                so2(layer->conv[1],last,z,true);
                run.map(rows,c,Gate{y,z,nullptr,nullptr,true});
                so2(layer->conv[0],y,x,true);
                run.team(rows,GatherGrad{b,a.x,e.radial,e.dr,x});
                run.map(n,w,Segments{b,x,e.radial,a.delta,6.f,false});
            }
            radialMLP(m,e,rows,b,true,savedBuf!=nullptr);
            run.map(n,1,PairForce{b,force});
        });
    }
    void spectral(const Layer& block,float* residual,float* out,bool reverse) {
        norm(n,block.preAtom,residual,a.x);
        run.map(n,c,Scalar{c,w,a.x,a.scalar,false});
        linear(n,block.scalar,a.scalar,a.gates);
        run.so3(n,p.H,block.spectral[0],a.x,a.projection,false);
        Gate gate{{a.projection,L,c,n,0},{a.activated,L,c,n,0},a.gates,a.dgate,reverse};
        if (!reverse) {
            run.map(n,c,gate);
            run.so3(n,p.H,block.spectral[1],a.activated,out,false);
            run.map(n,w,Residual{out,residual,out,w});
        } else {
            run.so3(n,p.H,block.spectral[1],a.grad,a.activated,true);
            run.map(n,c,gate);
            run.so3(n,p.H,block.spectral[0],a.projection,a.delta,true);
            linear(n,block.scalar,a.dgate,a.ds,true);
            run.map(n,c,Scalar{c,w,a.ds,a.delta,true});
            norm(n,block.preAtom,residual,a.grad,a.delta,nullptr,true);
        }
    }
    void head(float* input,bool forces,bool energy) {
        norm(n,p.norm,input,a.x);
        run.trace("norm",a.x,a.stride);
        run.map(n,c,Scalar{c,w,a.x,a.scalar,false});
        linear(n,p.head[0],a.scalar,a.projection);
        run.map(n,c,Activate{c,a.projection,a.activated,false});
        linear(n,p.head[1],a.activated,a.gates);
        run.map(n,c,Activate{c,a.gates,a.scalar,false});
        linear(n,p.head[2],a.scalar,a.ds);
        run.trace("energy_block",a.ds,n);
        if (energy) run.energy(a.ds,n);
        if (forces) {
            run.map(n,1,Seed{a.ds,p.scale});
            linear(n,p.head[2],a.ds,a.scalar,true);
            run.map(n,c,Activate{c,a.gates,a.scalar,true});
            linear(n,p.head[1],a.scalar,a.activated,true);
            run.map(n,c,Activate{c,a.projection,a.activated,true});
            linear(n,p.head[0],a.activated,a.scalar,true);
            run.zero(a.delta,a.stride);
            run.map(n,c,Scalar{c,w,a.scalar,a.delta,true});
            norm(n,p.norm,input,a.grad,a.delta);
        }
    }
public:
    Network(Backend& engine,const Parameters& params,float* memory,Vec* f):
        run(engine),p(params),a(p,memory),scratch(memory+a.total),force(f),
        n(p.N),c(p.C),L(p.L),w(c*p.H) {}
    void evaluate(bool forces,bool energy) {
        run.map(n,w,Embed{p.z,p.sphere,p.csd,a.saved,w,c});
        edges(nullptr,0,a.saved,false,forces);
        run.trace("edge_degree_embedding",a.saved,a.stride);
        float* x=a.saved;
        for (size_t i=0;i<p.layers.size();i++,x+=2*a.stride) {
            const Layer& block=p.layers[i];
            float* residual=x+a.stride;
            norm(n,block.preEdge,x,a.x,nullptr,p.csd);
            run.copy(residual,x,a.stride);
            edges(&block,int(i)+1,residual,false,forces);
            float* output=residual+a.stride;
            spectral(block,residual,output,false);
            run.trace("blocks."+std::to_string(i),output,a.stride);
            if (L==2) run.team(3,Balance{n,w,output,float(p.Q)});
        }
        head(x,forces,energy);
        if (!forces) return;
        for (int i=int(p.layers.size())-1;i>=0;i--) {
            const Layer& block=p.layers[i];
            x-=2*a.stride;
            if (L==2) run.team(3,Balance{n,w,a.grad,0});
            spectral(block,x+a.stride,nullptr,true);
            norm(n,block.preEdge,x,a.x,nullptr,p.csd);
            edges(&block,i+1,nullptr,true,true);
            norm(n,block.preEdge,x,a.grad,a.delta,nullptr,true);
        }
        edges(nullptr,0,nullptr,true,true);
    }
};
}
