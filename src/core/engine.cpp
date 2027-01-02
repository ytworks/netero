#include "netero.h"
#include "network.h"
#include <numeric>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <map>
#include <stdexcept>

namespace netero {
namespace {
constexpr float skin=0.6f;
using Key=std::array<int,3>;
struct Neighbors {
    std::vector<Image> candidates;
    std::vector<Vec> old;
    std::vector<float> oldBox;
    size_t builds=0;
    void update(const Model& model,const std::vector<Vec>& xyz,const std::vector<float>& box) {
        const float radius=model.cutoff+skin;
        bool rebuild=old.empty() || oldBox!=box;
        for (int i=0;!rebuild && i<model.n;i++) {
            Vec d=old[i]-xyz[i];
            rebuild=dot(d,d)>=skin*skin/4;
        }
        if (!rebuild) return;
        Cell cell;
        if (!cell.init(box.empty()?nullptr:box.data())) throw std::runtime_error("singular cell");
        for (Vec p:xyz) if (!cell.validImage(p)) throw std::runtime_error("invalid image coordinate");
        auto extent=[radius](Vec v){
            float count=ceilf(radius*sqrtf(dot(v,v)));
            if (!(count<=indexLimit)) throw std::overflow_error("cell image range exceeds 32-bit indices");
            return int(count);
        };
        int nx=extent(cell.ra),ny=extent(cell.rb),nz=extent(cell.rc);
        candidates.clear();
        auto key=[radius](Vec v)->Key {
            return {binIndex(v.x/radius),binIndex(v.y/radius),binIndex(v.z/radius)};
        };
        const char* search=std::getenv("NETERO_SEARCH");
        bool grid=search?std::string(search)=="cells":model.n>=64;
        std::map<Key,std::vector<int>> bins;
        // Wrap by atom, retaining the integer translation even across multiple images.
        std::vector<Vec> shift;
        for (Vec v:xyz) shift.push_back(cell.shift(int(floorf(dot(cell.ra,v))),
            int(floorf(dot(cell.rb,v))),int(floorf(dot(cell.rc,v)))));
        if (grid) {
            for (int i=0;i<model.n;i++) bins[key(xyz[i]-shift[i])].push_back(i);
        }
        for (int dst=0;dst<model.n;dst++)
        for (int x=-nx;x<=nx;x++) for (int y=-ny;y<=ny;y++) for (int z=-nz;z<=nz;z++) {
            Vec t=cell.shift(x,y,z)+shift[dst];
            auto insert=[&](int src){
                Vec s=t-shift[src], d=xyz[src]-xyz[dst]+s;
                if (dot(d,d)<=radius*radius && (dst!=src || x || y || z))
                    candidates.push_back({src,dst,s});
            };
            if (!grid) {for (int i=0;i<model.n;i++) insert(i); continue;}
            auto k=key(xyz[dst]-t);
            for (int a=-1;a<=1;a++) for(int b=-1;b<=1;b++) for(int c=-1;c<=1;c++) {
                auto it=bins.find({k[0]+a,k[1]+b,k[2]+c});
                if (it!=bins.end()) for (int i:it->second) insert(i);
            }
        }
        old=xyz; oldBox=box; ++builds;
    }
    void active(const Model& model,const std::vector<Vec>& xyz,std::vector<Edge>& edges) {
        edges.clear();
        for (const auto& e:candidates) {
            Vec d=xyz[e.src]-xyz[e.dst]+e.shift;
            float d2=dot(d,d);
            if (d2>0.f && d2<=model.cutoff*model.cutoff)
                edges.push_back({e.src,e.dst,(1/sqrtf(d2))*d,d2});
        }
        std::stable_sort(edges.begin(),edges.end(),[](auto& a,auto& b){
            return a.dst!=b.dst?a.dst<b.dst:a.d<b.d;
        });
        size_t kept=0;
        for (size_t i=0,j;i<edges.size();i=j) {
            for (j=i+1;j<edges.size() && edges[j].dst==edges[i].dst;j++) {}
            // FAIR-Chem non-strict threshold is zero-based, in squared angstroms.
            float limit=j-i>size_t(model.maxNeighbors)?edges[i+model.maxNeighbors].d+0.01f:model.cutoff*model.cutoff;
            for (size_t k=i;k<j && edges[k].d<=limit;k++) {
                Edge e=edges[k]; e.d=sqrtf(e.d); edges[kept++]=e;
            }
        }
        edges.resize(kept);
    }
};
}
struct Serial {
    static constexpr int rank=0,size=1;
    float sum(float v) const {return v;}
    Vec vectorSum(Vec v) const {return v;}
};

struct Engine::Impl {
    Model model;
    Parameters params;
    int chunk;
    GeometryPlan plan;
    GeometryStats stats;
    int allocated=0;
    std::unique_ptr<unsigned char[]> cache;
    Basis basis;
    Neighbors neighbors;
    std::vector<Vec> xyz,force,derivative;
    std::vector<float> box,arena;
    std::vector<Edge> pairs;
    std::vector<Jet> rotations;
    std::vector<int> order,src,dst;
    std::string traceDir;
    double result=0;
    Impl(const std::string& path,const std::vector<int>& atoms,const std::string& task,int q,int s,int cap,int cacheMiB):
        model(path,atoms,task,q,s),
        params(model,[&](const std::string& name,int count) {
            const auto& a=model.tensors.at(name);
            if (int(a.size())!=count) throw std::runtime_error("Unexpected tensor shape "+name);
            return a.data();
        },model.csd.data(),model.z.data()),chunk(chunkLimit(cap)),
        plan(model.n,model.l,chunk,cacheMiB,reuseGeometry()),
        xyz(atoms.size()),force(atoms.size()),src(atoms.size()+1),dst(atoms.size()+1) {}

    template<class F> void map(int n,int w,F f) {
        for(int i=0;i<n;i++) for(int j=0;j<w;j++) f(i,j);
    }
    template<class F> void team(int n,F f) {
        for(int i=0;i<n;i++) f(i,Serial{});
    }
    void gemm(int rows,Matrix a,const float* x,float* y,bool back,float alpha,bool add) {
        for (int i=0;i<rows;i++) {
            if (back) {
                if (!add) std::fill_n(y,a.k,0.f);
                for (int j=0;j<a.n;j++) {
                    float g=x[j]*alpha;
                    for (int k=0;k<a.k;k++) y[k]+=g*a.w[j*a.k+k];
                }
                x+=a.n; y+=a.k;
            } else {
                for (int j=0;j<a.n;j++) {
                    float v=a.bias?a.bias[j]:0;
                    for (int k=0;k<a.k;k++) v+=a.w[j*a.k+k]*x[k];
                    y[j]=(add?y[j]:0)+alpha*v;
                }
                x+=a.k; y+=a.n;
            }
        }
    }
    void so2(const Convolution& conv,Planes in,Planes out,bool back) {
        int rows=in.rows;
        gemm(rows,conv.m0,in.x,out.x,back,1.f,false);
        for (int m=1;m<=2;m++) so2Pair(rows,conv.positive[m-1],in.pair(m),out.pair(m),back);
    }
    template<class A,class B> void fork(A fa,B fb) {fa(); fb();}
    void so2Pair(int rows,Matrix re,const float* x,float* y,bool back) {
        Matrix im=re;
        im.w+=size_t(im.k)*im.n;
        int k=re.k,n=re.n;
        for (int i=0;i<rows;i++) {
            if (back) {
                const float *yp=x+size_t(i)*2*n,*ym=yp+n;
                float *xp=y+size_t(i)*2*k,*xm=xp+k;
                gemm(1,re,yp,xp,true,1.f,false);
                gemm(1,im,ym,xp,true,1.f,true);
                gemm(1,re,ym,xm,true,1.f,false);
                gemm(1,im,yp,xm,true,-1.f,true);
            } else {
                const float *xp=x+size_t(i)*2*k,*xm=xp+k;
                float *yp=y+size_t(i)*2*n,*ym=yp+n;
                gemm(1,re,xp,yp,false,1.f,false);
                gemm(1,im,xm,yp,false,-1.f,true);
                gemm(1,re,xm,ym,false,1.f,false);
                gemm(1,im,xp,ym,false,1.f,true);
            }
        }
    }
    void so3(int n,int H,Matrix a,const float* x,float* y,bool back,const float* residual=nullptr) {
        for(int i=0;i<n;i++) for(int j=0;j<H;j++) {
            Matrix m=a;
            m.w+=degree(j)*a.k*a.n;
            if (j) m.bias=nullptr;
            size_t offset=(size_t(i)*H+j)*a.k;
            gemm(1,m,x+offset,y+offset,back,1,false);
            if (!back && residual)
                for (int ch=0;ch<a.n;++ch) y[offset+ch]+=residual[offset+ch];
        }
    }
    void scalarLinearFwd(int rows,int stride,Matrix a,const float* x,float* tmp,float* y) {
        map(rows,a.k,Scalar{a.k,stride,x,tmp,false});
        gemm(rows,a,tmp,y,false,1.f,false);
    }
    bool fastHead(const Parameters&,const Nodes&,float*,bool,bool) {return false;}
    bool hasBatchedRadial() const {return false;}
    template<class F> Batch beginBatchedForward(bool,F) {return {};}
    float* batchedRadialPtr(int) {return nullptr;}
    const float* batchedRadialBias(int) {return nullptr;}
    float* batchedRadVPtr(int) {return nullptr;}
    float* batchedBlkFirst(int) {return nullptr;}
    float* batchedBlkLast(int) {return nullptr;}
    void zeroDerivative(int) {}
    void launchAsyncGatherLast(Batch,const float*,const float*,const float*,float*,Planes,Matrix,float*) {}
    void waitAsyncGatherLast() {}
    void finishBatchedBackward(Batch,float*,Vec*) {}
    float* edgeCache(int) {return nullptr;}
    float* nodeCache(int) {return nullptr;}
    float* sharedFeatures() {return nullptr;}
    void zero(float* x,size_t n) {std::fill_n(x,n,0.f);}
    void copy(float* y,const float* x,size_t n) {std::copy_n(x,n,y);}
    void energy(const float* e,int n) {
        result=std::accumulate(e,e+n,0.)*model.scale+model.offset;
    }
    void trace(const std::string& name,const float* x,size_t count) {
        if (traceDir.empty()) return;
        std::ofstream out(traceDir+"/"+name+".f32",std::ios::binary);
        out.write(reinterpret_cast<const char*>(x),count*sizeof(float));
        if (!out) throw std::runtime_error("cannot write layer trace");
    }
    void prepareGeometry(int total) {
        int requested=plan.needed(total);
        if (requested>allocated) {
            cache.reset();
            while (requested) {
                cache.reset(new(std::nothrow) unsigned char[size_t(requested)*plan.stride]);
                if (cache) break;
                requested/=2;
            }
            allocated=requested;
        }
        int width=std::min(chunk,total);
        rotations.resize(size_t(width)*rotationSize(model.l));
        order.resize(width);
        plan.scratch={rotations.data(),order.data(),src.data(),dst.data()};
        plan.extra=cache.get();
    }

    template<class F> void chunks(bool first,F fn) {
        auto current=plan;
        current.slots=allocated;
        int total=int(pairs.size());
        stats.cachedChunks=current.retained(total);
        for (int i=0;i<total;) {
            Window window=current.select(i,total,first);
            int rows=window.count;
            if (window.build) {
                ++stats.builds;
                auto& g=window.geometry;
                std::fill_n(g.srcOffsets,model.n+1,0);
                std::fill_n(g.dstOffsets,model.n+1,0);
                for (int j=0;j<rows;j++) {
                    auto& edge=pairs[i+j];
                    ++g.srcOffsets[edge.src+1]; ++g.dstOffsets[edge.dst+1];
                    for(int l=0;l<=model.l;l++)
                        for(int m=-std::min(2,l);m<=std::min(2,l);m++)
                            rotateRow(edge,l,m,basis,g.rotations+j*rotationSize(model.l));
                }
                std::partial_sum(g.srcOffsets,g.srcOffsets+model.n+1,g.srcOffsets);
                std::partial_sum(g.dstOffsets,g.dstOffsets+model.n+1,g.dstOffsets);
                std::vector<int> cursor(g.srcOffsets,g.srcOffsets+model.n);
                for (int j=0;j<rows;j++) g.bySrc[cursor[pairs[i+j].src]++]=j;
            } else ++stats.reuses;
            fn(Batch{model.l,model.c,rows,&window,pairs.data(),derivative.data()});
            i+=rows;
        }
    }
    double run(const double* pos,const double* pbc,double* f) {
        const int n=model.n;
        stats={};
        for (int i=0;i<n;i++) {
            xyz[i]={float(pos[3*i]),float(pos[3*i+1]),float(pos[3*i+2])};
            if (!validPosition(xyz[i])) throw std::runtime_error("invalid UMA coordinate");
        }
        if (!pbc && model.isolatedLookup) {
            if (!model.isolatedAvailable) throw std::runtime_error("isolated atom reference unavailable");
            if (f) std::fill_n(f,3,0.0);
            pairs.clear();
            return model.isolatedEnergy;
        }
        if (pbc) box.assign(pbc,pbc+9); else box.clear();
        neighbors.update(model,xyz,box);
        neighbors.active(model,xyz,pairs);
        if (pairs.size()>INT32_MAX) throw std::overflow_error("UMA edge count exceeds 32-bit indices");
        const int E=int(pairs.size());
        if (!traceDir.empty()) {
            std::ofstream output(traceDir+"/edges.tsv");
            output.precision(9);
            for (const Edge& e:pairs) {
                auto v=e.d*e.u;
                output<<e.src<<'\t'<<e.dst<<'\t'<<v.x<<'\t'<<v.y<<'\t'<<v.z<<'\n';
            }
            if (!output) throw std::runtime_error("cannot write edge trace");
        }
        int rows=std::min(chunk,E);
        prepareGeometry(E);
        derivative.resize(rows);
        arena.resize(Nodes(params,nullptr).total+Chunk(params,rows,nullptr).total);
        std::fill(force.begin(),force.end(),Vec{});
        Network<Impl>(*this,params,arena.data(),force.data()).evaluate(f!=nullptr,true);
        if (f) for (int i=0;i<n;i++) {
            f[3*i]=force[i].x; f[3*i+1]=force[i].y; f[3*i+2]=force[i].z;
        }
        return result;
    }
};
Engine::Engine(const std::string& file,const std::vector<int>& atoms,const std::string& task,
               int q,int spin,int chunkSize,int cacheMiB)
    :state(new Impl(file,atoms,task,q,spin,chunkSize,cacheMiB)) {}
Engine::~Engine()=default;
double Engine::evaluate(const double* pos,const double* box,double* f){return state->run(pos,box,f);}
size_t Engine::edges() const {return state->pairs.size();}
size_t Engine::rebuilds() const {return state->neighbors.builds;}
size_t Engine::geometryCacheBytes() const {return state->allocated*state->plan.stride;}
int Engine::geometryCachedChunks() const {return state->stats.cachedChunks;}
long long Engine::geometryBuildCount() const {return state->stats.builds;}
long long Engine::geometryReuseCount() const {return state->stats.reuses;}
void Engine::trace(const std::string& dir){state->traceDir=dir;}
}
