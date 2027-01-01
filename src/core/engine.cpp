#include "netero.h"
#include "ops.h"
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
        candidates.clear();
        auto key=[radius](Vec v)->Key {
            return {int(floorf(v.x/radius)),int(floorf(v.y/radius)),int(floorf(v.z/radius))};
        };
        const char* search=std::getenv("NETERO_SEARCH");
        bool grid=search?std::string(search)=="cells":model.n>=64;
        std::map<Key,std::vector<int>> bins;
        if (grid) for (int i=0;i<model.n;i++) bins[key(xyz[i])].push_back(i);
        // Wrap by atom, retaining the integer translation even across multiple images.
        std::vector<Vec> shift;
        for (Vec v:xyz) shift.push_back(cell.shift(int(floorf(dot(cell.ra,v))),
            int(floorf(dot(cell.rb,v))),int(floorf(dot(cell.rc,v)))));
        if (grid && cell.periodic) {
            bins.clear();
            for (int i=0;i<model.n;i++) bins[key(xyz[i]-shift[i])].push_back(i);
        }
        auto extent=[radius](Vec v){return int(ceilf(radius*sqrtf(dot(v,v))));};
        int nx=extent(cell.ra),ny=extent(cell.rb),nz=extent(cell.rc);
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
struct Engine::Impl {
    Model model;
    Basis basis;
    Neighbors neighbors;
    std::vector<Vec> xyz,force;
    std::vector<float> box,arena;
    std::vector<Edge> pairs;
    std::vector<Jet> D;
    std::string traceDir;
    Impl(const std::string& path,const std::vector<int>& atoms,const std::string& task,int q,int s):
        model(path,atoms,task,q,s),xyz(atoms.size()),force(atoms.size()) {}
    double run(const double* pos,const double* pbc,double* f) {
        const int n=model.n, count=int(model.ops.size());
        if (n==1 && !pbc && model.ops[0].code==Constant && model.ops[0].p) {
            if (model.ops[0].p!=1) throw std::runtime_error("isolated atom reference unavailable");
            if (f) std::fill_n(f,3,0.0);
            pairs.clear();
            return model.ops[0].coeff;
        }
        for (int i=0;i<n;i++) {
            xyz[i]={float(pos[3*i]),float(pos[3*i+1]),float(pos[3*i+2])};
            if (!std::isfinite(dot(xyz[i],xyz[i]))) throw std::runtime_error("nonfinite coordinate");
        }
        if (pbc) box.assign(pbc,pbc+9); else box.clear();
        neighbors.update(model,xyz,box);
        neighbors.active(model,xyz,pairs);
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
        D.resize(E*rotationSize(model.l));
        for (int i=0;i<E;i++) for (int l=0;l<=model.l;l++)
            for (int m=-std::min(2,l);m<=std::min(2,l);m++)
                rotateRow(pairs[i],l,m,basis,D.data()+i*rotationSize(model.l));
        Layout layout(model,std::max(1,E),f!=nullptr);
        arena.resize(layout.size);
        auto step=[&](int i) {
            return makeStep(model,layout,i,arena.data(),model.ops[i].weights.data(),
                            pairs.data(),D.data(),force.data());
        };
        auto elements=[&](int i) {return size_t(model.ops[i].edge?E:n)*model.ops[i].width;};
        for (int i=0;i<count;i++) {
            Step s=step(i);
            if (s.op.code==Scatter) std::fill_n(s.out,elements(i),0.f);
            for (size_t j=0,end=s.threads(E,false);j<end;j++) s.run<false>(j);
            if (!traceDir.empty()) {
                std::ofstream out(traceDir+"/"+std::to_string(i)+".f32",std::ios::binary);
                out.write(reinterpret_cast<char*>(s.out),elements(i)*sizeof(float));
                if (!out) throw std::runtime_error("cannot write op trace");
            }
        }
        double energy=0;
        for (int i=0;i<n;i++) energy+=arena[layout.value.back()+i];
        if (f) {
            std::fill(force.begin(),force.end(),Vec{});
            for (int i=count-1;i>=0;i--) {
                if (layout.recompute[i]>=0) {
                    for (int t=layout.recompute[i];t<i;t++) {
                        Step tmp=step(t);
                        for (size_t j=0,end=tmp.threads(E,false);j<end;j++) tmp.run<false>(j);
                    }
                }
                for (int ix:layout.clear[i])
                    std::fill_n(arena.data()+layout.grad[ix],elements(ix),ix==count-1?float(model.scale):0.f);
                Step s=step(i);
                for (size_t j=0,end=s.threads(E,true);j<end;j++) s.run<true>(j);
            }
            for (int i=0;i<n;i++) {
                f[3*i]=force[i].x; f[3*i+1]=force[i].y; f[3*i+2]=force[i].z;
            }
        }
        return energy*model.scale+model.offset;
    }
};
Engine::Engine(const std::string& file,const std::vector<int>& atoms,const std::string& task,int q,int spin):
    state(new Impl(file,atoms,task,q,spin)) {}
Engine::~Engine()=default;
double Engine::evaluate(const double* pos,const double* box,double* f){return state->run(pos,box,f);}
size_t Engine::edges() const {return state->pairs.size();}
size_t Engine::rebuilds() const {return state->neighbors.builds;}
void Engine::trace(const std::string& dir){state->traceDir=dir;}
}
