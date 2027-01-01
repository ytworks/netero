#include "gpu.h"
#include "neighbors.cuh"
#include "dense.cuh"
#include <array>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <utility>

namespace netero {
namespace cuda_native {
void check(cudaError_t error) {
    if (error!=cudaSuccess) throw std::runtime_error(std::string("UMA CUDA: ")+cudaGetErrorString(error));
}
template<class T> struct Device {
    T* p=nullptr;
    size_t capacity=0;
    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device() {if (p) cudaFree(p);}
    void reserve(size_t n) {
        if (capacity>=n) return;
        if (n>SIZE_MAX/sizeof(T)) throw std::overflow_error("workspace too large");
        if (p) {check(cudaFree(p)); p=nullptr; capacity=0;}
        check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
        capacity=n;
    }
    void copy(const T* src,size_t size,cudaStream_t queue) {
        reserve(size);
        if (size) check(cudaMemcpyAsync(p,src,size*sizeof(T),cudaMemcpyHostToDevice,queue));
    }
};
__global__ void rotations(const GridState* state,const Edge* edges,Jet* rot,const Basis* basis,int L) {
    int row=threadIdx.x, i=blockIdx.x;
    if (i>=state->total || row>=5*L-1) return;
    for (int l=0;l<=L;l++) {
        int m=l<2?l:2;
        if (row<2*m+1) {
            rotateRow(edges[i],l,row-m,*basis,rot+size_t(i)*rotationSize(L));
            return;
        }
        row-=2*m+1;
    }
}
template<bool Back,int Kind> __global__ void compute(Step step,const GridState* state) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=step.threads(state->total,Back)) return;
    if constexpr (Kind==Gather || Kind==Scatter) {
        step.op.code=Kind;
        step.rotate<Back>(i);
    } else step.run<Back>(i);
}
__global__ void seed(float* values,int n,float scale) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<n) values[j]=scale;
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
    if (tid==0) *output=partial[0]*scale+offset;
}

struct Capture {
    cudaGraphExec_t instance=nullptr;
    bool recorded=false;
    void reset() {if (instance) cudaGraphExecDestroy(instance); instance=nullptr;}
    ~Capture(){reset();}
};
}
using namespace cuda_native;
struct GpuEngine::Impl {
    Model m;
    Dense dense;
    bool graph,grid;
    int stride=0,capacity=0;
    long long captures=0,replays=0,recaptures=0;
    std::vector<size_t> woffset;
    Device<float> weights,arena;
    Device<double> sum;
    Device<Vec> base,shift,force;
    Device<Jet> rotationsData;
    Device<Edge> edges;
    Device<Image> candidates;
    Device<int> indices;
    Device<GridState> flags;
    Device<Basis> basis;
    std::unique_ptr<Layout> layout[2];
    std::array<Capture,4> graphs;
    cudaStream_t captureStream=nullptr,queue=nullptr;
    cudaEvent_t ready=nullptr;

    Impl(const std::string& file,const std::vector<int>& z,const std::string& task,int charge,
         int spin,void* stream,bool graph,const std::string& backend)
        :m(file,z,task,charge,spin),dense(backend),graph(graph),grid(m.n>=64) {
        queue=static_cast<cudaStream_t>(stream);
        if (auto mode=getenv("NETERO_SEARCH")) grid=std::string(mode)=="cells";
        size_t size=0;
        for (const auto& op:m.ops) {
            woffset.push_back(size);
            size=(size+op.count+63)/64*64;
        }
        weights.reserve(size);
        for (size_t i=0;i<m.ops.size();i++) {
            auto& w=m.ops[i].weights;
            if (w.empty()) continue;
            check(cudaMemcpyAsync(weights.p+woffset[i],w.data(),w.size()*sizeof(float),
                                  cudaMemcpyHostToDevice,queue));
        }
        Basis hostBasis;
        basis.copy(&hostBasis,1,queue);
        indices.reserve(4*m.n);
        force.reserve(m.n); base.reserve(m.n); shift.reserve(m.n); sum.reserve(1);
        int initial=m.n*std::min(32,std::max(1,m.n-1));
        if (auto v=getenv("NETERO_EDGE_CAPACITY")) initial=std::max(1,std::stoi(v));
        grow(std::min(64,m.n+8),initial);
        check(cudaStreamSynchronize(queue)); // release host tensors only after upload
        for (auto& op:m.ops) std::vector<float>().swap(op.weights);
        check(cudaStreamCreateWithFlags(&captureStream,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        check(cudaEventRecord(ready,queue));
    }
    ~Impl() {
        if (ready) {cudaEventSynchronize(ready); cudaEventDestroy(ready);}
        if (captureStream) cudaStreamDestroy(captureStream);
    }
    void grow(int degree,int count) {
        if (degree<=0 || count<=0 || size_t(degree)*m.n>INT32_MAX)
            throw std::overflow_error("UMA edge capacity exceeds 32-bit indices");
        for (auto& g:graphs) g.reset();
        stride=degree; capacity=count;
        candidates.reserve(size_t(stride)*m.n); edges.reserve(capacity);
        rotationsData.reserve(size_t(capacity)*rotationSize(m.l));
        for (int i=0;i<2;i++) layout[i]=std::make_unique<Layout>(m,capacity,i!=0);
        arena.reserve(std::max(layout[0]->size,layout[1]->size));
        GridState init{};
        init.rebuild=1;
        flags.copy(&init,1,queue);
        check(cudaMemsetAsync(base.p,0,m.n*sizeof(Vec),queue));
    }
    GridState status() const {
        GridState result;
        check(cudaMemcpyAsync(&result,flags.p,sizeof(result),cudaMemcpyDeviceToHost,queue));
        check(cudaStreamSynchronize(queue));
        if (result.invalid) throw std::runtime_error("invalid UMA coordinates or cell");
        return result;
    }
    void neighbors(const float* xyz,const float* box) {
        int n=m.n, blocks=(n+127)/128;
        for (;;) {
            Search g{m,flags.p,stride,capacity,grid,indices.p,indices.p+n,indices.p+2*n,
                     indices.p+3*n,base.p,shift.p,candidates.p,edges.p};
            checkBox<<<1,1,0,queue>>>(g,box);
            checkMove<<<blocks,128,0,queue>>>(g,xyz);
            clearGrid<<<blocks,128,0,queue>>>(g);
            binAtoms<<<blocks,128,0,queue>>>(g,xyz);
            buildCandidates<<<blocks,128,0,queue>>>(g,xyz);
            compact<false><<<blocks,128,0,queue>>>(g,xyz);
            prefix<<<1,1,0,queue>>>(g);
            compact<true><<<blocks,128,0,queue>>>(g,xyz);
            check(cudaPeekAtLastError());
            // Confirm capacity and invalid-input flags before entering the
            // fixed-size graph. Only neighbor metadata is copied to the host.
            auto info=status();
            if (info.degree<=stride && info.total<=capacity) break;
            grow(info.degree>stride?info.degree+info.degree/4:stride,
                 info.total>capacity?info.total+info.total/4:capacity);
        }
    }
    template<bool Back> void launch(Step s,cudaStream_t stream) {
        int rows=s.op.edge?capacity:m.n;
        if (s.op.code==Linear) {
            if (dense.mode=="custom") {
                const int r=s.op.p?s.op.p:1,cols=(Back?s.aw:s.op.width)/r;
                const int tiles=(rows*r+15)/16,y=std::min(65535,tiles);
                dim3 dim((cols+15)/16,y,(tiles+y-1)/y);
                customGemm<Back><<<dim,dim3(16,16),0,stream>>>(s,flags.p);
            } else dense.run<Back>(s,rows,stream);
            return;
        }
        unsigned blocks=(s.threads(capacity,Back)+255)/256;
        if (s.op.code==Gather) compute<Back,Gather><<<blocks,256,0,stream>>>(s,flags.p);
        else if (s.op.code==Scatter) compute<Back,Scatter><<<blocks,256,0,stream>>>(s,flags.p);
        else compute<Back,-1><<<blocks,256,0,stream>>>(s,flags.p);
    }
    void network(cudaStream_t stream,bool forces,bool energy) {
        const Layout& plan=*layout[forces];
        int count=int(m.ops.size());
        auto step=[&](int i) {
            return makeStep(m,plan,i,arena.p,weights.p+woffset[i],edges.p,rotationsData.p,force.p);
        };
        auto clear=[&](float* dst,int i) {
            size_t rows=m.ops[i].edge?capacity:m.n;
            check(cudaMemsetAsync(dst,0,rows*m.ops[i].width*sizeof(float),stream));
        };
        rotations<<<capacity,32,0,stream>>>(flags.p,edges.p,rotationsData.p,basis.p,m.l);
        for (int i=0;i<count;i++) {
            auto s=step(i);
            if (s.op.code==Scatter || (s.op.edge && dense.mode!="custom")) clear(s.out,i);
            launch<false>(s,stream);
        }
        if (energy) reduceEnergy<<<1,256,0,stream>>>(arena.p+plan.value.back(),sum.p,m.n,m.scale,m.offset);
        if (forces) {
            check(cudaMemsetAsync(force.p,0,sizeof(Vec)*m.n,stream));
            for (int i=count-1;i>=0;--i) {
                if (plan.recompute[i]>=0) {
                    for (int t=plan.recompute[i];t<i;t++) {
                        auto tmp=step(t);
                        if (dense.mode!="custom") clear(tmp.out,t);
                        launch<false>(tmp,stream);
                    }
                }
                for (int j:plan.clear[i]) {
                    if (j==count-1)
                        seed<<<(m.n+255)/256,256,0,stream>>>(arena.p+plan.grad[j],m.n,float(m.scale));
                    else clear(arena.p+plan.grad[j],j);
                }
                launch<true>(step(i),stream);
            }
        }
        check(cudaPeekAtLastError());
    }
    double evaluate(const float* xyz,const float* box,float* f,void* stream,bool energy) {
        auto current=static_cast<cudaStream_t>(stream);
        if (current!=queue) check(cudaStreamWaitEvent(current,ready,0));
        queue=current;
        if (m.n==1 && !box && m.ops[0].code==Constant && m.ops[0].p) {
            if (m.ops[0].p!=1) throw std::runtime_error("isolated atom reference unavailable");
            if (f) check(cudaMemsetAsync(f,0,3*sizeof(float),queue));
            check(cudaEventRecord(ready,queue));
            return energy?m.ops[0].coeff:0;
        }
        neighbors(xyz,box);
        if (!graph) network(queue,f!=nullptr,energy);
        else {
            auto& slot=graphs[2*int(f!=nullptr)+int(energy)];
            if (!slot.instance) {
                cudaGraph_t recording=nullptr;
                check(cudaStreamBeginCapture(captureStream,cudaStreamCaptureModeThreadLocal));
                try {network(captureStream,f!=nullptr,energy);}
                catch (...) {
                    cudaStreamEndCapture(captureStream,&recording);
                    if (recording) cudaGraphDestroy(recording);
                    throw;
                }
                check(cudaStreamEndCapture(captureStream,&recording));
                auto result=cudaGraphInstantiate(&slot.instance,recording,0);
                cudaGraphDestroy(recording);
                check(result);
                if (slot.recorded) ++recaptures;
                slot.recorded=true;
                ++captures;
                check(cudaGraphLaunch(slot.instance,queue));
            } else {
                check(cudaGraphLaunch(slot.instance,queue));
                ++replays;
            }
        }
        if (f) check(cudaMemcpyAsync(f,force.p,m.n*sizeof(Vec),cudaMemcpyDeviceToDevice,queue));
        double result=0;
        if (energy) {
            check(cudaMemcpyAsync(&result,sum.p,sizeof(result),cudaMemcpyDeviceToHost,queue));
            check(cudaStreamSynchronize(queue));
        }
        check(cudaEventRecord(ready,queue));
        return result;
    }
};
GpuEngine::GpuEngine(const std::string& path,const std::vector<int>& atoms,const std::string& task,
                     int q,int spin,void* queue,bool graph,const std::string& backend)
  :state(new Impl(path,atoms,task,q,spin,queue,graph,backend)) {}
GpuEngine::~GpuEngine()=default;
long long GpuEngine::captures() const {return state->captures;}
long long GpuEngine::replays() const {return state->replays;}
long long GpuEngine::recaptures() const {return state->recaptures;}
long long GpuEngine::edges() const {return state->status().total;}
double GpuEngine::evaluate(const float* x,const float* box,float* f,void* stream,bool energy) {
    return state->evaluate(x,box,f,stream,energy);
}
}
