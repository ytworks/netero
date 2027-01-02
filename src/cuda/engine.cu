#include "gpu.h"
#include "graph.cuh"
#include "fast_ops.cuh"
#include "dense.cuh"
#include "workspace.h"
#include <array>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace netero {
namespace cuda_native {
// One pinned word per Context. Only faulting launches write it. Access
// from the CPU requires an observed completion event or a stream fence.
struct FaultNotice {
    int *host=nullptr,*device=nullptr;
    FaultNotice() {
        check(cudaHostAlloc(reinterpret_cast<void**>(&host),sizeof(int),cudaHostAllocMapped));
        *host=0;
        auto result=cudaHostGetDevicePointer(reinterpret_cast<void**>(&device),host,0);
        if (result!=cudaSuccess) {cudaFreeHost(host); check(result);}
    }
    ~FaultNotice() {cudaFreeHost(host);}
};
template<class T> struct Device {
    T* p=nullptr;
    Device()=default;
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device(){if(p) cudaFree(p);}
    void allocate(size_t n) {
        if (p || n>SIZE_MAX/sizeof(T)) throw std::overflow_error("invalid UMA workspace size");
        if (!n) return;
        auto result=cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T));
        if (result==cudaErrorMemoryAllocation) {
            cudaGetLastError();
            throw DeviceOutOfMemory();
        }
        check(result);
    }
    void upload(const T* src,size_t n,cudaStream_t stream) {
        allocate(n);
        check(cudaMemcpyAsync(p,src,n*sizeof(T),cudaMemcpyHostToDevice,stream));
    }
};
// Allocation and all shape-dependent temporaries are committed as one unit.
// Mandatory buffers survive a failed growth attempt. Graphs referring to
// a reclaimed optional slab must be recaptured, even after a failed retry.
struct Storage {
    int stride,capacity,rows;
    Device<Image> candidates;
    Device<Edge> edges;
    Device<Jet> rotation;
    Device<Vec> derivative;
    Device<int> key,sorted,index,order;
    Device<float> arena,actArena;
    std::vector<float*> actLayers,nodeLayers;
    float* actFeatures=nullptr;
    Storage(const Parameters& p,int degree,int chunk,bool cacheAct,cudaStream_t stream)
        :stride(degree),capacity(degree*p.N),rows(int(std::min(size_t(chunk),(size_t(capacity)+15)/16*16))) {
        candidates.allocate(capacity); edges.allocate(capacity);
        rotation.allocate(size_t(rows)*rotationSize(p.L)); derivative.allocate(rows);
        key.allocate(rows); sorted.allocate(rows); index.allocate(rows); order.allocate(rows);
        size_t size=Nodes(p,nullptr).total+Chunk(p,rows,nullptr).total;
        arena.allocate(size);
        check(cudaMemsetAsync(arena.p,0,size*sizeof(float),stream));
        if (cacheAct && capacity<=chunk) {
            size_t featSz=(size_t(rows)*(p.B+2*p.C)+63)/64*64;
            size_t initSz=SavedEdge(p,rows,true,nullptr).total;
            size_t blkSz=SavedEdge(p,rows,false,nullptr).total;
            size_t nodeSz=SavedNode(p,nullptr).total;
            size_t total=featSz+initSz+p.layers.size()*(blkSz+nodeSz);
            if (total<=((size_t(1536)<<20)/sizeof(float))) {
                try {
                    actArena.allocate(total);
                    check(cudaMemsetAsync(actArena.p,0,total*sizeof(float),stream));
                    actFeatures=actArena.p;
                    float* cur=actArena.p+featSz;
                    actLayers.resize(p.layers.size()+1);
                    actLayers[0]=cur; cur+=initSz;
                    for (size_t i=0;i<p.layers.size();++i) {actLayers[i+1]=cur; cur+=blkSz;}
                    nodeLayers.resize(p.layers.size());
                    for (size_t i=0;i<p.layers.size();++i) {nodeLayers[i]=cur; cur+=nodeSz;}
                } catch (const DeviceOutOfMemory&) {
                    actFeatures=nullptr;
                    actLayers.clear();
                    nodeLayers.clear();
                }
            }
        }
    }
};
}
using namespace cuda_native;
struct GpuEngine::Impl {
    Model m;
    Dense dense;
    bool graph,grid,warm=false;
    const bool reuse=reuseGeometry();
    int chunk,cacheMiB,eagerCount=0;
    long long captures=0,replays=0,recaptures=0,syncs=0;
    Device<float> weights,complexWeights,csd,limits;
    Device<double> sum;
    Device<Vec> base,shift,force;
    Device<int> atoms,indices,src,dst;
    Device<GridState> flags;
    FaultNotice fault;
    Device<Window> window;
    Device<Basis> basis;
    Device<unsigned char> scan,workspace,cache;
    size_t cacheBytes=0;
    size_t scanBytes=0;
    std::unique_ptr<Parameters> params;
    std::unique_ptr<Storage> storage;
    std::array<Capture,4> graphs;
    Stream capture,body,geometryStream;
    Stream branch[2];
    GraphEvent forkEv,joinEv[2];
    cudaStream_t queue,launch;
    cudaEvent_t ready=nullptr;

    Impl(const std::string& file,const std::vector<int>& z,const std::string& task,int charge,
         int spin,void* stream,bool graph,const std::string& backend,const std::string& math,int chunkSize,int geometryCacheMiB)
        :m(file,z,task,charge,spin),dense(backend,math),graph(graph),grid(m.n>=64),
         chunk(chunkLimit(chunkSize)),cacheMiB(geometryCacheMiB),
         queue(static_cast<cudaStream_t>(stream)),launch(queue) {
        if (auto mode=getenv("NETERO_SEARCH")) grid=std::string(mode)=="cells";
        std::map<std::string,size_t> offsets;
        size_t size=0;
        for (auto& [name,tensor]:m.tensors) {
            offsets[name]=size;
            size=(size+tensor.size()+63)/64*64;
        }
        weights.allocate(size);
        for (auto& [name,tensor]:m.tensors)
            check(cudaMemcpyAsync(weights.p+offsets.at(name),tensor.data(),tensor.size()*sizeof(float),
                                  cudaMemcpyHostToDevice,queue));
        csd.upload(m.csd.data(),m.csd.size(),queue);
        atoms.upload(m.z.data(),m.z.size(),queue);
        params=std::make_unique<Parameters>(m,[&](const std::string& name,int count) {
            if (int(m.tensors.at(name).size())!=count) throw std::runtime_error("unexpected shape "+name);
            return weights.p+offsets.at(name);
        },csd.p,atoms.p);
        size_t complexTotal=0;
        for (auto& layer:params->layers)
            for (int j=0;j<2;j++)
                for (int h=0;h<2;h++) {
                    auto re=layer.conv[j].positive[h];
                    complexTotal=(complexTotal+size_t(4)*re.n*re.k+63)/64*64;
                }
        complexWeights.allocate(complexTotal);
        size_t complexOff=0;
        for (auto& layer:params->layers)
            for (int j=0;j<2;j++)
                for (int h=0;h<2;h++) {
                    auto re=layer.conv[j].positive[h];
                    float* dstW=complexWeights.p+complexOff;
                    size_t elems=size_t(re.n)*re.k;
                    if (elems)
                        packComplexWeights<<<(elems+255)/256,256,0,queue>>>(
                            re.w,re.w+elems,dstW,re.n,re.k);
                    layer.conv[j].fused[h]={dstW,nullptr,2*re.k,2*re.n};
                    complexOff=(complexOff+size_t(4)*elems+63)/64*64;
                }
        Basis hostBasis;
        basis.upload(&hostBasis,1,queue);
        int n=m.n;
        indices.allocate(size_t(5)*n); src.allocate(n+1); dst.allocate(n+1);
        limits.allocate(n); force.allocate(n); base.allocate(n); shift.allocate(n);
        sum.allocate(1); flags.allocate(1); window.allocate(1);
        check(cudaMemsetAsync(base.p,0,n*sizeof(Vec),queue));
        check(cub::DeviceScan::ExclusiveSum(nullptr,scanBytes,indices.p+4*n,indices.p+3*n,n,queue));
        scan.allocate(scanBytes);
        if (backend!="custom") {
            workspace.allocate(3*workspaceBytes);
            dense.workspace=workspace.p;
        }
        check(cudaMemsetAsync(flags.p,0,sizeof(GridState),queue));
        int initial=std::max(1,n-1);
        if (auto v=getenv("NETERO_EDGE_CAPACITY")) initial=std::max(1,std::stoi(v)/n);
        grow(initial);
        check(cudaStreamSynchronize(queue));
        m.tensors.clear();
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        check(cudaEventRecord(ready,queue));
    }
    ~Impl() {
        if (ready) {cudaEventSynchronize(ready); cudaEventDestroy(ready);}
    }
    // Any accepted displacement satisfies |r_i* . d| <= radius |r_i*|.
    // An interval of length w contains at most floor(w)+1 integer images.
    // Reserve this bound using the box already available in OpenMM on the
    // host. Normal force-only evaluations require no device status transfer.
    int bound(const float* hostBox) const {
        if (hostBox) for (int i=0;i<9;i++) {
            if (!std::isfinite(hostBox[i])) throw std::runtime_error("invalid UMA cell");
        }
        Cell c;
        if (!c.init(hostBox)) throw std::runtime_error("invalid UMA cell");
        double images=1.0;
        if (hostBox) for (auto v:{c.ra,c.rb,c.rc})
            images*=1+std::floor(2.00001*(m.cutoff+padding)*std::sqrt(dot(v,v)));
        double degree=std::max(1.0,images*m.n-1.0);
        if (!(degree<=INT_MAX/m.n)) throw std::overflow_error("UMA image reserve exceeds 32-bit indices");
        return int(degree);
    }
    void releaseCache() {
        if (cache.p) check(cudaFree(cache.p));
        cache.p=nullptr;
        cacheBytes=0;
    }
    void reserveCache() {
        // Optional memory is never duplicated during growth. The working
        // tile alone is sufficient even when no additional slab will fit.
        GeometryPlan plan(m.n,m.l,storage->rows,cacheMiB,reuse);
        int slots=plan.needed(storage->capacity);
        if (size_t(slots)*plan.stride<=cacheBytes) return;
        releaseCache();
        for (;slots;slots/=2) {
            size_t bytes=size_t(slots)*plan.stride;
            void* memory=nullptr;
            auto result=cudaMalloc(&memory,bytes);
            if (result==cudaErrorMemoryAllocation) {
                cudaGetLastError();
                continue;
            }
            check(result);
            cache.p=static_cast<unsigned char*>(memory);
            cacheBytes=bytes;
            return;
        }
    }
    void grow(int degree) {
        if (degree>INT_MAX/m.n) throw std::overflow_error("UMA candidate count exceeds 32-bit indices");
        if (storage && degree<=storage->stride) return;
        auto next=growWorkspace(cache.p!=nullptr,
            [&]{return std::make_unique<Storage>(*params,degree,chunk,reuse,queue);},
            [&]{
                for (auto& g:graphs) g.reset();
                releaseCache();
            });
        storage.swap(next);
        launch=queue;
        warm=true;
        try {
            // Exercise the actual addresses, shapes and epilogues outside
            // capture, with initialized scratch and no coordinate reads.
            Network<Impl>(*this,*params,storage->arena.p,force.p).evaluate(true,true);
            check(cudaPeekAtLastError());
        } catch (...) {
            warm=false;
            for(auto& g:graphs) g.reset();
            storage.swap(next);
            throw;
        }
        warm=false;
        for(auto& g:graphs) g.reset();
        resetState<<<1,1,0,queue>>>(flags.p);
        next.reset();
        reserveCache();
    }
    void reportFault() const {
        int code=*fault.host;
        if (!code) return;
        // The adapter may still be scattering on queue after ready. Clear
        // the device latch in queue order and publish that dependency too.
        check(cudaMemsetAsync(&flags.p->invalid,0,sizeof(int),queue));
        check(cudaEventRecord(ready,queue));
        *fault.host=0;
        switch(code) {
            case BadCoordinates: throw std::runtime_error("invalid UMA coordinates");
            case BadCell: throw std::runtime_error("invalid UMA cell");
            case DegreeOverflow: throw std::overflow_error("UMA neighbor degree exceeds reserved stride");
            case EdgeOverflow: throw std::overflow_error("UMA active edge count exceeds reserved capacity");
            default: throw std::runtime_error("invalid UMA search status");
        }
    }
    GridState status() const {
        GridState result;
        check(cudaMemcpyAsync(&result,flags.p,sizeof(result),cudaMemcpyDeviceToHost,queue));
        check(cudaStreamSynchronize(queue));
        reportFault();
        return result;
    }
    void neighbors(const float* xyz,const float* box) {
        int n=m.n, blocks=(n+127)/128;
        Search g{m,flags.p,storage->stride,storage->capacity,grid,indices.p,indices.p+n,indices.p+2*n,
                 indices.p+3*n,base.p,shift.p,storage->candidates.p,storage->edges.p,limits.p,indices.p+4*n};
        checkBox<<<1,1,0,launch>>>(g,box);
        checkMove<<<blocks,128,0,launch>>>(g,xyz);
        clearGrid<<<blocks,128,0,launch>>>(g);
        binAtoms<<<blocks,128,0,launch>>>(g,xyz);
        buildCandidates<<<blocks,128,0,launch>>>(g,xyz);
        selectLimits<<<n,256,0,launch>>>(g,xyz);
        compact<false><<<blocks,128,0,launch>>>(g,xyz);
        check(cub::DeviceScan::ExclusiveSum(scan.p,scanBytes,g.activeCounts,g.offset,n,launch));
        finishSearch<<<1,1,0,launch>>>(g,fault.device);
        compact<true><<<blocks,128,0,launch>>>(g,xyz);
        check(cudaPeekAtLastError());
        if (!graph) {++syncs; eagerCount=status().total;}
    }
    template<class F> void map(int n,int w,F f) {
        if (warm) return;
        if constexpr (std::is_same_v<F,Segments>) {
            if (f.b.c%4==0 && (f.b.L==2 || f.b.L==4)) {
                dim3 grid(n,f.b.L+1,((f.b.c>>2)+31)/32);
                auto launchSeg=[&](auto hasRad,auto isInit) {
                    if (f.b.L==2)
                        segmentsFast<hasRad.value,isInit.value,5><<<grid,256,0,launch>>>(
                            n,f.b,f.x,f.radial,f.out,f.cutoff);
                    else
                        segmentsFast<hasRad.value,isInit.value,9><<<grid,256,0,launch>>>(
                            n,f.b,f.x,f.radial,f.out,f.cutoff);
                };
                if (f.radial) {
                    if (f.initial) launchSeg(std::true_type{},std::true_type{});
                    else launchSeg(std::true_type{},std::false_type{});
                } else {
                    if (f.initial) launchSeg(std::false_type{},std::true_type{});
                    else launchSeg(std::false_type{},std::false_type{});
                }
                return;
            }
        } else if constexpr (std::is_same_v<F,GatherRadial>) {
            if (f.b.c%4==0) {
                int M=5*f.b.L-1;
                dim3 grid((f.b.rows*M+3)/4,((f.b.c>>2)+31)/32);
                gatherRadialFast<<<grid,128,0,launch>>>(f.b,M,f.nodes,f.radial,f.out);
                return;
            }
        } else if constexpr (std::is_same_v<F,Gate>) {
            if (f.in.c%4==0) {
                size_t total4=size_t(n)*(f.in.c>>2);
                dim3 grid(int((total4+255)/256),f.in.L+1);
                if (f.scalar) {
                    if (f.reverse) gateFast<true,true><<<grid,256,0,launch>>>(n,f.in,f.out,f.scalar,f.dscalar);
                    else gateFast<true,false><<<grid,256,0,launch>>>(n,f.in,f.out,f.scalar,f.dscalar);
                } else {
                    if (f.reverse) gateFast<false,true><<<grid,256,0,launch>>>(n,f.in,f.out,nullptr,nullptr);
                    else gateFast<false,false><<<grid,256,0,launch>>>(n,f.in,f.out,nullptr,nullptr);
                }
                return;
            }
        }
        bulk<<<(size_t(n)*w+255)/256,256,0,launch>>>(n,w,f);
    }
    template<class F> void team(int n,F f) {
        if (warm) return;
        if constexpr (std::is_same_v<F,Normalize>) {
            if (f.c%4==0) {
                if (f.L==0 && f.c<=128) {
                    int blocks=(n+3)/4;
                    if (f.dy) {
                        if (f.add) normalizeL0Fast<true,true><<<blocks,128,0,launch>>>(n,f.c,f.weights,f.x,f.dy,f.y);
                        else normalizeL0Fast<true,false><<<blocks,128,0,launch>>>(n,f.c,f.weights,f.x,f.dy,f.y);
                    } else {
                        if (f.add) normalizeL0Fast<false,true><<<blocks,128,0,launch>>>(n,f.c,f.weights,f.x,nullptr,f.y);
                        else normalizeL0Fast<false,false><<<blocks,128,0,launch>>>(n,f.c,f.weights,f.x,nullptr,f.y);
                    }
                    return;
                } else if (f.L>0) {
                    if (f.c==128 && (f.L==2 || f.L==4)) {
                        auto launchReg=[&](auto hasDy,auto hasCsd,auto isAdd) {
                            if (f.L==2)
                                normalizeLFastReg<hasDy.value,hasCsd.value,isAdd.value,2><<<n,256,0,launch>>>(
                                    f.weights,f.x,f.dy,f.csd,f.y);
                            else
                                normalizeLFastReg<hasDy.value,hasCsd.value,isAdd.value,4><<<n,256,0,launch>>>(
                                    f.weights,f.x,f.dy,f.csd,f.y);
                        };
                        if (f.dy) {
                            if (f.add) launchReg(std::true_type{},std::false_type{},std::true_type{});
                            else launchReg(std::true_type{},std::false_type{},std::false_type{});
                        } else if (f.csd) {
                            if (f.add) launchReg(std::false_type{},std::true_type{},std::true_type{});
                            else launchReg(std::false_type{},std::true_type{},std::false_type{});
                        } else {
                            if (f.add) launchReg(std::false_type{},std::false_type{},std::true_type{});
                            else launchReg(std::false_type{},std::false_type{},std::false_type{});
                        }
                        return;
                    }
                    if (f.dy) {
                        if (f.add) normalizeLFast<true,false,true><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,f.dy,nullptr,f.y);
                        else normalizeLFast<true,false,false><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,f.dy,nullptr,f.y);
                    } else if (f.csd) {
                        if (f.add) normalizeLFast<false,true,true><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,nullptr,f.csd,f.y);
                        else normalizeLFast<false,true,false><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,nullptr,f.csd,f.y);
                    } else {
                        if (f.add) normalizeLFast<false,false,true><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,nullptr,nullptr,f.y);
                        else normalizeLFast<false,false,false><<<n,128,0,launch>>>(f.c,f.L,f.weights,f.x,nullptr,nullptr,f.y);
                    }
                    return;
                }
            }
        } else if constexpr (std::is_same_v<F,GatherGrad>) {
            if (f.b.c%4==0 && f.b.c<=128) {
                gatherGradFast<<<n,128,0,launch>>>(f.b,f.nodes,f.radial,f.dr,f.grad);
                return;
            }
        } else if constexpr (std::is_same_v<F,ScatterGrad>) {
            if (f.b.c%4==0 && f.b.c<=128) {
                if (f.initial) scatterGradFast<true><<<n,128,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                else scatterGradFast<false><<<n,128,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                return;
            }
        }
        perRow<<<n,Team::size,0,launch>>>(f);
    }
    float* edgeCache(int layerIdx) {
        return layerIdx>=0 && layerIdx<int(storage->actLayers.size())
            ? storage->actLayers[layerIdx] : nullptr;
    }
    float* nodeCache(int layerIdx) {
        return layerIdx>=0 && layerIdx<int(storage->nodeLayers.size())
            ? storage->nodeLayers[layerIdx] : nullptr;
    }
    float* sharedFeatures() {
        return storage->actFeatures;
    }
    void zero(float* p,size_t n) {
        if (!warm) check(cudaMemsetAsync(p,0,n*sizeof(float),launch));
    }
    void copy(float* y,const float* x,size_t n) {
        if (!warm) check(cudaMemcpyAsync(y,x,n*sizeof(float),cudaMemcpyDeviceToDevice,launch));
    }
    void trace(const std::string&,const float*,size_t) {}
    void energy(const float* x,int n) {
        if (!warm) reduceEnergy<<<1,256,0,launch>>>(x,sum.p,n,m.scale,m.offset);
    }
    void gemm(int rows,Matrix a,const float* x,float* y,bool back,float alpha,bool add) {
        if (back) dense.run<true>(rows,a,x,y,alpha,add,launch,warm,0);
        else dense.run<false>(rows,a,x,y,alpha,add,launch,warm,0);
    }
    void so2(const Convolution& conv,Planes in,Planes out,bool back) {
        int rows=in.rows;
        if (warm || !graph) {
            gemm(rows,conv.m0,in.x,out.x,back,1.f,false);
            gemm(rows,conv.fused[0],in.pair(1),out.pair(1),back,1.f,false);
            gemm(rows,conv.fused[1],in.pair(2),out.pair(2),back,1.f,false);
            return;
        }
        cudaStream_t parent=launch;
        check(cudaEventRecord(forkEv.event,parent));
        check(cudaStreamWaitEvent(branch[0].stream,forkEv.event,0));
        check(cudaStreamWaitEvent(branch[1].stream,forkEv.event,0));
        if (back) {
            dense.run<true>(rows,conv.m0,in.x,out.x,1.f,false,parent,false,0);
            dense.run<true>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,branch[0].stream,false,1);
            dense.run<true>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,branch[1].stream,false,2);
        } else {
            dense.run<false>(rows,conv.m0,in.x,out.x,1.f,false,parent,false,0);
            dense.run<false>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,branch[0].stream,false,1);
            dense.run<false>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,branch[1].stream,false,2);
        }
        check(cudaEventRecord(joinEv[0].event,branch[0].stream));
        check(cudaEventRecord(joinEv[1].event,branch[1].stream));
        check(cudaStreamWaitEvent(parent,joinEv[0].event,0));
        check(cudaStreamWaitEvent(parent,joinEv[1].event,0));
    }
    template<class A,class B> void fork(A fa,B fb) {
        if (warm || !graph) {fa(); fb(); return;}
        cudaStream_t parent=launch;
        check(cudaEventRecord(forkEv.event,parent));
        check(cudaStreamWaitEvent(branch[0].stream,forkEv.event,0));
        launch=branch[0].stream;
        try {fa();} catch (...) {launch=parent; throw;}
        check(cudaEventRecord(joinEv[0].event,branch[0].stream));
        launch=parent;
        fb();
        check(cudaStreamWaitEvent(parent,joinEv[0].event,0));
    }
    void so3(int n,int H,Matrix a,const float* x,float* y,bool back) {
        if (warm) return;
        if (a.k%4==0 && a.n%4==0 && n<=16*65535) {
            int outN=back?a.k:a.n;
            dim3 grid((outN+31)/32,(n+15)/16,H);
            if (back) so3Fast<true><<<grid,dim3(8,16),0,launch>>>(n,a,x,y,H);
            else so3Fast<false><<<grid,dim3(8,16),0,launch>>>(n,a,x,y,H);
            return;
        }
        tiles(n,a,x,y,back,H,1,false,launch);
    }
    template<class F> void chunks(bool first,F fn) {
        auto& s=*storage;
        int rows=s.rows;
        Batch b{m.l,m.c,rows,window.p,s.edges.p,s.derivative.p};
        if (warm) {fn(b); return;}
        GeometryPlan plan(m.n,m.l,rows,cacheMiB,reuse);
        plan.slots=int(cacheBytes/plan.stride);
        plan.extra=cache.p;
        plan.scratch={s.rotation.p,s.order.p,src.p,dst.p};
        auto prepare=[&](cudaStream_t stream) {
            rotations<<<rows,32,0,stream>>>(b,basis.p,flags.p);
            sortEdges<<<1,256,0,stream>>>(b,m.n,s.key.p,s.sorted.p,s.index.p,s.order.p);
            int blocks=(std::max(rows,m.n+1)+127)/128;
            boundaries<<<blocks,128,0,stream>>>(b,m.n,s.sorted.p,s.order.p);
        };
        if (graph) {
            auto parent=launch;
            int maxChunks=plan.chunks(s.capacity);
            if (maxChunks<=16) {
                for (int idx=0;idx<maxChunks;idx++) {
                    int start=idx*rows;
                    setSlot<<<1,1,0,launch>>>(window.p,flags.p,plan,start,first);
                    bool needPrep=first || !reuse || idx>plan.slots
                                  || (idx==plan.slots && maxChunks>plan.slots+1);
                    if (needPrep) prepare(launch);
                    fn(b);
                }
            } else {
                conditional(parent,body.stream,cudaGraphCondTypeWhile,
                    [&](auto h){setWindow<<<1,1,0,parent>>>(window.p,flags.p,plan,h,true,first);},
                    [&](auto h){
                        launch=body.stream;
                        if (first || !reuse || maxChunks>plan.slots+1) prepare(launch);
                        fn(b);
                        setWindow<<<1,1,0,launch>>>(window.p,flags.p,plan,h,false,first);
                        launch=parent;
                    });
            }
        } else for (int i=0;i<eagerCount;) {
            auto current=plan.select(i,eagerCount,first);
            eagerWindow<<<1,1,0,launch>>>(window.p,current,flags.p,plan.retained(eagerCount));
            if (current.build) prepare(launch);
            fn(b);
            i+=current.count;
        }
    }
    double evaluate(const float* xyz,const float* box,float* f,void* stream,bool energy,const float* hostBox) {
        // A force-only graph never waits here. If launches are still queued,
        // their first failure remains latched until a later completion.
        auto completed=cudaEventQuery(ready);
        if (completed==cudaSuccess) reportFault();
        else if (completed!=cudaErrorNotReady) check(completed);
        auto current=static_cast<cudaStream_t>(stream);
        if (current!=queue) check(cudaStreamWaitEvent(current,ready,0));
        queue=current;
        if (!box && m.isolatedLookup) {
            if (!m.isolatedAvailable) throw std::runtime_error("isolated atom reference unavailable");
            isolatedState<<<1,1,0,queue>>>(flags.p,xyz,fault.device);
            if (f) check(cudaMemsetAsync(f,0,3*sizeof(float),queue));
            if (!graph || energy) {++syncs; status();}
            check(cudaEventRecord(ready,queue));
            return energy?m.isolatedEnergy:0;
        }
        if (bool(box)!=bool(hostBox)) throw std::invalid_argument("UMA box mismatch");
        grow(bound(hostBox));
        auto run=[&] {
            neighbors(xyz,box);
            Vec* fout=f?reinterpret_cast<Vec*>(f):nullptr;
            if (fout) check(cudaMemsetAsync(fout,0,m.n*sizeof(Vec),launch));
            Network<Impl>(*this,*params,storage->arena.p,fout).evaluate(f!=nullptr,energy);
            check(cudaPeekAtLastError());
        };
        if (!graph) {launch=queue; run();}
        else {
            auto& slot=graphs[2*int(f!=nullptr)+int(energy)];
            if (slot.xyz!=xyz || slot.box!=box || slot.f!=f) slot.reset();
            if (!slot.instance) {
                launch=capture.stream;
                bool again=slot.recorded;
                slot.record(launch,run);
                slot.xyz=xyz; slot.box=box; slot.f=f;
                ++captures;
                if (again) ++recaptures;
            } else ++replays;
            check(cudaGraphLaunch(slot.instance,queue));
        }
        double result=0;
        if (energy) {
            check(cudaMemcpyAsync(&result,sum.p,sizeof(result),cudaMemcpyDeviceToHost,queue));
            ++syncs;
            check(cudaStreamSynchronize(queue));
            reportFault();
        }
        check(cudaEventRecord(ready,queue));
        return result;
    }
};
GpuEngine::GpuEngine(const std::string& path,const std::vector<int>& atoms,const std::string& task,
                     int q,int spin,void* queue,bool graph,const std::string& backend,
                     const std::string& math,int chunk,int geometryCacheMiB)
  :state(new Impl(path,atoms,task,q,spin,queue,graph,backend,math,chunk,geometryCacheMiB)) {}
GpuEngine::~GpuEngine()=default;
void GpuEngine::checkCompletion() const {
    check(cudaEventSynchronize(state->ready));
    state->reportFault();
}
long long GpuEngine::captures() const {return state->captures;}
long long GpuEngine::replays() const {return state->replays;}
long long GpuEngine::recaptures() const {return state->recaptures;}
long long GpuEngine::fallbacks() const {return state->dense.fallbacks;}
long long GpuEngine::separateBiasCount() const {return state->dense.separateBiasPlans;}
long long GpuEngine::geometryCacheBytes() const {return state->cacheBytes;}
long long GpuEngine::geometryCachedChunks() const {return state->status().stats.cachedChunks;}
long long GpuEngine::geometryBuildCount() const {return state->status().stats.builds;}
long long GpuEngine::geometryReuseCount() const {return state->status().stats.reuses;}
long long GpuEngine::syncs() const {return state->syncs;}
long long GpuEngine::edges() const {return state->status().total;}
const int* GpuEngine::deviceFailure() const {return &state->flags.p->invalid;}
double GpuEngine::evaluate(const float* x,const float* box,float* f,void* stream,bool energy,const float* hostBox) {
    try {return state->evaluate(x,box,f,stream,energy,hostBox);}
    catch (...) {
        check(cudaEventRecord(state->ready,state->queue));
        throw;
    }
}
}
