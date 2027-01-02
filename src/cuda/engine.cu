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
    std::vector<float*> actLayers,nodeLayers,blkFirst,blkLast;
    float *actFeatures=nullptr,*radA=nullptr,*radU=nullptr,*radB=nullptr,*radV=nullptr,
          *radUPacked=nullptr,*radInit=nullptr,*radOut=nullptr;
    Storage(const Parameters& p,int degree,int chunk,bool cacheAct,bool batchedRad,cudaStream_t stream)
        :stride(degree),capacity(degree*p.N),rows(int(std::min(size_t(chunk),(size_t(capacity)+15)/16*16))) {
        candidates.allocate(capacity); edges.allocate(capacity);
        rotation.allocate(size_t(rows)*rotationSize(p.L)); derivative.allocate(rows);
        check(cudaMemsetAsync(derivative.p,0,size_t(rows)*sizeof(Vec),stream));
        key.allocate(rows); sorted.allocate(rows); index.allocate(rows); order.allocate(rows);
        size_t size=Nodes(p,nullptr).total+Chunk(p,rows,nullptr).total;
        arena.allocate(size);
        check(cudaMemsetAsync(arena.p,0,size*sizeof(float),stream));
        if (cacheAct && capacity<=chunk) {
            auto al64=[](size_t v){return (v+63)/64*64;};
            size_t featSz=al64(size_t(rows)*(p.B+2*p.C));
            size_t nodeSz=SavedNode(p,nullptr).total;
            size_t nl=p.layers.size();
            if (batchedRad && nl>0) {
                size_t S=nl+1;
                size_t radSlab=al64(S*size_t(rows)*p.C);
                size_t initRadSz=al64(size_t(rows)*(p.L+1)*p.C);
                size_t outRadSz=al64(nl*size_t(rows)*6*p.L*p.C);
                size_t firstSz=al64(size_t(rows)*(p.M+p.L)*p.C);
                size_t lastSz=al64(size_t(rows)*p.M*p.C);
                size_t total=featSz+5*radSlab+initRadSz+outRadSz+nl*(firstSz+lastSz+nodeSz);
                if (total<=((size_t(1536)<<20)/sizeof(float))) {
                    try {
                        actArena.allocate(total);
                        check(cudaMemsetAsync(actArena.p,0,total*sizeof(float),stream));
                        float* cur=actArena.p;
                        actFeatures=cur; cur+=featSz;
                        radA=cur; cur+=radSlab;
                        radU=cur; cur+=radSlab;
                        radB=cur; cur+=radSlab;
                        radV=cur; cur+=radSlab;
                        radUPacked=cur; cur+=radSlab;
                        radInit=cur; cur+=initRadSz;
                        radOut=cur; cur+=outRadSz;
                        blkFirst.resize(nl); blkLast.resize(nl); nodeLayers.resize(nl);
                        for (size_t i=0;i<nl;++i) {blkFirst[i]=cur; cur+=firstSz;}
                        for (size_t i=0;i<nl;++i) {blkLast[i]=cur; cur+=lastSz;}
                        for (size_t i=0;i<nl;++i) {nodeLayers[i]=cur; cur+=nodeSz;}
                    } catch (const DeviceOutOfMemory&) {
                        actFeatures=radA=radU=radB=radV=radUPacked=radInit=radOut=nullptr;
                        blkFirst.clear(); blkLast.clear(); nodeLayers.clear();
                    }
                }
            } else {
                size_t initSz=SavedEdge(p,rows,true,nullptr).total;
                size_t blkSz=SavedEdge(p,rows,false,nullptr).total;
                size_t total=featSz+initSz+nl*(blkSz+nodeSz);
                if (total<=((size_t(1536)<<20)/sizeof(float))) {
                    try {
                        actArena.allocate(total);
                        check(cudaMemsetAsync(actArena.p,0,total*sizeof(float),stream));
                        actFeatures=actArena.p;
                        float* cur=actArena.p+featSz;
                        actLayers.resize(nl+1);
                        actLayers[0]=cur; cur+=initSz;
                        for (size_t i=0;i<nl;++i) {actLayers[i+1]=cur; cur+=blkSz;}
                        nodeLayers.resize(nl);
                        for (size_t i=0;i<nl;++i) {nodeLayers[i]=cur; cur+=nodeSz;}
                    } catch (const DeviceOutOfMemory&) {
                        actFeatures=nullptr;
                        actLayers.clear();
                        nodeLayers.clear();
                    }
                }
            }
        }
    }
    bool hasOptionalMemory() const { return actArena.p != nullptr; }
    void releaseActivations() {
        if (actArena.p) check(cudaFree(actArena.p));
        actArena.p = nullptr;
        actFeatures = radA = radU = radB = radV = radUPacked = radInit = radOut = nullptr;
        actLayers.clear();
        nodeLayers.clear();
        blkFirst.clear();
        blkLast.clear();
    }
};
}
using namespace cuda_native;
struct GpuEngine::Impl {
    Model m;
    Dense dense;
    bool graph,grid,warm=false,inBody=false,needsRewarm=false;
    const bool reuse=reuseGeometry();
    int chunk,cacheMiB,eagerCount=0;
    long long captures=0,replays=0,recaptures=0,syncs=0;
    Device<float> weights,complexWeights,radWeights,csd,limits;
    float *radW1=nullptr,*radB1=nullptr,*radN0G=nullptr,*radN0B=nullptr,
          *radW2=nullptr,*radB2=nullptr,*radN1G=nullptr,*radN1B=nullptr,
          *radW3=nullptr,*radW1Basis=nullptr;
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
    GraphEvent forkEv,joinEv[2],asyncForkEv,asyncJoinEv;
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
        if (graph && reuse && m.layers>0 && backend=="cublaslt" && !dense.forceSeparate &&
            params->C%4==0 && params->C<=128 && params->B%4==0) {
            auto al64=[](size_t v){return (v+63)/64*64;};
            size_t S=size_t(m.layers)+1,C=params->C,B=params->B,F=B+2*C,R=size_t(6)*params->L*C;
            size_t w1Sz=al64(S*C*F),cSz=al64(S*C),w2Sz=al64(S*C*C),w3Sz=al64(size_t(m.layers)*R*C),
                   w1bSz=al64(S*C*B);
            radWeights.allocate(w1Sz+6*cSz+w2Sz+w3Sz+w1bSz);
            float* cur=radWeights.p;
            radW1=cur; cur+=w1Sz; radB1=cur; cur+=cSz; radN0G=cur; cur+=cSz; radN0B=cur; cur+=cSz;
            radW2=cur; cur+=w2Sz; radB2=cur; cur+=cSz; radN1G=cur; cur+=cSz; radN1B=cur; cur+=cSz;
            radW3=cur; cur+=w3Sz; radW1Basis=cur;
            for (size_t l=0;l<S;++l) {
                const Radial& r=l==0?params->initial:params->layers[l-1].radial;
                check(cudaMemcpyAsync(radW1+l*C*F,r.first.w,C*F*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radB1+l*C,r.first.bias,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radN0G+l*C,r.norm[0].gamma,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radN0B+l*C,r.norm[0].bias,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radW2+l*C*C,r.second.w,C*C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radB2+l*C,r.second.bias,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radN1G+l*C,r.norm[1].gamma,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                check(cudaMemcpyAsync(radN1B+l*C,r.norm[1].bias,C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
                if (l>0)
                    check(cudaMemcpyAsync(radW3+(l-1)*R*C,r.last.w,R*C*sizeof(float),cudaMemcpyDeviceToDevice,queue));
            }
            size_t bElems=S*C*B;
            packFirstBasis<<<(bElems+255)/256,256,0,queue>>>(radW1,radW1Basis,int(S*C),int(F),int(B));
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
            check(cudaMemsetAsync(workspace.p,0,3*workspaceBytes,queue));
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
        bool reclaimable=cache.p!=nullptr || (storage && storage->hasOptionalMemory());
        auto next=growWorkspace(reclaimable,
            [&]{return std::make_unique<Storage>(*params,degree,chunk,reuse,radW1!=nullptr,queue);},
            [&]{
                if (ready) check(cudaEventSynchronize(ready));
                for (auto& g:graphs) g.reset();
                releaseCache();
                if (storage) storage->releaseActivations();
                needsRewarm=true;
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
        needsRewarm=false;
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
        if (!grid && n>0 && n<=32 && storage->stride<=m.maxNeighbors) {
            neighborsSmallN<<<1,n*32,0,launch>>>(g,xyz,box,fault.device);
        } else {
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
        }
        check(cudaPeekAtLastError());
        if (!graph) {++syncs; eagerCount=status().total;}
    }
    template<class F> void map(int n,int w,F f) {
        if (warm) return;
        if constexpr (std::is_same_v<F,Segments>) {
            if (f.b.c%4==0 && f.b.L<=4) {
                dim3 grid(n,segChunkCount(f.b.L,f.radial!=nullptr),((f.b.c>>2)+31)/32);
                auto launchSeg=[&](auto hasRad,auto isInit,auto ovw) {
                    segmentsFast<hasRad.value,isInit.value,ovw.value><<<grid,256,0,launch>>>(
                        n,f.b,f.x,f.radial,f.radBias,f.baseIn,f.out,f.cutoff);
                };
                if (f.radial) {
                    if (f.overwrite) launchSeg(std::true_type{},std::false_type{},std::true_type{});
                    else if (f.initial) launchSeg(std::true_type{},std::true_type{},std::false_type{});
                    else launchSeg(std::true_type{},std::false_type{},std::false_type{});
                } else {
                    if (f.overwrite) launchSeg(std::false_type{},std::false_type{},std::true_type{});
                    else if (f.initial) launchSeg(std::false_type{},std::true_type{},std::false_type{});
                    else launchSeg(std::false_type{},std::false_type{},std::false_type{});
                }
                return;
            }
        } else if constexpr (std::is_same_v<F,GatherRadial>) {
            if (f.b.c%4==0) {
                int M=5*f.b.L-1;
                dim3 grid((f.b.rows*M+3)/4,((f.b.c>>2)+31)/32);
                gatherRadialFast<<<grid,128,0,launch>>>(f.b,M,f.nodes,f.radial,f.radBias,f.out);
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
                    const int* actM=&window.p->count;
                    if (f.reverse) gateFast<false,true><<<grid,256,0,launch>>>(n,f.in,f.out,nullptr,nullptr,actM);
                    else gateFast<false,false><<<grid,256,0,launch>>>(n,f.in,f.out,nullptr,nullptr,actM);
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
                gatherGradFast<<<n,256,0,launch>>>(f.b,f.nodes,f.radial,f.radBias,f.dr,f.grad);
                return;
            }
        } else if constexpr (std::is_same_v<F,ScatterGrad>) {
            if (f.b.c%4==0 && f.b.c<=128) {
                if (f.initial) {
                    if (f.addDeriv) scatterGradFast<true,true><<<n,256,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                    else scatterGradFast<true,false><<<n,256,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                } else {
                    if (f.addDeriv) scatterGradFast<false,true><<<n,256,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                    else scatterGradFast<false,false><<<n,256,0,launch>>>(f.b,f.x,f.grad,f.nodes,f.cutoff);
                }
                return;
            }
        } else if constexpr (std::is_same_v<F,Balance>) {
            if (n==3 && f.n<=32) {
                balanceSmallN<<<1,96,0,launch>>>(f.n,f.w,f.x,f.target);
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
    bool hasBatchedRadial() const {
        return graph && reuse && storage->capacity<=chunk && storage->radA!=nullptr && radW1!=nullptr;
    }
    float* batchedRadialPtr(int layerIdx) {
        if (layerIdx==0) return storage->radInit;
        return storage->radOut+size_t(layerIdx-1)*storage->rows*6*params->L*params->C;
    }
    const float* batchedRadialBias(int layerIdx) {
        return layerIdx==0?nullptr:params->layers[layerIdx-1].radial.last.bias;
    }
    float* batchedRadVPtr(int layerIdx) {
        return storage->radV+size_t(layerIdx)*storage->rows*params->C;
    }
    float* batchedBlkFirst(int i) {return storage->blkFirst[i];}
    float* batchedBlkLast(int i) {return storage->blkLast[i];}
    void zeroDerivative(int rows) {
        if (!warm) check(cudaMemsetAsync(storage->derivative.p,0,size_t(rows)*sizeof(Vec),launch));
    }
    void launchAsyncGatherLast(Batch b,const float* preX,const float* radPtr,const float* radBias,
                               float* drBuf,Planes px,Matrix lastMat,float* radVDst) {
        const int* actM=&window.p->count;
        if (warm || !graph || inBody) {
            team(b.rows,GatherGrad{b,preX,radPtr,drBuf,px,radBias});
            dense.run<true>(b.rows,lastMat,drBuf,radVDst,1.f,false,launch,warm,0,actM);
            return;
        }
        cudaStream_t parent=launch;
        check(cudaEventRecord(asyncForkEv.event,parent));
        check(cudaStreamWaitEvent(branch[1].stream,asyncForkEv.event,0));
        launch=branch[1].stream;
        try {
            team(b.rows,GatherGrad{b,preX,radPtr,drBuf,px,radBias});
            dense.run<true>(b.rows,lastMat,drBuf,radVDst,1.f,false,launch,false,2,actM);
        } catch (...) {launch=parent; throw;}
        check(cudaEventRecord(asyncJoinEv.event,branch[1].stream));
        launch=parent;
    }
    void waitAsyncGatherLast() {
        if (warm || !graph || inBody) return;
        check(cudaStreamWaitEvent(launch,asyncJoinEv.event,0));
    }
    template<class F> Batch beginBatchedForward(bool forces,F embedFn) {
        auto& s=*storage;
        int rows=s.rows,S=int(params->layers.size())+1,C=params->C,B=params->B,Fdim=B+2*C,
            R=6*params->L*C,nl=int(params->layers.size());
        Batch b{m.l,m.c,rows,window.p,s.edges.p,s.derivative.p};
        const int* actM=&window.p->count;
        if (warm) {
            dense.runBatched<false>(rows,C,Fdim,S,radW1,int64_t(C)*Fdim,s.actFeatures,0,s.radA,int64_t(rows)*C,launch,true,0);
            dense.runBatched<false>(rows,C,C,S,radW2,int64_t(C)*C,s.radU,int64_t(rows)*C,s.radB,int64_t(rows)*C,launch,true,0);
            dense.run<false>(rows,params->initial.last,s.radV,s.radInit,1.f,false,launch,true,0,actM);
            dense.runBatched<false>(rows,R,C,nl,radW3,int64_t(R)*C,s.radV+size_t(rows)*C,int64_t(rows)*C,s.radOut,int64_t(rows)*R,launch,true,0);
            return b;
        }
        GeometryPlan plan(m.n,m.l,rows,cacheMiB,reuse);
        plan.slots=int(cacheBytes/plan.stride);
        plan.extra=cache.p;
        plan.scratch={s.rotation.p,s.order.p,src.p,dst.p};
        int passes=S*(forces?2:1);
        setSlotSingle<<<1,1,0,launch>>>(window.p,flags.p,plan,passes-1);
        fork(
            [&]{
                rotations<<<rows,32,0,launch>>>(b,basis.p,flags.p);
                sortEdges<<<1,256,0,launch>>>(b,m.n,s.key.p,s.sorted.p,s.index.p,s.order.p);
                int blocks=(std::max(rows,m.n+1)+127)/128;
                boundaries<<<blocks,128,0,launch>>>(b,m.n,s.sorted.p,s.order.p);
            },
            [&]{
                embedFn();
                map(rows,Fdim,Features{b,B,params->z,params->source,params->target,s.actFeatures});
                dense.runBatched<false>(rows,C,Fdim,S,radW1,int64_t(C)*Fdim,s.actFeatures,0,s.radA,int64_t(rows)*C,launch,false,0);
                batchedNormalizeL0Fast<false,false><<<dim3((rows+3)/4,S),128,0,launch>>>(
                    rows,C,S,s.radA,radB1,radN0G,radN0B,nullptr,s.radU);
                dense.runBatched<false>(rows,C,C,S,radW2,int64_t(C)*C,s.radU,int64_t(rows)*C,s.radB,int64_t(rows)*C,launch,false,0);
                batchedNormalizeL0Fast<false,false><<<dim3((rows+3)/4,S),128,0,launch>>>(
                    rows,C,S,s.radB,radB2,radN1G,radN1B,nullptr,s.radV);
                dense.run<false>(rows,params->initial.last,s.radV,s.radInit,1.f,false,launch,false,0,actM);
                dense.runBatched<false>(rows,R,C,nl,radW3,int64_t(R)*C,s.radV+size_t(rows)*C,int64_t(rows)*C,s.radOut,int64_t(rows)*R,launch,false,0);
            });
        return b;
    }
    void finishBatchedBackward(Batch b,float* dfBuf,Vec* f) {
        auto& s=*storage;
        int rows=b.rows,S=int(params->layers.size())+1,C=params->C,B=params->B;
        Matrix firstBasis{radW1Basis,nullptr,B,S*C};
        const int* actM=&window.p->count;
        if (warm) {
            dense.runBatched<true>(rows,C,C,S,radW2,int64_t(C)*C,s.radUPacked,int64_t(rows)*C,s.radU,int64_t(rows)*C,launch,true,0);
            dense.run<true>(rows,firstBasis,s.radUPacked,dfBuf,1.f,false,launch,true,0,actM);
            return;
        }
        batchedNormalizeL0Fast<true,false><<<dim3((rows+3)/4,S),128,0,launch>>>(
            rows,C,S,s.radB,radB2,radN1G,radN1B,s.radV,s.radUPacked);
        dense.runBatched<true>(rows,C,C,S,radW2,int64_t(C)*C,s.radUPacked,int64_t(rows)*C,s.radU,int64_t(rows)*C,launch,false,0);
        batchedNormalizeL0Fast<true,true><<<dim3((rows+3)/4,S),128,0,launch>>>(
            rows,C,S,s.radA,radB1,radN0G,radN0B,s.radU,s.radUPacked);
        dense.run<true>(rows,firstBasis,s.radUPacked,dfBuf,1.f,false,launch,false,0,actM);
        featureGradFast<<<rows,128,0,launch>>>(b,B,s.actFeatures,dfBuf);
        map(m.n,1,PairForce{b,f});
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
    bool smallLinearEligible(int rows,int n,int k,float alpha,bool add) const {
        return dense.mode=="cublaslt" && !dense.tf32 && !dense.ozakiMode && !dense.forceSeparate &&
               rows>0 && rows<=64 && k>=32 && (k%32)==0 && n>=32 && (n%32)==0 && alpha==1.f && !add;
    }
    void gemm(int rows,Matrix a,const float* x,float* y,bool back,float alpha,bool add) {
        int outN=back?a.k:a.n, inK=back?a.n:a.k;
        if (smallLinearEligible(rows,outN,inK,alpha,add)) {
            if (warm) {
                if (!back) {
                    bool created=false;
                    if (dense.getTransposedWeight(a.w,outN,inK,1,launch,created)) return;
                } else return;
            } else {
                const float* wNN=back?a.w:dense.findTransposedWeight(a.w,outN,inK,1);
                if (wNN) {
                    dim3 grid(outN>>5,(rows+15)>>4);
                    if (rows<=32 && inK>=256 && (inK%128)==0) {
                        smallLinearSplitK4Fast<<<grid,dim3(8,16,4),0,launch>>>(
                            rows,outN,inK,x,wNN,back?nullptr:a.bias,y);
                    } else {
                        smallLinearFast<0><<<grid,dim3(8,16),0,launch>>>(
                            rows,outN,inK,inK,x,wNN,back?nullptr:a.bias,nullptr,nullptr,y);
                    }
                    return;
                }
            }
        }
        if (back) dense.run<true>(rows,a,x,y,alpha,add,launch,warm,0);
        else dense.run<false>(rows,a,x,y,alpha,add,launch,warm,0);
    }
    void scalarLinearFwd(int rows,int stride,Matrix a,const float* x,float* tmp,float* y) {
        if ((stride%4)==0 && smallLinearEligible(rows,a.n,a.k,1.f,false)) {
            if (warm) {
                bool created=false;
                if (dense.getTransposedWeight(a.w,a.n,a.k,1,launch,created)) return;
            } else if (const float* wT=dense.findTransposedWeight(a.w,a.n,a.k,1)) {
                dim3 grid(a.n>>5,(rows+15)>>4);
                smallLinearFast<0><<<grid,dim3(8,16),0,launch>>>(
                    rows,a.n,a.k,stride,x,wT,a.bias,nullptr,nullptr,y);
                return;
            }
        }
        map(rows,a.k,Scalar{a.k,stride,x,tmp,false});
        gemm(rows,a,tmp,y,false,1.f,false);
    }
    bool fastHead(const Parameters& p,const Nodes& a,float* input,bool forces,bool energy) {
        int n=p.N, c=p.C, L=p.L, w=c*p.H;
        if (!(c==128 && (L==2 || L==4) && smallLinearEligible(n,c,c,1.f,false))) return false;
        if (warm) {
            bool c0=false, c1=false;
            const float* w0T=dense.getTransposedWeight(p.head[0].w,c,c,1,launch,c0);
            const float* w1T=dense.getTransposedWeight(p.head[1].w,c,c,1,launch,c1);
            return w0T!=nullptr && w1T!=nullptr;
        }
        const float* w0T=dense.findTransposedWeight(p.head[0].w,c,c,1);
        const float* w1T=dense.findTransposedWeight(p.head[1].w,c,c,1);
        if (!w0T || !w1T) return false;
        team(n,Normalize{c,L,p.norm,input,nullptr,nullptr,a.x,false});
        dim3 grid(c>>5,(n+15)>>4);
        smallLinearFast<1><<<grid,dim3(8,16),0,launch>>>(
            n,c,c,w,a.x,w0T,p.head[0].bias,nullptr,forces?a.projection:nullptr,a.activated);
        smallLinearFast<1><<<grid,dim3(8,16),0,launch>>>(
            n,c,c,c,a.activated,w1T,p.head[1].bias,nullptr,forces?a.gates:nullptr,a.scalar);
        if (energy) {
            headEnergyDotFast<<<(n+3)/4,128,0,launch>>>(n,c,a.scalar,p.head[2].w,p.head[2].bias,a.ds);
            reduceEnergy<<<1,256,0,launch>>>(a.ds,sum.p,n,m.scale,m.offset);
        }
        if (forces) {
            int blocks=int((size_t(n)*(c>>2)+255)>>8);
            headBackSeedActFast<<<blocks,256,0,launch>>>(n,c,p.scale,p.head[2].w,a.gates,a.scalar);
            smallLinearFast<2><<<grid,dim3(8,16),0,launch>>>(
                n,c,c,c,a.scalar,p.head[1].w,nullptr,a.projection,nullptr,a.activated);
            smallLinearFast<0><<<grid,dim3(8,16),0,launch>>>(
                n,c,c,c,a.activated,p.head[0].w,nullptr,nullptr,nullptr,a.scalar);
            if (L==2) normalizeLHeadBackFast<2><<<n,256,0,launch>>>(p.norm,input,a.scalar,a.grad);
            else normalizeLHeadBackFast<4><<<n,256,0,launch>>>(p.norm,input,a.scalar,a.grad);
        }
        return true;
    }
    void so2(const Convolution& conv,Planes in,Planes out,bool back) {
        int rows=in.rows;
        const int* actM=&window.p->count;
        if (warm || !graph || inBody) {
            if (back) {
                dense.run<true>(rows,conv.m0,in.x,out.x,1.f,false,launch,warm,0,actM);
                dense.run<true>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,launch,warm,0,actM);
                dense.run<true>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,launch,warm,0,actM);
            } else {
                dense.run<false>(rows,conv.m0,in.x,out.x,1.f,false,launch,warm,0,actM);
                dense.run<false>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,launch,warm,0,actM);
                dense.run<false>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,launch,warm,0,actM);
            }
            return;
        }
        cudaStream_t parent=launch;
        check(cudaEventRecord(forkEv.event,parent));
        check(cudaStreamWaitEvent(branch[0].stream,forkEv.event,0));
        check(cudaStreamWaitEvent(branch[1].stream,forkEv.event,0));
        if (back) {
            dense.run<true>(rows,conv.m0,in.x,out.x,1.f,false,parent,false,0,actM);
            dense.run<true>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,branch[0].stream,false,1,actM);
            dense.run<true>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,branch[1].stream,false,2,actM);
        } else {
            dense.run<false>(rows,conv.m0,in.x,out.x,1.f,false,parent,false,0,actM);
            dense.run<false>(rows,conv.fused[0],in.pair(1),out.pair(1),1.f,false,branch[0].stream,false,1,actM);
            dense.run<false>(rows,conv.fused[1],in.pair(2),out.pair(2),1.f,false,branch[1].stream,false,2,actM);
        }
        check(cudaEventRecord(joinEv[0].event,branch[0].stream));
        check(cudaEventRecord(joinEv[1].event,branch[1].stream));
        check(cudaStreamWaitEvent(parent,joinEv[0].event,0));
        check(cudaStreamWaitEvent(parent,joinEv[1].event,0));
    }
    template<class A,class B> void fork(A fa,B fb) {
        if (warm || !graph || inBody) {fa(); fb(); return;}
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
    void so3(int n,int H,Matrix a,const float* x,float* y,bool back,const float* residual=nullptr) {
        int L=m.l;
        int outN=back?a.k:a.n, inK=back?a.n:a.k;
        bool canGroup=L<=4 && inK>=32 && (inK%32)==0 && outN>=32 && (outN%32)==0;
        if (warm) {
            if (canGroup && !back) {
                bool created=false;
                dense.getTransposedWeight(a.w,a.n,a.k,L+1,launch,created);
            }
            return;
        }
        if (canGroup) {
            So3DegMap dmap=makeSo3DegMap(n,L);
            const float* wNN=back?a.w:dense.findTransposedWeight(a.w,a.n,a.k,L+1);
            if (wNN && dmap.total>0 && dmap.total<=65535) {
                dim3 grid(outN>>5,dmap.total);
                if (back) so3GroupedFast<true,false><<<grid,dim3(8,16),0,launch>>>(
                    n,L,dmap,wNN,nullptr,x,y,nullptr,outN,inK);
                else if (residual) so3GroupedFast<false,true><<<grid,dim3(8,16),0,launch>>>(
                    n,L,dmap,wNN,a.bias,x,y,residual,outN,inK);
                else so3GroupedFast<false,false><<<grid,dim3(8,16),0,launch>>>(
                    n,L,dmap,wNN,a.bias,x,y,nullptr,outN,inK);
                return;
            }
        }
        if (a.k%4==0 && a.n%4==0 && n<=16*65535) {
            dim3 grid((outN+31)/32,(n+15)/16,H);
            if (back) so3Fast<true,false><<<grid,dim3(8,16),0,launch>>>(n,a,x,y,nullptr,H);
            else if (residual) so3Fast<false,true><<<grid,dim3(8,16),0,launch>>>(n,a,x,y,residual,H);
            else so3Fast<false,false><<<grid,dim3(8,16),0,launch>>>(n,a,x,y,nullptr,H);
            return;
        }
        tiles(n,a,x,y,back,H,1,false,launch);
        if (!back && residual) map(n,H*a.n,Residual{y,residual,y,H*a.n});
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
                        struct BodyScope {
                            Impl& self; cudaStream_t prevStream; bool prevBody;
                            ~BodyScope() { self.launch=prevStream; self.inBody=prevBody; }
                        } guard{*this,parent,inBody};
                        launch=body.stream;
                        inBody=true;
                        if (first || !reuse || maxChunks>plan.slots+1) prepare(launch);
                        fn(b);
                        setWindow<<<1,1,0,launch>>>(window.p,flags.p,plan,h,false,first);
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
        if (needsRewarm) {
            launch=queue;
            warm=true;
            try {
                Network<Impl>(*this,*params,storage->arena.p,force.p).evaluate(true,true);
                check(cudaPeekAtLastError());
            } catch (...) {
                warm=false;
                throw;
            }
            warm=false;
            needsRewarm=false;
        }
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
std::string GpuEngine::edgeCheckpointing() const {
    if (state->hasBatchedRadial()) return "single_chunk_batched_radial_cache";
    if (state->storage && !state->storage->actLayers.empty()) return "single_chunk_activation_cache";
    return "recompute_per_chunk";
}
std::string GpuEngine::gemmPlanSummary() const {return state->dense.planSummary();}
const int* GpuEngine::deviceFailure() const {return &state->flags.p->invalid;}
double GpuEngine::evaluate(const float* x,const float* box,float* f,void* stream,bool energy,const float* hostBox) {
    try {return state->evaluate(x,box,f,stream,energy,hostBox);}
    catch (...) {
        check(cudaEventRecord(state->ready,state->queue));
        throw;
    }
}
}
