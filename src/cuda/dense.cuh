#pragma once
#include "dense_plan.h"
#include "ozaki.cuh"
#include "predicated_gemm.cuh"
#include "ops.h"
#include <cublasLt.h>
#include <cutlass/gemm/device/gemm.h>
#include <memory>
#include <cstdlib>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <map>

namespace netero::cuda_native {
inline void checkBlas(cublasStatus_t s) {
    if (s!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt failure "+std::to_string(int(s)));
}
inline bool supported(cublasStatus_t status) {
    if (status==CUBLAS_STATUS_NOT_SUPPORTED) return false;
    checkBlas(status);
    return true;
}
inline void checkCudaLt(cudaError_t s) {
    if (s!=cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in dense tuning: ")+cudaGetErrorString(s));
}
struct LtEvent {
    cudaEvent_t handle=nullptr;
    LtEvent() { checkCudaLt(cudaEventCreate(&handle)); }
    ~LtEvent() { if (handle) cudaEventDestroy(handle); }
    LtEvent(const LtEvent&)=delete;
    LtEvent& operator=(const LtEvent&)=delete;
};
constexpr size_t workspaceBytes=32u<<20;

// X W^T is W X^T in column-major notation. In the adjoint (or forward with
// pre-transposed W^T), the first operand is non-transposed (NN layout).
struct LtPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},x{},y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t result{};
    bool separateBias=false,useTransposed=false;
    const float* execW=nullptr;
    bool create(int m,int n,int k,bool transA,const float* bias,bool tf32,
                int batch=1,int64_t sw=0,int64_t sx=0,int64_t sy=0) {
        auto compute=tf32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F;
        checkBlas(cublasLtMatmulDescCreate(&op,compute,CUDA_R_32F));
        cublasOperation_t t=transA?CUBLAS_OP_T:CUBLAS_OP_N;
        checkBlas(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        auto ep=bias?CUBLASLT_EPILOGUE_BIAS:CUBLASLT_EPILOGUE_DEFAULT;
        if (!supported(cublasLtMatmulDescSetAttribute(
                op,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)))) return false;
        if (bias && !supported(cublasLtMatmulDescSetAttribute(
                op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)))) return false;
        checkBlas(cublasLtMatrixLayoutCreate(&w,CUDA_R_32F,transA?k:n,transA?n:k,transA?k:n));
        checkBlas(cublasLtMatrixLayoutCreate(&x,CUDA_R_32F,k,m,k));
        checkBlas(cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,n,m,n));
        if (batch>1) {
            checkBlas(cublasLtMatrixLayoutSetAttribute(w,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
            checkBlas(cublasLtMatrixLayoutSetAttribute(x,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
            checkBlas(cublasLtMatrixLayoutSetAttribute(y,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&batch,sizeof(batch)));
            checkBlas(cublasLtMatrixLayoutSetAttribute(w,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sw,sizeof(sw)));
            checkBlas(cublasLtMatrixLayoutSetAttribute(x,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sx,sizeof(sx)));
            checkBlas(cublasLtMatrixLayoutSetAttribute(y,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&sy,sizeof(sy)));
        }
        checkBlas(cublasLtMatmulPreferenceCreate(&pref));
        checkBlas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                       &workspaceBytes,sizeof(workspaceBytes)));
        return true;
    }
    int heuristics(cublasLtHandle_t h,cublasLtMatmulHeuristicResult_t* out,int maxCount) const {
        int count=0;
        auto status=cublasLtMatmulAlgoGetHeuristic(h,op,w,x,y,y,pref,maxCount,out,&count);
        if (!supported(status)) return 0;
        return count;
    }
    ~LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (op) cublasLtMatmulDescDestroy(op);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (y) cublasLtMatrixLayoutDestroy(y);
    }
};

// 64 x 64 tile with 4 x 4 independent register accumulators per lane.
// For SO(3), grid.z enumerates harmonics, reusing W_l across its 2l+1 slices.
// The activation stride is H*C. Only l=0 takes a bias.
template<bool Back> __global__ void tiled(int rows,Matrix a,const float* input,float* out,
                                         int H,float alpha,bool add) {
    __shared__ float x[64][17],w[16][65];
    int n=Back?a.k:a.n,k=Back?a.n:a.k,h=blockIdx.z;
    int tx=threadIdx.x,ty=threadIdx.y,bx=blockIdx.x*64;
    a.w+=degree(h)*a.k*a.n;
    for (int by=blockIdx.y*64;by<rows;by+=gridDim.y*64) {
        float acc[4][4]={};
        for (int t=0;t<k;t+=16) {
            #pragma unroll
            for (int i=0;i<4;i++) {
                int r=by+ty+16*i;
                x[ty+16*i][tx]=(r<rows && t+tx<k)?input[(size_t(r)*H+h)*k+t+tx]:0;
                if constexpr (Back) {
                    int j=bx+tx+16*i;
                    w[ty][tx+16*i]=(j<n && t+ty<k)?a.w[(t+ty)*n+j]:0;
                } else {
                    int j=bx+ty+16*i;
                    w[tx][ty+16*i]=(j<n && t+tx<k)?a.w[j*k+t+tx]:0;
                }
            }
            __syncthreads();
            #pragma unroll
            for (int z=0;z<16;z++) {
                #pragma unroll
                for (int i=0;i<4;i++) {
                    #pragma unroll
                    for (int j=0;j<4;j++) acc[i][j]+=x[ty+16*i][z]*w[z][tx+16*j];
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i=0;i<4;i++) {
            #pragma unroll
            for (int j=0;j<4;j++) {
                int r=by+ty+16*i,col=bx+tx+16*j;
                if (r<rows && col<n) {
                    size_t pos=(size_t(r)*H+h)*n+col;
                    float bias=(!Back && !h && a.bias)?a.bias[col]:0;
                    out[pos]=(add?out[pos]:0)+alpha*acc[i][j]+bias;
                }
            }
        }
    }
}
inline void tiles(int rows,Matrix a,const float* x,float* y,bool back,int H,
                  float alpha,bool add,cudaStream_t stream) {
    dim3 grid(((back?a.k:a.n)+63)/64,std::min(65535,(rows+63)/64),H);
    if (back) tiled<true><<<grid,dim3(16,16),0,stream>>>(rows,a,x,y,H,alpha,add);
    else tiled<false><<<grid,dim3(16,16),0,stream>>>(rows,a,x,y,H,alpha,add);
}
__global__ void addBias(float* out,const float* bias,size_t count,int n) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (j<count) out[j]+=bias[j%n];
}
// Transpose [batch, rows, cols] -> [batch, cols, rows] once at warmup so forward
// SIMT FP32 GEMMs can use SM120's faster NN layout without approximation.
__global__ void transposeBatchF32(const float* __restrict__ in,float* __restrict__ out,int rows,int cols) {
    __shared__ float tile[16][17];
    int b=blockIdx.z;
    size_t plane=size_t(rows)*cols;
    const float* src=in+size_t(b)*plane;
    float* dst=out+size_t(b)*plane;
    int x=blockIdx.x*16+threadIdx.x;
    int y=blockIdx.y*16+threadIdx.y;
    if (x<cols && y<rows) tile[threadIdx.y][threadIdx.x]=src[size_t(y)*cols+x];
    __syncthreads();
    int ox=blockIdx.y*16+threadIdx.x;
    int oy=blockIdx.x*16+threadIdx.y;
    if (ox<rows && oy<cols) dst[size_t(oy)*rows+ox]=tile[threadIdx.x][threadIdx.y];
}
struct TransposedWeight {
    float* p=nullptr;
    TransposedWeight()=default;
    TransposedWeight(const TransposedWeight&)=delete;
    TransposedWeight& operator=(const TransposedWeight&)=delete;
    ~TransposedWeight() { if (p) cudaFree(p); }
    bool build(const float* src,int n,int k,int batch,cudaStream_t stream) {
        size_t elems=size_t(batch)*n*k;
        if (cudaMalloc(&p,elems*sizeof(float))!=cudaSuccess) { cudaGetLastError(); return false; }
        dim3 grid((k+15)/16,(n+15)/16,batch);
        transposeBatchF32<<<grid,dim3(16,16),0,stream>>>(src,p,n,k);
        return cudaPeekAtLastError()==cudaSuccess;
    }
};
struct Dense {
    cublasLtHandle_t handle{};
    using Key=std::tuple<int,int,int,bool,const float*,const float*>;
    using BatchKey=std::tuple<int,int,int,int,bool,int64_t,int64_t,int64_t,const float*>;
    using AlgoKey=std::tuple<int,int,int,bool,bool,bool>;
    using WeightKey=std::tuple<const float*,bool,int,int>;
    using TransKey=std::tuple<const float*,int,int,int>;
    struct TunedAlgo {
        bool useOzaki=false,useTransposed=false,usePred=false;
        int predTile=0,predSplitK=1;
        cublasLtMatmulAlgo_t algo{};
        float ms=1e30f;
    };
    std::map<Key,std::unique_ptr<LtPlan>> plans;
    std::map<Key,std::unique_ptr<PredPlan>> predPlans;
    std::map<BatchKey,std::unique_ptr<LtPlan>> batchPlans;
    std::map<Key,std::unique_ptr<OzakiPlan>> ozPlans;
    std::map<WeightKey,std::unique_ptr<OzakiWeight>> ozWeights;
    std::map<TransKey,std::unique_ptr<TransposedWeight>> transWeights;
    std::map<AlgoKey,TunedAlgo> tunedAlgos;
    OzakiScratch ozScratch[3];
    std::string mode,mathMode;
    bool tf32,ozakiMode,forceSeparate=false,ozakiEnabled=false,ozakiForce=false;
    void* workspace=nullptr;
    // Count distinct plans (including the bias address), not graph launches.
    long long fallbacks=0,separateBiasPlans=0;
    Dense(const std::string& backend,const std::string& math)
        :mode(backend),mathMode(math),tf32(math=="tf32"),ozakiMode(math=="ozaki") {
        if (math!="fp32" && !((tf32 || ozakiMode) && mode=="cublaslt"))
            throw std::invalid_argument("UMA TF32 and Ozaki require explicit cuBLASLt selection");
        if (auto option=std::getenv("NETERO_SEPARATE_BIAS")) {
            forceSeparate=std::string(option)=="1";
            if (!forceSeparate && std::string(option)!="0")
                throw std::invalid_argument("NETERO_SEPARATE_BIAS must be 0 or 1");
        }
        ozakiEnabled=(ozakiMode && mode=="cublaslt" && !forceSeparate);
        if (auto option=std::getenv("NETERO_OZAKI_FORCE")) {
            ozakiForce=std::string(option)=="1";
            if (!ozakiForce && std::string(option)!="0")
                throw std::invalid_argument("NETERO_OZAKI_FORCE must be 0 or 1");
        }
        if (mode=="cublaslt") checkBlas(cublasLtCreate(&handle));
        else if (mode!="cutlass" && mode!="custom") throw std::invalid_argument("unknown UMA GEMM backend");
    }
    std::string planSummary() const {
        size_t nnFwd=0;
        for (const auto& [_,p]:plans) if (p && p->useTransposed) ++nnFwd;
        for (const auto& [_,p]:batchPlans) if (p && p->useTransposed) ++nnFwd;
        for (const auto& [_,p]:predPlans) if (p && p->useTransposed) ++nnFwd;
        std::ostringstream os;
        os << "backend=" << mode << ";math=" << mathMode
           << ";ozaki_plans=" << ozPlans.size()
           << ";batched_plans=" << batchPlans.size()
           << ";pred_plans=" << predPlans.size()
           << ";nn_fwd=" << (nnFwd > 0 ? 1 : 0);
        if (!ozPlans.empty()) {
            std::set<std::tuple<int,int,int,bool>> shapes;
            for (const auto& [key,_]:ozPlans)
                shapes.emplace(std::get<0>(key),std::get<1>(key),std::get<2>(key),std::get<3>(key));
            os << ";ozaki_shapes=";
            bool first=true;
            for (const auto& [m,n,k,back]:shapes) {
                if (!first) os << ',';
                first=false;
                os << m << 'x' << n << 'x' << k << (back ? ":bwd" : ":fwd");
            }
        }
        return os.str();
    }
    ~Dense(){ozPlans.clear(); ozWeights.clear(); predPlans.clear(); batchPlans.clear(); plans.clear(); transWeights.clear(); if (handle) cublasLtDestroy(handle);}
    const float* findTransposedWeight(const float* src,int n,int k,int batch) const {
        auto it=transWeights.find(TransKey{src,n,k,batch});
        return it!=transWeights.end()?it->second->p:nullptr;
    }
    const float* getTransposedWeight(const float* src,int n,int k,int batch,cudaStream_t stream,bool& created) {
        created=false;
        auto tk=TransKey{src,n,k,batch};
        auto it=transWeights.find(tk);
        if (it!=transWeights.end()) return it->second->p;
        auto tw=std::make_unique<TransposedWeight>();
        if (!tw->build(src,n,k,batch,stream)) return nullptr;
        float* raw=tw->p;
        transWeights.emplace(tk,std::move(tw));
        created=true;
        return raw;
    }
    void dropTransposedWeight(const float* src,int n,int k,int batch) {
        transWeights.erase(TransKey{src,n,k,batch});
    }
    bool tuneCandidate(LtPlan& cand,const float* wPtr,const float* input,float* dest,
                       float alpha,float beta,void* ws,cudaStream_t stream,
                       bool shouldTime,int maxTested,float& outMs) {
        cublasLtMatmulHeuristicResult_t results[16];
        int count=cand.heuristics(handle,results,16);
        if (count<=0) return false;
        auto runAlgo=[&](const cublasLtMatmulAlgo_t& algo) {
            return cublasLtMatmul(handle,cand.op,&alpha,wPtr,cand.w,input,cand.x,&beta,
                                  dest,cand.y,dest,cand.y,&algo,ws,workspaceBytes,stream);
        };
        int tested=0;
        bool found=false;
        float bestMs=1e30f;
        cublasLtMatmulAlgo_t bestAlgo{};
        std::unique_ptr<LtEvent> ev0,ev1;
        if (shouldTime) {
            ev0=std::make_unique<LtEvent>();
            ev1=std::make_unique<LtEvent>();
        }
        auto eval=[&](const cublasLtMatmulAlgo_t& algo) {
            if (!supported(runAlgo(algo))) return false;
            ++tested;
            if (!shouldTime) { bestAlgo=algo; found=true; return true; }
            checkBlas(runAlgo(algo));
            checkCudaLt(cudaEventRecord(ev0->handle,stream));
            for (int rep=0;rep<6;++rep) checkBlas(runAlgo(algo));
            checkCudaLt(cudaEventRecord(ev1->handle,stream));
            checkCudaLt(cudaEventSynchronize(ev1->handle));
            float ms=0; checkCudaLt(cudaEventElapsedTime(&ms,ev0->handle,ev1->handle));
            if (!found || ms<bestMs) { bestMs=ms; bestAlgo=algo; found=true; }
            return true;
        };
        for (int i=0;i<count && tested<maxTested;++i) {
            if (results[i].state!=CUBLAS_STATUS_SUCCESS || results[i].workspaceSize>workspaceBytes) continue;
            if (!eval(results[i].algo)) continue;
            if (!shouldTime) break;
            if (i<4 && !tf32) {
                int skSup=0; size_t ret=0;
                if (cublasLtMatmulAlgoCapGetAttribute(&results[i].algo,
                        CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,&skSup,sizeof(skSup),&ret)==CUBLAS_STATUS_SUCCESS
                    && skSup) {
                    for (int sk:{2,4}) {
                        cublasLtMatmulAlgo_t alt=results[i].algo;
                        uint32_t red=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                        cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&sk,sizeof(sk));
                        cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&red,sizeof(red));
                        cublasLtMatmulHeuristicResult_t chk{};
                        if (cublasLtMatmulAlgoCheck(handle,cand.op,cand.w,cand.x,
                                cand.y,cand.y,&alt,&chk)==CUBLAS_STATUS_SUCCESS
                            && chk.workspaceSize<=workspaceBytes)
                            eval(alt);
                    }
                }
            }
        }
        if (!found) return false;
        cand.result.algo=bestAlgo;
        cand.result.state=CUBLAS_STATUS_SUCCESS;
        cand.result.workspaceSize=workspaceBytes;
        cand.execW=wPtr;
        outMs=bestMs;
        return true;
    }
    template<bool Back> void runBatched(int m,int n,int k,int batch,const float* w,int64_t sw,
                                        const float* input,int64_t sx,float* dest,int64_t sy,
                                        cudaStream_t stream,bool warm,int wsSlot=0) {
        float alpha=1.f,beta=0.f;
        void* ws=workspace?static_cast<unsigned char*>(workspace)+size_t(wsSlot)*workspaceBytes:nullptr;
        auto key=BatchKey{m,n,k,batch,Back,sw,sx,sy,w};
        auto it=batchPlans.find(key);
        if (it==batchPlans.end()) {
            if (!warm) throw std::logic_error("unexpected batched UMA matrix shape during execution");
            auto plan=std::make_unique<LtPlan>();
            if (!plan->create(m,n,k,!Back,nullptr,tf32,batch,sw,sx,sy))
                throw std::runtime_error("failed to create batched cuBLASLt plan");
            float bestMs=1e30f;
            if (!tuneCandidate(*plan,w,input,dest,alpha,beta,ws,stream,true,10,bestMs))
                throw std::runtime_error("no executable batched cuBLASLt algorithm");
            if (!Back && !tf32) {
                bool created=false;
                if (const float* wT=getTransposedWeight(w,n,k,batch,stream,created)) {
                    auto nnPlan=std::make_unique<LtPlan>();
                    float nnMs=1e30f;
                    if (nnPlan->create(m,n,k,false,nullptr,false,batch,sw,sx,sy) &&
                        tuneCandidate(*nnPlan,wT,input,dest,alpha,beta,ws,stream,true,10,nnMs) &&
                        nnMs<bestMs*0.98f) {
                        nnPlan->useTransposed=true;
                        plan=std::move(nnPlan);
                    } else if (created) {
                        dropTransposedWeight(w,n,k,batch);
                    }
                }
            }
            it=batchPlans.emplace(key,std::move(plan)).first;
            return;
        }
        if (!warm) {
            const auto& p=*it->second;
            checkBlas(cublasLtMatmul(handle,p.op,&alpha,p.execW,p.w,input,p.x,&beta,
                                     dest,p.y,dest,p.y,&p.result.algo,ws,workspaceBytes,stream));
        }
    }
    const OzakiWeight* getOzakiWeight(const float* wPtr,bool back,int outN,int k,cudaStream_t stream) {
        auto wk=WeightKey{wPtr,back,outN,k};
        auto it=ozWeights.find(wk);
        if (it!=ozWeights.end()) return it->second.get();
        auto ow=std::make_unique<OzakiWeight>();
        if (!ow->build(wPtr,back,outN,k,stream)) return nullptr;
        auto* raw=ow.get();
        ozWeights.emplace(wk,std::move(ow));
        return raw;
    }
    bool ensureOzakiScratch(int m,int n,int k) {
        for (int s=0;s<3;++s) if (!ozScratch[s].ensure(m,n,k)) return false;
        return true;
    }
    bool predEligible(int m,int n,int k,float alpha,bool add,const int* activeM) const {
        return mode=="cublaslt" && !tf32 && !ozakiMode && !forceSeparate && activeM!=nullptr &&
               alpha==1.f && !add && m>=128 && n>=128 && (n%128)==0 && k>=128 && (k%8)==0;
    }
    template<bool Back> void run(int m,Matrix a,const float* input,float* dest,float alpha,
                                 bool add,cudaStream_t stream,bool warm,int wsSlot=0,
                                 const int* activeM=nullptr) {
        int n=Back?a.k:a.n,k=Back?a.n:a.k;
        auto bias=Back?nullptr:a.bias;
        float beta=add?1:0;
        void* ws=workspace?static_cast<unsigned char*>(workspace)+size_t(wsSlot)*workspaceBytes:nullptr;
        if (mode=="cublaslt") {
            auto key=Key{m,n,k,Back,bias,a.w};
            auto oit=ozPlans.find(key);
            if (oit!=ozPlans.end()) {
                if (!warm) oit->second->run(handle,input,dest,alpha,add,ozScratch[wsSlot],ws,workspaceBytes,stream);
                return;
            }
            auto ppit=predPlans.find(key);
            if (ppit!=predPlans.end()) {
                if (!warm) ppit->second->run(input,dest,ws,activeM,m,stream);
                return;
            }
            auto it=plans.find(key);
            auto multiplyAlgo=[&](const LtPlan& p,const cublasLtMatmulAlgo_t& algo) {
                return cublasLtMatmul(handle,p.op,&alpha,p.execW,p.w,input,p.x,&beta,
                                     dest,p.y,dest,p.y,&algo,ws,workspaceBytes,stream);
            };
            auto multiply=[&](const LtPlan& p) {
                return multiplyAlgo(p,p.result.algo);
            };
            if (it==plans.end()) {
                if (!warm) throw std::logic_error("unexpected UMA matrix shape during execution");
                bool canPred=predEligible(m,n,k,alpha,add,activeM);
                auto algoKey=AlgoKey{m,n,k,Back,bias!=nullptr,canPred};
                auto ait=tunedAlgos.find(algoKey);
                if (ait!=tunedAlgos.end() && ait->second.usePred && canPred) {
                    const float* wPtr=a.w;
                    bool created=false;
                    if (!Back) wPtr=getTransposedWeight(a.w,n,k,1,stream,created);
                    if (wPtr) {
                        auto pp=std::make_unique<PredPlan>();
                        pp->execW=wPtr; pp->bias=bias; pp->m=m; pp->n=n; pp->k=k;
                        pp->splitK=ait->second.predSplitK; pp->tileKind=ait->second.predTile;
                        pp->useTransposed=!Back;
                        pp->run(input,dest,ws,nullptr,m,stream);
                        predPlans.emplace(key,std::move(pp));
                        return;
                    }
                }
                if (ait!=tunedAlgos.end() && ait->second.useOzaki && ozakiEnabled && ozakiEligible(m,n,k)) {
                    if (ensureOzakiScratch(m,n,k)) {
                        if (auto* ow=getOzakiWeight(a.w,Back,n,k,stream)) {
                            auto op=std::make_unique<OzakiPlan>();
                            if (op->create(m,n,k,ow,bias)) {
                                op->algo=ait->second.algo;
                                op->run(handle,input,dest,alpha,add,ozScratch[wsSlot],ws,workspaceBytes,stream);
                                ozPlans.emplace(key,std::move(op));
                                return;
                            }
                        }
                    }
                }
                std::unique_ptr<LtPlan> plan;
                float bestSimtMs=1e30f;
                bool simtTimed=false;
                auto attempt=[&](bool fused) {
                    auto ak=AlgoKey{m,n,k,Back,fused && bias!=nullptr,canPred};
                    auto ta=tunedAlgos.find(ak);
                    if (ta!=tunedAlgos.end() && !ta->second.useOzaki && !ta->second.usePred) {
                        bool wantT=(!Back && !tf32 && ta->second.useTransposed);
                        const float* wPtr=a.w;
                        bool created=false;
                        if (wantT) {
                            wPtr=getTransposedWeight(a.w,n,k,1,stream,created);
                            if (!wPtr) { wantT=false; wPtr=a.w; }
                        }
                        auto candidate=std::make_unique<LtPlan>();
                        if (candidate->create(m,n,k,!Back && !wantT,fused?bias:nullptr,tf32)) {
                            candidate->useTransposed=wantT;
                            candidate->execW=wPtr;
                            candidate->result.algo=ta->second.algo;
                            candidate->result.state=CUBLAS_STATUS_SUCCESS;
                            candidate->result.workspaceSize=workspaceBytes;
                            if (supported(multiply(*candidate))) {
                                bestSimtMs=ta->second.ms;
                                plan=std::move(candidate);
                                return true;
                            }
                        }
                        if (created) dropTransposedWeight(a.w,n,k,1);
                    }
                    auto candidate=std::make_unique<LtPlan>();
                    if (!candidate->create(m,n,k,!Back,fused?bias:nullptr,tf32)) return false;
                    bool shouldTime=size_t(m)*n*k>=1000000ull;
                    float bestMs=1e30f;
                    if (!tuneCandidate(*candidate,a.w,input,dest,alpha,beta,ws,stream,shouldTime,10,bestMs))
                        return false;
                    bool pickedTransposed=false;
                    if (!Back && !tf32 && shouldTime) {
                        bool created=false;
                        if (const float* wT=getTransposedWeight(a.w,n,k,1,stream,created)) {
                            auto nnCand=std::make_unique<LtPlan>();
                            float nnMs=1e30f;
                            if (nnCand->create(m,n,k,false,fused?bias:nullptr,false) &&
                                tuneCandidate(*nnCand,wT,input,dest,alpha,beta,ws,stream,true,10,nnMs) &&
                                nnMs<bestMs*0.98f) {
                                nnCand->useTransposed=true;
                                candidate=std::move(nnCand);
                                bestMs=nnMs;
                                pickedTransposed=true;
                            } else if (created) {
                                dropTransposedWeight(a.w,n,k,1);
                            }
                        }
                    }
                    bestSimtMs=bestMs;
                    simtTimed=shouldTime;
                    if (shouldTime) tunedAlgos[ak]={false,pickedTransposed,false,0,1,candidate->result.algo,bestMs};
                    plan=std::move(candidate);
                    return true;
                };
                LtRoute route;
                try {
                    route=selectLtPlan(bias!=nullptr,forceSeparate,tf32,attempt);
                } catch (const std::runtime_error& error) {
                    throw std::runtime_error(std::string(error.what())+" (m="+std::to_string(m)+
                        ", n="+std::to_string(n)+", k="+std::to_string(k)+
                        (Back?", adjoint":", forward")+(tf32?", tf32)":", fp32)"));
                }
                if (plan && simtTimed && canPred && route!=LtRoute::SeparateBias) {
                    const float* wPtr=Back?a.w:nullptr;
                    bool created=false;
                    if (!Back) wPtr=getTransposedWeight(a.w,n,k,1,stream,created);
                    if (wPtr) {
                        int tuneM=std::max(1,(m*3)/4);
                        int kTotal=k>>3;
                        LtEvent e0,e1;
                        float bestPredMs=1e30f;
                        int bestSk=1,bestTile=0; bool foundPred=false;
                        for (int tileKind:{0,1,2}) {
                            if (tileKind==2 && n>512) continue;
                            for (int sk:{1,2,3,4,6,8,12}) {
                                if (sk==12 && n>256) continue;
                                if (sk>kTotal) continue;
                                if (sk>1 && (!ws || size_t(sk)*m*n*sizeof(float)>workspaceBytes)) continue;
                                launchPredSgemm(input,wPtr,dest,bias,ws,m,n,k,sk,tileKind,nullptr,tuneM,stream);
                                launchPredSgemm(input,wPtr,dest,bias,ws,m,n,k,sk,tileKind,nullptr,tuneM,stream);
                                checkCudaLt(cudaEventRecord(e0.handle,stream));
                                for (int r=0;r<12;++r)
                                    launchPredSgemm(input,wPtr,dest,bias,ws,m,n,k,sk,tileKind,nullptr,tuneM,stream);
                                checkCudaLt(cudaEventRecord(e1.handle,stream));
                                checkCudaLt(cudaEventSynchronize(e1.handle));
                                float ms=0; checkCudaLt(cudaEventElapsedTime(&ms,e0.handle,e1.handle));
                                ms*=0.5f;
                                float threshold=(!foundPred || sk<=bestSk)?1.f:0.98f;
                                if (!foundPred || ms<bestPredMs*threshold) {
                                    bestPredMs=ms; bestSk=sk; bestTile=tileKind; foundPred=true;
                                }
                            }
                        }
                        if (foundPred && bestPredMs<bestSimtMs*1.03f) {
                            auto pp=std::make_unique<PredPlan>();
                            pp->execW=wPtr; pp->bias=bias; pp->m=m; pp->n=n; pp->k=k;
                            pp->splitK=bestSk; pp->tileKind=bestTile; pp->useTransposed=!Back;
                            tunedAlgos[algoKey]={false,!Back,true,bestTile,bestSk,{},bestPredMs};
                            predPlans.emplace(key,std::move(pp));
                            return;
                        }
                        if (created) dropTransposedWeight(a.w,n,k,1);
                    }
                }
                if (plan && (simtTimed || ozakiForce) && ozakiEnabled && ozakiEligible(m,n,k) &&
                    route!=LtRoute::SeparateBias && ensureOzakiScratch(m,n,k)) {
                    if (auto* ow=getOzakiWeight(a.w,Back,n,k,stream)) {
                        auto op=std::make_unique<OzakiPlan>();
                        if (op->create(m,n,k,ow,bias)) {
                            cublasLtMatmulPreference_t pref{};
                            if (cublasLtMatmulPreferenceCreate(&pref)==CUBLAS_STATUS_SUCCESS) {
                                cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                     &workspaceBytes,sizeof(workspaceBytes));
                                cublasLtMatmulHeuristicResult_t res[24]; int cnt=0;
                                if (cublasLtMatmulAlgoGetHeuristic(handle,op->op,op->lw,op->lx,op->ly,op->ly,
                                                                   pref,24,res,&cnt)==CUBLAS_STATUS_SUCCESS && cnt>0) {
                                    quantize3Slabs<<<m,128,0,stream>>>(input,ozScratch[wsSlot].x3,ozScratch[wsSlot].exX,m,k);
                                    LtEvent e0,e1;
                                    float bestGMs=1e30f; bool foundOz=false; cublasLtMatmulAlgo_t bestOzAlgo{};
                                    auto evalOz=[&](const cublasLtMatmulAlgo_t& cand) {
                                        if (op->runGemm(handle,ozScratch[wsSlot],cand,ws,workspaceBytes,stream)!=CUBLAS_STATUS_SUCCESS) return;
                                        checkBlas(op->runGemm(handle,ozScratch[wsSlot],cand,ws,workspaceBytes,stream));
                                        checkCudaLt(cudaEventRecord(e0.handle,stream));
                                        for (int r=0;r<6;++r)
                                            checkBlas(op->runGemm(handle,ozScratch[wsSlot],cand,ws,workspaceBytes,stream));
                                        checkCudaLt(cudaEventRecord(e1.handle,stream));
                                        checkCudaLt(cudaEventSynchronize(e1.handle));
                                        float ms=0; checkCudaLt(cudaEventElapsedTime(&ms,e0.handle,e1.handle));
                                        if (!foundOz || ms<bestGMs) {bestGMs=ms; bestOzAlgo=cand; foundOz=true;}
                                    };
                                    for (int i=0;i<cnt && i<12;++i) {
                                        if (res[i].state!=CUBLAS_STATUS_SUCCESS || res[i].workspaceSize>workspaceBytes) continue;
                                        evalOz(res[i].algo);
                                        if (i<4) {
                                            int skSup=0; size_t ret=0;
                                            if (cublasLtMatmulAlgoCapGetAttribute(&res[i].algo,
                                                    CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,&skSup,sizeof(skSup),&ret)==CUBLAS_STATUS_SUCCESS
                                                && skSup) {
                                                for (int sk:{2,4}) {
                                                    cublasLtMatmulAlgo_t alt=res[i].algo;
                                                    uint32_t red=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                                                    cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&sk,sizeof(sk));
                                                    cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&red,sizeof(red));
                                                    cublasLtMatmulHeuristicResult_t chk{};
                                                    if (cublasLtMatmulAlgoCheck(handle,op->op,op->lw,op->lx,op->ly,op->ly,&alt,&chk)==CUBLAS_STATUS_SUCCESS
                                                        && chk.workspaceSize<=workspaceBytes)
                                                        evalOz(alt);
                                                }
                                            }
                                        }
                                    }
                                    if (foundOz) {
                                        op->algo=bestOzAlgo;
                                        op->run(handle,input,dest,alpha,add,ozScratch[wsSlot],ws,workspaceBytes,stream);
                                        op->run(handle,input,dest,alpha,add,ozScratch[wsSlot],ws,workspaceBytes,stream);
                                        checkCudaLt(cudaEventRecord(e0.handle,stream));
                                        for (int r=0;r<6;++r)
                                            op->run(handle,input,dest,alpha,add,ozScratch[wsSlot],ws,workspaceBytes,stream);
                                        checkCudaLt(cudaEventRecord(e1.handle,stream));
                                        checkCudaLt(cudaEventSynchronize(e1.handle));
                                        float ozMs=0; checkCudaLt(cudaEventElapsedTime(&ozMs,e0.handle,e1.handle));
                                        if (ozakiForce || ozMs<bestSimtMs*0.90f) {
                                            tunedAlgos[algoKey]={true,false,false,0,1,bestOzAlgo,ozMs};
                                            ozPlans.emplace(key,std::move(op));
                                            cublasLtMatmulPreferenceDestroy(pref);
                                            return;
                                        }
                                    }
                                }
                                cublasLtMatmulPreferenceDestroy(pref);
                            }
                        }
                    }
                }
                if (plan) plan->separateBias=route==LtRoute::SeparateBias;
                it=plans.emplace(key,std::move(plan)).first;
                if (route==LtRoute::Tiles) ++fallbacks;
                if (route==LtRoute::SeparateBias) ++separateBiasPlans;
            } else if (warm) return;
            if (it->second) {
                // A successful warm-up attempt has already launched the GEMM.
                const auto& p=*it->second;
                if (!warm) checkBlas(multiply(p));
                if (p.separateBias)
                    addBias<<<(size_t(m)*n+255)/256,256,0,stream>>>(dest,bias,size_t(m)*n,n);
                return;
            }
        } else if (mode=="cutlass") {
            using Row=cutlass::layout::RowMajor;
            using Col=cutlass::layout::ColumnMajor;
            using B=typename std::conditional<Back,Row,Col>::type;
            // Portable SIMT kernel instantiated for sm_120 by nvcc. Avoid
            // alignment assumptions for the one-column energy projection.
            using Kernel=cutlass::gemm::device::Gemm<float,Row,float,B,float,Row,float,
                         cutlass::arch::OpClassSimt,cutlass::arch::Sm80>;
            typename Kernel::Arguments args({m,n,k},{input,k},{a.w,Back?n:k},
                                             {dest,n},{dest,n},{alpha,beta});
            if (n>1 && k>1 && Kernel::can_implement(args)==cutlass::Status::kSuccess &&
                Kernel::get_workspace_size(args)<=workspaceBytes) {
                Kernel kernel;
                if (kernel(args,ws,stream)!=cutlass::Status::kSuccess)
                    throw std::runtime_error("CUTLASS FP32 GEMM failed");
                if (bias) addBias<<<(size_t(m)*n+255)/256,256,0,stream>>>(dest,bias,size_t(m)*n,n);
                return;
            }
            if (warm && plans.emplace(Key{m,n,k,Back,bias,a.w},nullptr).second) ++fallbacks;
        }
        if (!warm) tiles(m,a,input,dest,Back,1,alpha,add,stream);
    }
};
}
