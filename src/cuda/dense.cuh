#pragma once
#include "dense_plan.h"
#include "ozaki.cuh"
#include "ops.h"
#include <cublasLt.h>
#include <cutlass/gemm/device/gemm.h>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <map>
#include <utility>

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
    using AlgoKey=std::tuple<int,int,int,bool,bool>;
    using So2Key=std::tuple<int,int,int,bool,int,int,bool,int,int,bool,bool>;
    using WeightKey=std::tuple<const float*,bool,int,int>;
    using TransKey=std::tuple<const float*,int,int,int>;
    struct TuneResult {
        cublasLtMatmulAlgo_t best{};
        float bestMs=1e30f;
        int candCount=0;
        cublasLtMatmulAlgo_t cands[3]{};
    };
    struct TunedAlgo {
        bool useOzaki=false,useTransposed=false;
        cublasLtMatmulAlgo_t algo{};
        float ms=1e30f;
        int candCount=0;
        cublasLtMatmulAlgo_t cands[3]{};
    };
    struct TunedSo2 {
        cublasLtMatmulAlgo_t algo[3]{};
        bool useTransposed[3]{};
        bool separateBias[3]{};
    };
    std::map<Key,std::unique_ptr<LtPlan>> plans;
    std::map<BatchKey,std::unique_ptr<LtPlan>> batchPlans;
    std::map<Key,std::unique_ptr<OzakiPlan>> ozPlans;
    std::map<WeightKey,std::unique_ptr<OzakiWeight>> ozWeights;
    std::map<TransKey,std::unique_ptr<TransposedWeight>> transWeights;
    std::map<AlgoKey,TunedAlgo> tunedAlgos;
    std::map<So2Key,TunedSo2> tunedSo2;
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
        std::ostringstream os;
        os << "backend=" << mode << ";math=" << mathMode
           << ";ozaki_plans=" << ozPlans.size()
           << ";batched_plans=" << batchPlans.size()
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
    ~Dense(){ozPlans.clear(); ozWeights.clear(); batchPlans.clear(); plans.clear(); transWeights.clear(); if (handle) cublasLtDestroy(handle);}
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
    static int algoSplitK(const cublasLtMatmulAlgo_t& a) {
        int sk=1; size_t ret=0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&a,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&sk,sizeof(sk),&ret)
            !=CUBLAS_STATUS_SUCCESS || sk<=0) return 1;
        return sk;
    }
    static std::pair<int,int> algoTag(const cublasLtMatmulAlgo_t& a) {
        int id=0,tile=0; size_t ret=0;
        cublasLtMatmulAlgoConfigGetAttribute(&a,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&ret);
        cublasLtMatmulAlgoConfigGetAttribute(&a,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile),&ret);
        return {id,tile};
    }
    static bool sameAlgo(const cublasLtMatmulAlgo_t& a,const cublasLtMatmulAlgo_t& b) {
        return std::memcmp(&a,&b,sizeof(cublasLtMatmulAlgo_t))==0;
    }
    bool tuneCandidate(LtPlan& cand,const float* wPtr,const float* input,float* dest,
                       float alpha,float beta,void* ws,cudaStream_t stream,
                       bool shouldTime,int maxTested,TuneResult& out) {
        out=TuneResult{};
        cublasLtMatmulHeuristicResult_t results[16];
        int count=cand.heuristics(handle,results,16);
        if (count<=0) return false;
        auto runAlgo=[&](const cublasLtMatmulAlgo_t& algo) {
            return cublasLtMatmul(handle,cand.op,&alpha,wPtr,cand.w,input,cand.x,&beta,
                                  dest,cand.y,dest,cand.y,&algo,ws,workspaceBytes,stream);
        };
        int heurTested=0;
        bool found=false,hasNoSk=false,hasAltNoSk=false,hasSk2=false;
        float bestMs=1e30f,bestNoSkMs=1e30f,altNoSkMs=1e30f,bestSk2Ms=1e30f;
        cublasLtMatmulAlgo_t bestAlgo{},bestNoSk{},altNoSk{},bestSk2{};
        std::pair<int,int> bestNoSkTag{-1,-1};
        std::unique_ptr<LtEvent> ev0,ev1;
        if (shouldTime) {
            ev0=std::make_unique<LtEvent>();
            ev1=std::make_unique<LtEvent>();
        }
        auto eval=[&](const cublasLtMatmulAlgo_t& algo) {
            if (!supported(runAlgo(algo))) return false;
            if (!shouldTime) { bestAlgo=algo; found=true; return true; }
            checkBlas(runAlgo(algo));
            checkCudaLt(cudaEventRecord(ev0->handle,stream));
            for (int rep=0;rep<6;++rep) checkBlas(runAlgo(algo));
            checkCudaLt(cudaEventRecord(ev1->handle,stream));
            checkCudaLt(cudaEventSynchronize(ev1->handle));
            float ms=0; checkCudaLt(cudaEventElapsedTime(&ms,ev0->handle,ev1->handle));
            if (!found || ms<bestMs) { bestMs=ms; bestAlgo=algo; found=true; }
            int sk=algoSplitK(algo);
            if (sk<=1) {
                auto tag=algoTag(algo);
                if (!hasNoSk) {
                    bestNoSk=algo; bestNoSkMs=ms; bestNoSkTag=tag; hasNoSk=true;
                } else if (tag==bestNoSkTag) {
                    if (ms<bestNoSkMs) { bestNoSk=algo; bestNoSkMs=ms; }
                } else if (ms<bestNoSkMs) {
                    altNoSk=bestNoSk; altNoSkMs=bestNoSkMs; hasAltNoSk=true;
                    bestNoSk=algo; bestNoSkMs=ms; bestNoSkTag=tag;
                } else if (!hasAltNoSk || ms<altNoSkMs) {
                    altNoSk=algo; altNoSkMs=ms; hasAltNoSk=true;
                }
            } else if (sk==2) {
                if (!hasSk2 || ms<bestSk2Ms) { bestSk2=algo; bestSk2Ms=ms; hasSk2=true; }
            }
            return true;
        };
        auto trySk=[&](const cublasLtMatmulAlgo_t& base,int sk) {
            cublasLtMatmulAlgo_t alt=base;
            uint32_t red=(sk<=1)?uint32_t(CUBLASLT_REDUCTION_SCHEME_NONE)
                                :uint32_t(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
            if (cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&sk,sizeof(sk))
                !=CUBLAS_STATUS_SUCCESS) return;
            if (cublasLtMatmulAlgoConfigSetAttribute(&alt,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&red,sizeof(red))
                !=CUBLAS_STATUS_SUCCESS) return;
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(handle,cand.op,cand.w,cand.x,
                    cand.y,cand.y,&alt,&chk)==CUBLAS_STATUS_SUCCESS
                && chk.workspaceSize<=workspaceBytes)
                eval(alt);
        };
        for (int i=0;i<count && heurTested<maxTested;++i) {
            if (results[i].state!=CUBLAS_STATUS_SUCCESS || results[i].workspaceSize>workspaceBytes) continue;
            if (!eval(results[i].algo)) continue;
            ++heurTested;
            if (!shouldTime) break;
            if (!tf32) {
                int origSk=algoSplitK(results[i].algo);
                if (origSk>1) trySk(results[i].algo,1);
                if (heurTested<=4) {
                    int skSup=0; size_t ret=0;
                    if (cublasLtMatmulAlgoCapGetAttribute(&results[i].algo,
                            CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,&skSup,sizeof(skSup),&ret)==CUBLAS_STATUS_SUCCESS
                        && skSup) {
                        for (int sk:{2,4}) if (origSk!=sk) trySk(results[i].algo,sk);
                    }
                }
            }
        }
        if (!found) return false;
        cand.result.algo=bestAlgo;
        cand.result.state=CUBLAS_STATUS_SUCCESS;
        cand.result.workspaceSize=workspaceBytes;
        cand.execW=wPtr;
        out.best=bestAlgo;
        out.bestMs=bestMs;
        auto pushCand=[&](const cublasLtMatmulAlgo_t& a) {
            if (out.candCount>=3) return;
            for (int j=0;j<out.candCount;++j) if (sameAlgo(out.cands[j],a)) return;
            out.cands[out.candCount++]=a;
        };
        if (hasNoSk) pushCand(bestNoSk);
        if (hasAltNoSk) pushCand(altNoSk);
        if (hasSk2) pushCand(bestSk2);
        if (out.candCount==0) pushCand(bestAlgo);
        return true;
    }
    template<bool Back> void tuneSo2Triple(int rows,
                                           Matrix a0,const float* in0,float* out0,
                                           Matrix a1,const float* in1,float* out1,
                                           Matrix a2,const float* in2,float* out2,
                                           cudaStream_t warmStream,cudaStream_t capStream,
                                           cudaStream_t br0,cudaStream_t br1,
                                           cudaEvent_t forkEv,cudaEvent_t join0,cudaEvent_t join1) {
        if (mode!="cublaslt") return;
        Matrix mats[3]={a0,a1,a2};
        const float* ins[3]={in0,in1,in2};
        float* outs[3]={out0,out1,out2};
        int ns[3],ks[3];
        bool hasBias[3];
        LtPlan* p[3]{};
        for (int i=0;i<3;++i) {
            ns[i]=Back?mats[i].k:mats[i].n;
            ks[i]=Back?mats[i].n:mats[i].k;
            const float* bias=Back?nullptr:mats[i].bias;
            hasBias[i]=(bias!=nullptr);
            auto pit=plans.find(Key{rows,ns[i],ks[i],Back,bias,mats[i].w});
            if (pit==plans.end() || !pit->second) return;
            p[i]=pit->second.get();
        }
        auto skey=So2Key{rows,ns[0],ks[0],hasBias[0],ns[1],ks[1],hasBias[1],ns[2],ks[2],hasBias[2],Back};
        auto sit=tunedSo2.find(skey);
        if (sit!=tunedSo2.end()) {
            for (int i=0;i<3;++i) {
                if (p[i]->useTransposed==sit->second.useTransposed[i] &&
                    p[i]->separateBias==sit->second.separateBias[i])
                    p[i]->result.algo=sit->second.algo[i];
            }
            return;
        }
        cublasLtMatmulAlgo_t cands[3][3]{};
        int cnt[3]{};
        cublasLtMatmulAlgo_t solo[3]{p[0]->result.algo,p[1]->result.algo,p[2]->result.algo};
        for (int i=0;i<3;++i) {
            auto ak=AlgoKey{rows,ns[i],ks[i],Back,hasBias[i] && !p[i]->separateBias};
            auto ta=tunedAlgos.find(ak);
            if (ta!=tunedAlgos.end() && !ta->second.useOzaki && ta->second.candCount>0 &&
                ta->second.useTransposed==p[i]->useTransposed) {
                cnt[i]=ta->second.candCount;
                for (int j=0;j<cnt[i];++j) cands[i][j]=ta->second.cands[j];
            } else {
                cnt[i]=1;
                cands[i][0]=solo[i];
            }
        }
        checkCudaLt(cudaStreamSynchronize(warmStream));
        LtEvent ev0,ev1;
        float alpha=1.f,beta=0.f;
        void* ws[3]={
            workspace?static_cast<unsigned char*>(workspace):nullptr,
            workspace?static_cast<unsigned char*>(workspace)+workspaceBytes:nullptr,
            workspace?static_cast<unsigned char*>(workspace)+2*workspaceBytes:nullptr
        };
        auto timeCombo=[&](const cublasLtMatmulAlgo_t a[3]) -> float {
            cudaGraph_t g=nullptr;
            cudaGraphExec_t exec=nullptr;
            checkCudaLt(cudaStreamBeginCapture(capStream,cudaStreamCaptureModeThreadLocal));
            checkCudaLt(cudaEventRecord(forkEv,capStream));
            checkCudaLt(cudaStreamWaitEvent(br0,forkEv,0));
            checkCudaLt(cudaStreamWaitEvent(br1,forkEv,0));
            cublasStatus_t st0=cublasLtMatmul(handle,p[0]->op,&alpha,p[0]->execW,p[0]->w,
                                              ins[0],p[0]->x,&beta,outs[0],p[0]->y,outs[0],p[0]->y,
                                              &a[0],ws[0],workspaceBytes,capStream);
            cublasStatus_t st1=cublasLtMatmul(handle,p[1]->op,&alpha,p[1]->execW,p[1]->w,
                                              ins[1],p[1]->x,&beta,outs[1],p[1]->y,outs[1],p[1]->y,
                                              &a[1],ws[1],workspaceBytes,br0);
            cublasStatus_t st2=cublasLtMatmul(handle,p[2]->op,&alpha,p[2]->execW,p[2]->w,
                                              ins[2],p[2]->x,&beta,outs[2],p[2]->y,outs[2],p[2]->y,
                                              &a[2],ws[2],workspaceBytes,br1);
            checkCudaLt(cudaEventRecord(join0,br0));
            checkCudaLt(cudaEventRecord(join1,br1));
            checkCudaLt(cudaStreamWaitEvent(capStream,join0,0));
            checkCudaLt(cudaStreamWaitEvent(capStream,join1,0));
            checkCudaLt(cudaStreamEndCapture(capStream,&g));
            if (st0!=CUBLAS_STATUS_SUCCESS || st1!=CUBLAS_STATUS_SUCCESS || st2!=CUBLAS_STATUS_SUCCESS) {
                if (g) cudaGraphDestroy(g);
                return 1e30f;
            }
            cudaError_t ist=cudaGraphInstantiate(&exec,g,0);
            cudaGraphDestroy(g);
            if (ist!=cudaSuccess) { cudaGetLastError(); return 1e30f; }
            for (int rep=0;rep<2;++rep) checkCudaLt(cudaGraphLaunch(exec,capStream));
            checkCudaLt(cudaEventRecord(ev0.handle,capStream));
            for (int rep=0;rep<8;++rep) checkCudaLt(cudaGraphLaunch(exec,capStream));
            checkCudaLt(cudaEventRecord(ev1.handle,capStream));
            checkCudaLt(cudaEventSynchronize(ev1.handle));
            float ms=0; checkCudaLt(cudaEventElapsedTime(&ms,ev0.handle,ev1.handle));
            cudaGraphExecDestroy(exec);
            return ms;
        };
        cublasLtMatmulAlgo_t best[3]={solo[0],solo[1],solo[2]};
        float bestMs=timeCombo(solo);
        for (int i0=0;i0<cnt[0];++i0)
            for (int i1=0;i1<cnt[1];++i1)
                for (int i2=0;i2<cnt[2];++i2) {
                    cublasLtMatmulAlgo_t cur[3]={cands[0][i0],cands[1][i1],cands[2][i2]};
                    if (sameAlgo(cur[0],solo[0]) && sameAlgo(cur[1],solo[1]) && sameAlgo(cur[2],solo[2]))
                        continue;
                    float ms=timeCombo(cur);
                    if (ms<bestMs) {
                        bestMs=ms;
                        for (int b=0;b<3;++b) best[b]=cur[b];
                    }
                }
        // Also test swapping each branch to its solo-fastest (e.g. splitK>=4) against the Phase-1 winner.
        for (int b=0;b<3;++b) {
            bool inCands=false;
            for (int j=0;j<cnt[b];++j) if (sameAlgo(cands[b][j],solo[b])) inCands=true;
            if (inCands || sameAlgo(best[b],solo[b])) continue;
            cublasLtMatmulAlgo_t cur[3]={best[0],best[1],best[2]};
            cur[b]=solo[b];
            float ms=timeCombo(cur);
            if (ms<bestMs) {
                bestMs=ms;
                best[b]=solo[b];
            }
        }
        TunedSo2 entry{};
        for (int i=0;i<3;++i) {
            entry.algo[i]=best[i];
            entry.useTransposed[i]=p[i]->useTransposed;
            entry.separateBias[i]=p[i]->separateBias;
            p[i]->result.algo=best[i];
        }
        tunedSo2.emplace(skey,entry);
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
            TuneResult tr{};
            if (!tuneCandidate(*plan,w,input,dest,alpha,beta,ws,stream,true,10,tr))
                throw std::runtime_error("no executable batched cuBLASLt algorithm");
            if (!Back && !tf32) {
                bool created=false;
                if (const float* wT=getTransposedWeight(w,n,k,batch,stream,created)) {
                    auto nnPlan=std::make_unique<LtPlan>();
                    TuneResult nnTr{};
                    if (nnPlan->create(m,n,k,false,nullptr,false,batch,sw,sx,sy) &&
                        tuneCandidate(*nnPlan,wT,input,dest,alpha,beta,ws,stream,true,10,nnTr) &&
                        nnTr.bestMs<tr.bestMs*0.98f) {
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
    template<bool Back> void run(int m,Matrix a,const float* input,float* dest,float alpha,
                                 bool add,cudaStream_t stream,bool warm,int wsSlot=0) {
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
                auto algoKey=AlgoKey{m,n,k,Back,bias!=nullptr};
                auto ait=tunedAlgos.find(algoKey);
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
                    auto ak=AlgoKey{m,n,k,Back,fused && bias!=nullptr};
                    auto ta=tunedAlgos.find(ak);
                    if (ta!=tunedAlgos.end() && !ta->second.useOzaki) {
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
                    TuneResult tr{};
                    if (!tuneCandidate(*candidate,a.w,input,dest,alpha,beta,ws,stream,shouldTime,10,tr))
                        return false;
                    bool pickedTransposed=false;
                    if (!Back && !tf32 && shouldTime) {
                        bool created=false;
                        if (const float* wT=getTransposedWeight(a.w,n,k,1,stream,created)) {
                            auto nnCand=std::make_unique<LtPlan>();
                            TuneResult nnTr{};
                            if (nnCand->create(m,n,k,false,fused?bias:nullptr,false) &&
                                tuneCandidate(*nnCand,wT,input,dest,alpha,beta,ws,stream,true,10,nnTr) &&
                                nnTr.bestMs<tr.bestMs*0.98f) {
                                nnCand->useTransposed=true;
                                candidate=std::move(nnCand);
                                tr=nnTr;
                                pickedTransposed=true;
                            } else if (created) {
                                dropTransposedWeight(a.w,n,k,1);
                            }
                        }
                    }
                    bestSimtMs=tr.bestMs;
                    simtTimed=shouldTime;
                    if (shouldTime) {
                        TunedAlgo taEntry{false,pickedTransposed,candidate->result.algo,tr.bestMs,tr.candCount,{}};
                        for (int ci=0;ci<tr.candCount;++ci) taEntry.cands[ci]=tr.cands[ci];
                        tunedAlgos[ak]=taEntry;
                    }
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
                                            tunedAlgos[algoKey]={true,false,bestOzAlgo,ozMs,0,{}};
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
