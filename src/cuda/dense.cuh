#pragma once
#include "dense_plan.h"
#include "ops.h"
#include <cublasLt.h>
#include <cutlass/gemm/device/gemm.h>
#include <memory>
#include <cstdlib>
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

// X W^T is W X^T in column-major notation. In the adjoint the first
// operand is transposed, and the reduction dimension and output swap.
struct LtPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},x{},y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t result{};
    bool separateBias=false;
    bool create(int m,int n,int k,bool back,const float* bias,bool tf32) {
        auto compute=tf32?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F;
        checkBlas(cublasLtMatmulDescCreate(&op,compute,CUDA_R_32F));
        cublasOperation_t t=back?CUBLAS_OP_N:CUBLAS_OP_T;
        checkBlas(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        auto ep=bias?CUBLASLT_EPILOGUE_BIAS:CUBLASLT_EPILOGUE_DEFAULT;
        if (!supported(cublasLtMatmulDescSetAttribute(
                op,CUBLASLT_MATMUL_DESC_EPILOGUE,&ep,sizeof(ep)))) return false;
        if (bias && !supported(cublasLtMatmulDescSetAttribute(
                op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)))) return false;
        checkBlas(cublasLtMatrixLayoutCreate(&w,CUDA_R_32F,back?n:k,back?k:n,back?n:k));
        checkBlas(cublasLtMatrixLayoutCreate(&x,CUDA_R_32F,k,m,k));
        checkBlas(cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,n,m,n));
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
struct Dense {
    cublasLtHandle_t handle{};
    using Key=std::tuple<int,int,int,bool,const float*>;
    using AlgoKey=std::tuple<int,int,int,bool,bool>;
    std::map<Key,std::unique_ptr<LtPlan>> plans;
    std::map<AlgoKey,cublasLtMatmulAlgo_t> tunedAlgos;
    std::string mode;
    bool tf32,forceSeparate=false;
    void* workspace=nullptr;
    // Count distinct plans (including the bias address), not graph launches.
    long long fallbacks=0,separateBiasPlans=0;
    Dense(const std::string& backend,const std::string& math):mode(backend),tf32(math=="tf32") {
        if (math!="fp32" && !(tf32 && mode=="cublaslt"))
            throw std::invalid_argument("UMA TF32 requires explicit cuBLASLt selection");
        if (auto option=std::getenv("NETERO_SEPARATE_BIAS")) {
            forceSeparate=std::string(option)=="1";
            if (!forceSeparate && std::string(option)!="0")
                throw std::invalid_argument("NETERO_SEPARATE_BIAS must be 0 or 1");
        }
        if (mode=="cublaslt") checkBlas(cublasLtCreate(&handle));
        else if (mode!="cutlass" && mode!="custom") throw std::invalid_argument("unknown UMA GEMM backend");
    }
    ~Dense(){plans.clear(); if (handle) cublasLtDestroy(handle);}
    template<bool Back> void run(int m,Matrix a,const float* input,float* dest,float alpha,
                                 bool add,cudaStream_t stream,bool warm,int wsSlot=0) {
        int n=Back?a.k:a.n,k=Back?a.n:a.k;
        auto bias=Back?nullptr:a.bias;
        float beta=add?1:0;
        void* ws=workspace?static_cast<unsigned char*>(workspace)+size_t(wsSlot)*workspaceBytes:nullptr;
        if (mode=="cublaslt") {
            auto key=Key{m,n,k,Back,bias};
            auto it=plans.find(key);
            auto multiplyAlgo=[&](const LtPlan& p,const cublasLtMatmulAlgo_t& algo) {
                return cublasLtMatmul(handle,p.op,&alpha,a.w,p.w,input,p.x,&beta,
                                     dest,p.y,dest,p.y,&algo,ws,workspaceBytes,stream);
            };
            auto multiply=[&](const LtPlan& p) {
                return multiplyAlgo(p,p.result.algo);
            };
            if (it==plans.end()) {
                if (!warm) throw std::logic_error("unexpected UMA matrix shape during execution");
                std::unique_ptr<LtPlan> plan;
                auto attempt=[&](bool fused) {
                    auto candidate=std::make_unique<LtPlan>();
                    if (!candidate->create(m,n,k,Back,fused?bias:nullptr,tf32)) return false;
                    auto algoKey=AlgoKey{m,n,k,Back,fused && bias!=nullptr};
                    auto ait=tunedAlgos.find(algoKey);
                    if (ait!=tunedAlgos.end()) {
                        candidate->result.algo=ait->second;
                        candidate->result.state=CUBLAS_STATUS_SUCCESS;
                        candidate->result.workspaceSize=workspaceBytes;
                        if (supported(multiply(*candidate))) {
                            plan=std::move(candidate);
                            return true;
                        }
                    }
                    cublasLtMatmulHeuristicResult_t results[16];
                    int count=candidate->heuristics(handle,results,16);
                    if (count<=0) return false;
                    bool shouldTime=size_t(m)*n*k>=1000000ull && count>1;
                    int tested=0;
                    bool found=false;
                    float bestMs=1e30f;
                    cublasLtMatmulAlgo_t bestAlgo{};
                    std::unique_ptr<LtEvent> ev0,ev1;
                    if (shouldTime) {
                        ev0=std::make_unique<LtEvent>();
                        ev1=std::make_unique<LtEvent>();
                    }
                    auto evalCandidate=[&](const cublasLtMatmulAlgo_t& algo) {
                        if (!supported(multiplyAlgo(*candidate,algo))) return false;
                        ++tested;
                        if (!shouldTime) {
                            bestAlgo=algo; found=true;
                            return true;
                        }
                        checkCudaLt(cudaEventRecord(ev0->handle,stream));
                        for (int rep=0;rep<2;rep++)
                            checkBlas(multiplyAlgo(*candidate,algo));
                        checkCudaLt(cudaEventRecord(ev1->handle,stream));
                        checkCudaLt(cudaEventSynchronize(ev1->handle));
                        float ms=0;
                        checkCudaLt(cudaEventElapsedTime(&ms,ev0->handle,ev1->handle));
                        if (!found || ms<bestMs) {bestMs=ms; bestAlgo=algo; found=true;}
                        return true;
                    };
                    for (int i=0;i<count && tested<10;i++) {
                        if (results[i].state!=CUBLAS_STATUS_SUCCESS ||
                            results[i].workspaceSize>workspaceBytes) continue;
                        if (!evalCandidate(results[i].algo)) continue;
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
                                    if (cublasLtMatmulAlgoCheck(handle,candidate->op,candidate->w,candidate->x,
                                            candidate->y,candidate->y,&alt,&chk)==CUBLAS_STATUS_SUCCESS
                                        && chk.workspaceSize<=workspaceBytes)
                                        evalCandidate(alt);
                                }
                            }
                        }
                    }
                    if (!found) return false;
                    candidate->result.algo=bestAlgo;
                    candidate->result.state=CUBLAS_STATUS_SUCCESS;
                    candidate->result.workspaceSize=workspaceBytes;
                    tunedAlgos[algoKey]=bestAlgo;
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
            if (warm && plans.emplace(Key{m,n,k,Back,bias},nullptr).second) ++fallbacks;
        }
        if (!warm) tiles(m,a,input,dest,Back,1,alpha,add,stream);
    }
};
}
