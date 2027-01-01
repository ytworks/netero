#pragma once
#include <cublasLt.h>
#include <cutlass/gemm/device/gemm.h>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <map>

namespace netero {
namespace cuda_native {
inline void checkBlas(cublasStatus_t s) {
    if (s!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt failure "+std::to_string(int(s)));
}
struct LtPlan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},x{},y{};
    // The row-major linear map X W^T is W X^T in column-major form.
    LtPlan(int m,int n,int k,bool back) {
        checkBlas(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F_PEDANTIC,CUDA_R_32F));
        cublasOperation_t t=back?CUBLAS_OP_N:CUBLAS_OP_T;
        checkBlas(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        checkBlas(cublasLtMatrixLayoutCreate(&w,CUDA_R_32F,back?n:k,back?k:n,back?n:k));
        checkBlas(cublasLtMatrixLayoutCreate(&x,CUDA_R_32F,k,m,k));
        checkBlas(cublasLtMatrixLayoutCreate(&y,CUDA_R_32F,n,m,n));
    }
    ~LtPlan() {
        cublasLtMatmulDescDestroy(op);
        cublasLtMatrixLayoutDestroy(w);
        cublasLtMatrixLayoutDestroy(x);
        cublasLtMatrixLayoutDestroy(y);
    }
};
__global__ void addBias(float* out,const float* bias,size_t count,int n) {
    size_t j=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (j<count) out[j]+=bias[j%n];
}

// Tile X and W separately. Each warp reuses the loaded tile, and the
// transpose stride includes one pad element to avoid shared bank conflicts.
template<bool Back> __global__ void customGemm(Step s,const GridState* state) {
    __shared__ float x[16][17],w[16][17];
    int r=s.op.p?s.op.p:1;
    int rows=(s.op.edge?state->total:s.spec.n)*r;
    int n=(Back?s.aw:s.op.width)/r,k=(Back?s.op.width:s.aw)/r;
    int tx=threadIdx.x,ty=threadIdx.y,col=blockIdx.x*16+tx;
    size_t row=(size_t(blockIdx.z)*gridDim.y+blockIdx.y)*16+ty;
    if (row-ty>=size_t(rows)) return;
    const float* input=Back?s.grad:s.a;
    float value=0;
    for (int t=0;t<k;t+=16) {
        x[ty][tx]=(row<size_t(rows) && t+tx<k)?input[row*k+t+tx]:0;
        int j=blockIdx.x*16+ty;
        if (Back) w[ty][tx]=(col<n && t+ty<k)?s.weights[size_t(t+ty)*n+col]:0;
        else w[tx][ty]=(j<n && t+tx<k)?s.weights[size_t(j)*k+t+tx]:0;
        __syncthreads();
        #pragma unroll
        for (int z=0;z<16;z++) value+=x[ty][z]*w[z][tx];
        __syncthreads();
    }
    if (row<size_t(rows) && col<n) {
        if (Back) s.da[row*n+col]+=value;
        else s.out[row*n+col]=value+s.weights[size_t(k)*n+col];
    }
}

struct Dense {
    cublasLtHandle_t handle{};
    std::map<std::tuple<int,int,int,bool>,std::unique_ptr<LtPlan>> plans;
    std::string mode;
    explicit Dense(const std::string& backend):mode(backend) {
        if (mode=="cublaslt") checkBlas(cublasLtCreate(&handle));
        else if (mode!="cutlass" && mode!="custom") throw std::invalid_argument("unknown UMA GEMM backend");
    }
    ~Dense(){ if (handle) cublasLtDestroy(handle); }
    template<bool Back> void run(Step s,int rows,cudaStream_t stream) {
        int r=s.op.p?s.op.p:1,m=rows*r,n=(Back?s.aw:s.op.width)/r,k=(Back?s.op.width:s.aw)/r;
        const float *input=Back?s.grad:s.a;
        float *dest=Back?s.da:s.out;
        float alpha=1,beta=Back?1:0;
        if (mode=="cublaslt") {
            auto& layout=plans[std::make_tuple(m,n,k,Back)];
            if (!layout) layout=std::make_unique<LtPlan>(m,n,k,Back);
            auto& p=*layout;
            checkBlas(cublasLtMatmul(handle,p.op,&alpha,s.weights,p.w,input,p.x,&beta,
                                    dest,p.y,dest,p.y,nullptr,nullptr,0,stream));
        } else {
            using Row=cutlass::layout::RowMajor;
            using Col=cutlass::layout::ColumnMajor;
            using B=typename std::conditional<Back,Row,Col>::type;
            // SIMT FP32, no tensor input down-conversion.
            using Kernel=cutlass::gemm::device::Gemm<float,Row,float,B,float,Row,float,
                         cutlass::arch::OpClassSimt,cutlass::arch::Sm80>;
            typename Kernel::Arguments args({m,n,k},{input,k},{s.weights,Back?n:k},
                                             {dest,n},{dest,n},{alpha,beta});
            Kernel kernel;
            if (kernel(args,nullptr,stream)!=cutlass::Status::kSuccess)
                throw std::runtime_error("CUTLASS FP32 GEMM rejected shape");
        }
        if (!Back) addBias<<<(size_t(m)*n+255)/256,256,0,stream>>>(dest,s.weights+size_t(n)*k,size_t(m)*n,n);
    }
};
}
}
