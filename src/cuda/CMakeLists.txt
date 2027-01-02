# Intentionally CXX-only: enable_language(CUDA) probes the build host.
find_package(CUDAToolkit REQUIRED)
if(NOT CUDAToolkit_VERSION MATCHES "^13[.]4[.]")
    message(FATAL_ERROR "Use the pinned CUDA 13.4.3 redist")
endif()
find_path(CUTLASS_INCLUDE_DIR cutlass/cutlass.h HINTS "$ENV{CUTLASS_ROOT}/include" REQUIRED)
set(cuda_obj "${CMAKE_CURRENT_BINARY_DIR}/engine.o")
add_custom_command(OUTPUT "${cuda_obj}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -std=c++17 -O3 -Xcompiler=-fPIC --ptxas-options=-v
        --expt-relaxed-constexpr --prec-div=true --prec-sqrt=true --ftz=false
        -gencode=arch=compute_120,code=sm_120 --display-error-number
        "-I${CUTLASS_INCLUDE_DIR}" "-I${PROJECT_SOURCE_DIR}/src/core"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/engine.cu" -o "${cuda_obj}"
    DEPENDS engine.cu chunks.cuh fast_ops.cuh ozaki.cuh ozaki_math.h predicated_gemm.cuh graph.cuh neighbors.cuh search_status.h dense.cuh dense_plan.h gpu.h workspace.h
            ../core/model.h ../core/geometry.h ../core/chunk.h ../core/ops.h ../core/network.h
    VERBATIM)
add_library(netero_cuda STATIC "${cuda_obj}")
set_target_properties(netero_cuda PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(netero_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(netero_cuda PUBLIC netero_core CUDA::cudart CUDA::cublasLt)
