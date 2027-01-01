find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(SWIG 4.3 REQUIRED)
if(NOT OPENMM_ROOT)
    set(OPENMM_ROOT "$ENV{OPENMM_ROOT}")
endif()
if(NOT OPENMM_ROOT)
    # Distribution metadata does not import OpenMM or load any platform plugins.
    execute_process(COMMAND "${Python_EXECUTABLE}" -c
        "from importlib.metadata import distribution; print(distribution('openmm').locate_file('OpenMM.libs'))"
        OUTPUT_VARIABLE OPENMM_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
endif()
find_path(UMA_OPENMM_INCLUDE OpenMM.h PATHS "${OPENMM_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(UMA_OPENMM_CORE OpenMM PATHS "${OPENMM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

if(APPLE)
    set(origin "@loader_path")
else()
    set(origin "$ORIGIN")
endif()
# The first layout is the pip OpenMM wheel. The second is a conda prefix.
set(uma_rpath "${origin};${origin}/../OpenMM.libs/lib;${origin}/../../..")

add_library(OpenMMUma SHARED UmaForce.cpp ReferenceKernel.cpp)
target_include_directories(OpenMMUma PUBLIC "${UMA_OPENMM_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(OpenMMUma PUBLIC "${UMA_OPENMM_CORE}" PRIVATE netero_core)
if(NOT APPLE)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    target_link_libraries(OpenMMUma PRIVATE OpenSSL::Crypto)
endif()
target_compile_features(OpenMMUma PUBLIC cxx_std_17)
set_target_properties(OpenMMUma PROPERTIES INSTALL_RPATH "${uma_rpath}")

set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/NeteroWrapper.cpp")
set(bindings "${CMAKE_CURRENT_BINARY_DIR}/bindings.py")
add_custom_command(OUTPUT "${wrapper}" "${bindings}"
    COMMAND "${SWIG_EXECUTABLE}" -python -c++ -w314,325,453 -o "${wrapper}"
        -outdir "${CMAKE_CURRENT_BINARY_DIR}" "-I${UMA_OPENMM_INCLUDE}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/netero.i"
    DEPENDS netero.i UmaForce.h "${UMA_OPENMM_INCLUDE}/swig/OpenMMSwigHeaders.i" VERBATIM)
Python_add_library(_bindings MODULE WITH_SOABI "${wrapper}")
target_link_libraries(_bindings PRIVATE OpenMMUma)
set_target_properties(_bindings PROPERTIES INSTALL_RPATH "${uma_rpath}")
install(TARGETS OpenMMUma _bindings LIBRARY DESTINATION openmm_uma)
install(FILES "${bindings}" DESTINATION openmm_uma)
install(FILES UmaForce.h DESTINATION openmm_uma/include)

if(NETERO_CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_library(UMA_OPENMM_CUDA OpenMMCUDA PATHS "${OPENMM_ROOT}/lib/plugins" "${OPENMM_ROOT}/lib"
        NO_DEFAULT_PATH REQUIRED)
    # Do not enable the CUDA language. Its compiler ABI probe can run a binary
    # that enumerates devices, even with an explicit CMAKE_CUDA_ARCHITECTURES.
    set(adapter "${CMAKE_CURRENT_BINARY_DIR}/Adapter.o")
    add_custom_command(OUTPUT "${adapter}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -std=c++17 -Xcompiler=-fPIC --ptxas-options=-v
            -gencode=arch=compute_120,code=sm_120 -O3 -c "${CMAKE_CURRENT_SOURCE_DIR}/Adapter.cu"
            -o "${adapter}"
        DEPENDS Adapter.cu Adapter.h VERBATIM)
    add_library(OpenMMUmaCUDA SHARED CudaKernel.cpp "${adapter}")
    target_link_libraries(OpenMMUmaCUDA PRIVATE OpenMMUma netero_cuda "${UMA_OPENMM_CUDA}" CUDA::cudart)
    set_target_properties(OpenMMUmaCUDA PROPERTIES INSTALL_RPATH
        "${uma_rpath};${origin}/../OpenMM.libs/lib/plugins;${origin}/../../../plugins;${origin}/../nvidia/cu13/lib")
    install(TARGETS OpenMMUmaCUDA LIBRARY DESTINATION openmm_uma)
endif()
