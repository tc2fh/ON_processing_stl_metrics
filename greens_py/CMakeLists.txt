# Builds the greens._greens extension: pybind11 bindings (src/cpp) compiled together with the upstream
# GreensV4_GPU sources from the git submodule at the repository root. Four upstream files are replaced by
# versions of our own (nrutil.cpp and the three bicgstabBLASD*.cpp, see below), everything else is compiled as it
# is (with the shim.h force-include).
#
# CUDA. When a CUDA toolkit of version 12.8 or newer is found the upstream GPU sources are compiled too (9 C++
# files, 4 .cu kernels, src/cuda/probe.cu and src/cuda/bicgstabBLASD.cpp in place of three upstream files) and
# device="gpu" works; otherwise the GPU entry points are replaced by src/cpp/gpu_stubs.cpp and the extension is
# CPU only. Force a CPU-only build with -DGREENS_WITH_CUDA=OFF (for example: uv sync --config-settings
# cmake.define.GREENS_WITH_CUDA=OFF, or set the environment variable GREENS_WITH_CUDA=OFF).
#
# Compiler choice on Windows. nvcc can only use MSVC as its host compiler, and it must be found without a
# prepared "Developer Command Prompt". pyproject.toml therefore selects the "Visual Studio 17 2022" generator
# whenever the CUDA toolkit installer's CUDA_PATH variable is set (the CUDA Visual Studio integration then
# locates nvcc and cl.exe by itself); without CUDA the Ninja generator with whatever compiler is on PATH is used,
# like netflow. If the Visual Studio build fails (for example because VS 2022 is not installed) pyproject.toml
# retries once as a CPU-only Ninja build with GREENS_CUDA_FALLBACK=ON, so that a missing GPU toolchain never
# makes the installation fail. The shim.h force-include works with both MSVC and GCC.
cmake_minimum_required(VERSION 3.21)
# The Visual Studio CUDA integration reads the toolkit location from a version specific variable; naming the
# toolkit explicitly in the toolset makes CUDA_PATH alone enough.
if(CMAKE_GENERATOR MATCHES "Visual Studio" AND DEFINED ENV{CUDA_PATH} AND NOT CMAKE_GENERATOR_TOOLSET)
  set(CMAKE_GENERATOR_TOOLSET "cuda=$ENV{CUDA_PATH}")
endif()
project(greens LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Location of the upstream sources (git submodule at the repo root).
set(GREENS_UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../GreensV4_GPU" CACHE PATH "GreensV4_GPU source directory")
if(NOT EXISTS "${GREENS_UPSTREAM_DIR}/greens.cpp")
  message(FATAL_ERROR
    "GreensV4_GPU sources not found in ${GREENS_UPSTREAM_DIR}. "
    "Run `git submodule update --init GreensV4_GPU` or pass -DGREENS_UPSTREAM_DIR=<path>.")
endif()

option(GREENS_WITH_CUDA "Compile the GPU path when a suitable CUDA toolkit is available" ON)
option(GREENS_CUDA_FALLBACK "Set by pyproject.toml when the GPU build failed and this is the CPU-only retry" OFF)
set(GREENS_HAVE_CUDA OFF)
if(GREENS_CUDA_FALLBACK)
  set(GREENS_WITH_CUDA OFF)
  message(WARNING
    "greens: the first build attempt failed (see the output above; if it was the GPU toolchain, the usual causes "
    "are that Visual Studio 2022 with the C++ workload or the CUDA toolkit's Visual Studio integration is not "
    "installed). Building the CPU-only version instead: device='gpu' will not be available. Fix the toolchain and "
    "reinstall, or set GREENS_WITH_CUDA=OFF to build CPU-only on purpose. If this build fails too, its error is "
    "the real one.")
endif()
if(GREENS_WITH_CUDA)
  # The version comes from find_package so that it is known before the language is enabled: the architecture
  # list below contains sm_120 (Blackwell, RTX 50 series), which nvcc only knows from 12.8 on.
  find_package(CUDAToolkit QUIET)
  if(NOT CUDAToolkit_FOUND)
    message(STATUS "greens: no CUDA toolkit found, building without GPU support")
  elseif(CUDAToolkit_VERSION VERSION_LESS 12.8)
    message(WARNING
      "greens: CUDA toolkit ${CUDAToolkit_VERSION} is older than 12.8, which the GPU architectures this build "
      "targets (up to sm_120) need. Building without GPU support; install CUDA 12.8 or newer to enable it.")
  else()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Turing to Blackwell; the last entry also embeds PTX for newer GPUs (which the driver cannot always
        # compile, so the first GPU run checks that a kernel launches, see src/cuda/probe.cu).
        set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;120")
      endif()
      enable_language(CUDA)
      set(GREENS_HAVE_CUDA ON)
    else()
      message(WARNING "greens: CMake cannot use the CUDA toolkit with this generator, building without GPU support")
    endif()
  endif()
endif()
message(STATUS "greens: CUDA support ${GREENS_HAVE_CUDA}")

find_package(pybind11 CONFIG REQUIRED)

# Everything except main.cpp (whose globals are re-declared in globals.cpp), testconvect.cpp (never called),
# nrutil.cpp (replaced) and the GPU sources.
set(UPSTREAM_NAMES
  analyzenet bicgstab blood cmgui contour contr_lines contr_shade convect eval gaussj greens histogram
  initgreens input ludcmp outboun picturenetwork postgreens putrank setuparrays0 setuparrays1
  setuparrays2 tissrate)
set(GPU_CPP_NAMES
  bicgstabBLASSt bicgstabBLASStend bicgstabBLASStinit
  tissueGPU1c tissueGPU2c tissueGPU3c tissueGPUcopy tissueGPUend tissueGPUinit)
set(GPU_CU_NAMES tissueGPU1 tissueGPU2 tissueGPU3 tissueGPU4)
set(PROBE_CU "${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/probe.cu")

# src/cpp/nrutil.cpp replaces upstream nrutil.cpp (size_t element counts, bounds checks, see its header).
set(UPSTREAM_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/nrutil.cpp")
foreach(name IN LISTS UPSTREAM_NAMES)
  list(APPEND UPSTREAM_SOURCES "${GREENS_UPSTREAM_DIR}/${name}.cpp")
endforeach()
set(GPU_SOURCES)
foreach(name IN LISTS GPU_CPP_NAMES)
  list(APPEND GPU_SOURCES "${GREENS_UPSTREAM_DIR}/${name}.cpp")
endforeach()
set(CU_SOURCES)
foreach(name IN LISTS GPU_CU_NAMES)
  list(APPEND CU_SOURCES "${GREENS_UPSTREAM_DIR}/${name}.cu")
endforeach()

set(SHIM "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/shim.h")
set(UPSTREAM_INCLUDES "${GREENS_UPSTREAM_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp")

# Upstream's own files are compiled as they are, with shim.h force-included to reroute the C runtime calls that
# are unsafe inside a Python process.
add_library(greens_upstream OBJECT ${UPSTREAM_SOURCES})
# The files with loops that run for minutes without printing poll for Ctrl-C (see src/cpp/shim.h).
foreach(name greens bicgstab gaussj ludcmp)
  set_source_files_properties("${GREENS_UPSTREAM_DIR}/${name}.cpp" PROPERTIES COMPILE_DEFINITIONS GREENS_POLL)
endforeach()
target_include_directories(greens_upstream PRIVATE ${UPSTREAM_INCLUDES})
if(MSVC)
  target_compile_options(greens_upstream PRIVATE "/FI${SHIM}" /W0)
else()
  target_compile_options(greens_upstream PRIVATE -include "${SHIM}" -w)
endif()

set(MODULE_SOURCES src/cpp/bindings.cpp src/cpp/runtime.cpp src/cpp/globals.cpp $<TARGET_OBJECTS:greens_upstream>)

if(GREENS_HAVE_CUDA)
  # The 9 C++ GPU sources see the old CUDA SDK sample headers (cutil_inline.h, shrUtils.h) through
  # src/cpp/compat; the CUDA headers are included before the shim defines its macros.
  add_library(greens_gpu_cpp OBJECT ${GPU_SOURCES})
  target_include_directories(greens_gpu_cpp PRIVATE ${UPSTREAM_INCLUDES} "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/compat"
                                                    ${CUDAToolkit_INCLUDE_DIRS})
  target_compile_definitions(greens_gpu_cpp PRIVATE GREENS_GPU_SOURCE)
  if(MSVC)
    target_compile_options(greens_gpu_cpp PRIVATE "/FI${SHIM}" /W0)
  else()
    target_compile_options(greens_gpu_cpp PRIVATE -include "${SHIM}" -w)
  endif()

  # Our replacement of the three bicgstabBLASD*.cpp files (see its header for the deviations); it talks to
  # the runtime through runtime_api.h instead of the shim.
  add_library(greens_gpu_replacement OBJECT src/cuda/bicgstabBLASD.cpp)
  target_include_directories(greens_gpu_replacement PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp" ${CUDAToolkit_INCLUDE_DIRS})

  add_library(greens_gpu_cu OBJECT ${CU_SOURCES} ${PROBE_CU})
  target_include_directories(greens_gpu_cu PRIVATE ${UPSTREAM_INCLUDES} "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/compat")
  set_target_properties(greens_gpu_cu PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
  list(APPEND MODULE_SOURCES $<TARGET_OBJECTS:greens_gpu_cpp> $<TARGET_OBJECTS:greens_gpu_replacement>
       $<TARGET_OBJECTS:greens_gpu_cu>)
else()
  list(APPEND MODULE_SOURCES src/cpp/gpu_stubs.cpp)
endif()

pybind11_add_module(_greens ${MODULE_SOURCES})
target_include_directories(_greens PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp")
target_link_libraries(_greens PRIVATE ${CMAKE_DL_LIBS})  # runtime.cpp loads NVML on Linux with dlopen
if(GREENS_HAVE_CUDA)
  target_compile_definitions(_greens PRIVATE GREENS_HAS_CUDA)
  target_link_libraries(_greens PRIVATE CUDA::cudart_static CUDA::cublas)
  if(MSVC)
    # cuBLAS is a DLL of about 260 MB of private memory once loaded, which only the GPU path needs: load it on the
    # first GPU run instead of at import. runtime.cpp checks that it can be loaded before a GPU run starts.
    file(GLOB CUBLAS_DLLS "${CUDAToolkit_BIN_DIR}/x64/cublas64_*.dll" "${CUDAToolkit_BIN_DIR}/cublas64_*.dll")
    if(CUBLAS_DLLS)
      list(GET CUBLAS_DLLS 0 CUBLAS_DLL_PATH)
      get_filename_component(CUBLAS_DLL_NAME "${CUBLAS_DLL_PATH}" NAME)
      target_link_libraries(_greens PRIVATE delayimp)
      target_link_options(_greens PRIVATE "/DELAYLOAD:${CUBLAS_DLL_NAME}")
      target_compile_definitions(_greens PRIVATE "GREENS_CUBLAS_DLL=\"${CUBLAS_DLL_NAME}\"")
    endif()
  endif()
  # Tells greens/__init__.py where the cuBLAS DLL lives (Python does not search PATH for DLLs).
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/_cuda_bin.txt" CONTENT "${CUDAToolkit_BIN_DIR}")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_cuda_bin.txt" DESTINATION greens)
endif()

if(MINGW)
  # Self-contained module: no dependency on the MinGW runtime DLLs.
  target_link_options(_greens PRIVATE -static -static-libgcc -static-libstdc++)
endif()

install(TARGETS _greens LIBRARY DESTINATION greens RUNTIME DESTINATION greens)
