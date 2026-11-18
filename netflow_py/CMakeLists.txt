# Builds the netflow._netflow extension: pybind11 bindings (src/cpp) compiled together with the unmodified
# upstream NetFlowV2 sources from the git submodule at the repository root.
cmake_minimum_required(VERSION 3.21)
project(netflow LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Location of the unmodified upstream sources (git submodule at the repo root).
set(NETFLOW_UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../NetFlowV2" CACHE PATH "NetFlowV2 source directory")
if(NOT EXISTS "${NETFLOW_UPSTREAM_DIR}/flow.cpp")
  message(FATAL_ERROR
    "NetFlowV2 sources not found in ${NETFLOW_UPSTREAM_DIR}. "
    "Run `git submodule update --init NetFlowV2` or pass -DNETFLOW_UPSTREAM_DIR=<path>.")
endif()

find_package(pybind11 CONFIG REQUIRED)

# Everything except main.cpp, whose globals are re-declared in globals.cpp.
set(UPSTREAM_NAMES
  analyzenet analyzeresults cmgui dishem dishem_generalized flow flowtest
  histogram input nrutil picturenetwork putrank setuparrays1 solve viscor writeflow)
set(UPSTREAM_SOURCES)
foreach(name IN LISTS UPSTREAM_NAMES)
  list(APPEND UPSTREAM_SOURCES "${NETFLOW_UPSTREAM_DIR}/${name}.cpp")
endforeach()

# Upstream is compiled as is, with shim.h force-included to reroute the C
# runtime calls that are unsafe inside a Python process.
add_library(netflow_upstream OBJECT ${UPSTREAM_SOURCES})
target_include_directories(netflow_upstream PRIVATE "${NETFLOW_UPSTREAM_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp")
if(MSVC)
  target_compile_options(netflow_upstream PRIVATE "/FI${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/shim.h" /W0)
else()
  target_compile_options(netflow_upstream PRIVATE -include "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp/shim.h" -w)
endif()

pybind11_add_module(_netflow
  src/cpp/bindings.cpp
  src/cpp/runtime.cpp
  src/cpp/globals.cpp
  $<TARGET_OBJECTS:netflow_upstream>)
target_include_directories(_netflow PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/cpp")

if(MINGW)
  # Self-contained module: no dependency on the MinGW runtime DLLs.
  target_link_options(_netflow PRIVATE -static -static-libgcc -static-libstdc++)
endif()

install(TARGETS _netflow LIBRARY DESTINATION netflow RUNTIME DESTINATION netflow)
