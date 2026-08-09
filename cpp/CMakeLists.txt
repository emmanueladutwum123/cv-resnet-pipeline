cmake_minimum_required(VERSION 3.16)
project(CVResNetCPP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set ONNX Runtime path (override with -DONNXRUNTIME_DIR=...)
set(ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../onnxruntime" CACHE PATH "ONNX Runtime root dir")

if(NOT EXISTS "${ONNXRUNTIME_DIR}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime not found at ${ONNXRUNTIME_DIR}.\n"
        "Download from https://github.com/microsoft/onnxruntime/releases\n"
        "and set -DONNXRUNTIME_DIR=/path/to/onnxruntime")
endif()

include_directories("${ONNXRUNTIME_DIR}/include")
link_directories("${ONNXRUNTIME_DIR}/lib")

add_executable(inference  inference.cpp)
add_executable(benchmark  benchmark_cpp.cpp)

target_link_libraries(inference  onnxruntime)
target_link_libraries(benchmark  onnxruntime)

# The runtime search path is taken from ONNXRUNTIME_DIR directly rather than
# expressed relative to the binary.
#
# The previous form, "@loader_path/../onnxruntime/lib", assumed the executable
# sat one directory below the repository root. It sits two below --
# cpp/build/inference -- so the loader resolved cpp/onnxruntime/lib and the
# binaries linked cleanly and then died at startup with a dyld error. A
# relative rpath also silently breaks whenever ONNXRUNTIME_DIR points somewhere
# else, which is the documented way to supply it.
set_target_properties(inference benchmark PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_DIR}/lib"
    INSTALL_RPATH "${ONNXRUNTIME_DIR}/lib")
