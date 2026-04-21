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

if(APPLE)
    set_target_properties(inference benchmark PROPERTIES
        INSTALL_RPATH "@loader_path/../onnxruntime/lib"
        BUILD_WITH_INSTALL_RPATH TRUE)
elseif(UNIX)
    set_target_properties(inference benchmark PROPERTIES
        INSTALL_RPATH "$ORIGIN/../onnxruntime/lib"
        BUILD_WITH_INSTALL_RPATH TRUE)
endif()
