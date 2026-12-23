cmake_minimum_required(VERSION 3.21)
project(RAISR VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RAISR_BUILD_SHADERS "Compile the HLSL shaders with DXC" ON)
option(RAISR_BUILD_GPU_TESTS "Build the Direct3D 12 validation harness (Windows only)" ${WIN32})
set(RAISR_MODEL_DIR "${CMAKE_SOURCE_DIR}/tests/fixtures/phase3_golden/model" CACHE PATH
    "Phase 2 FP32 export (metadata.json + weights_fp32.bin) used to generate the shader specialization; default = committed copy of V3_red_c_prior1e-3")
set(RAISR_DXC "" CACHE FILEPATH "Path to dxc.exe (must sit next to dxil.dll, otherwise the DXIL is unsigned and D3D12 rejects it)")

# ---- runtime library (no Python, no GPU dependency) ----------------------------------------------------------------------
add_library(raisr_runtime STATIC runtime/src/Json.cpp runtime/src/Sha256.cpp runtime/src/ModelMetadata.cpp runtime/src/Model.cpp runtime/src/TextureFormat.cpp)
target_include_directories(raisr_runtime PUBLIC runtime/include)
if(MSVC)
  target_compile_options(raisr_runtime PRIVATE /W4 /permissive-)
endif()

enable_testing()
add_executable(raisr_model_tests tests/cpp/model_tests.cpp)
target_link_libraries(raisr_model_tests PRIVATE raisr_runtime)
if(RAISR_BUILD_SHADERS)
  add_test(NAME model_loader COMMAND raisr_model_tests "${RAISR_MODEL_DIR}" "${CMAKE_BINARY_DIR}/shaders/shader_config.json")
endif()

# ---- shaders -------------------------------------------------------------------------------------------------------------
if(RAISR_BUILD_SHADERS)
  include(cmake/RaisrShaders.cmake)
endif()

# ---- GPU validation harness ----------------------------------------------------------------------------------------------
if(RAISR_BUILD_GPU_TESTS AND WIN32)
  add_subdirectory(tests/gpu)
endif()

# ---- RAISR Studio (Phase 4) ------------------------------------------------------------------------------------------
option(RAISR_BUILD_STUDIO "Build RAISR Studio (Windows only)" ${WIN32})
if(RAISR_BUILD_STUDIO AND WIN32 AND TARGET raisr_d3d12)
  add_subdirectory(samples/D3D12)
endif()

# ---- Phase 10.6 GPU benchmark ----------------------------------------------------------------------------------------
option(RAISR_BUILD_BENCHMARK "Build RaisrBenchmark (Windows only)" ${WIN32})
if(RAISR_BUILD_BENCHMARK AND WIN32 AND TARGET raisr_d3d12)
  add_subdirectory(tools/benchmark)
  add_subdirectory(tools/fsr1_reference)
endif()
