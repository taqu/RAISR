# Direct3D 12 infrastructure shared by the Phase 3 validation harness and the Phase 4 upscaler runtime / RAISR Studio.
add_library(raisr_d3d12 STATIC D3D12Context.cpp GpuResources.cpp GpuReadback.cpp NpyIO.cpp Fsr1Session.cpp GpuValidation.cpp TimingHarness.cpp)
target_include_directories(raisr_d3d12 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(raisr_d3d12 PUBLIC raisr_runtime d3d12 dxgi)
target_compile_definitions(raisr_d3d12 PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)

add_executable(raisr_gpu_test main.cpp)
target_link_libraries(raisr_gpu_test PRIVATE raisr_d3d12)
if(MSVC)
  target_compile_options(raisr_d3d12 PRIVATE /W4 /permissive- /utf-8)
  target_compile_options(raisr_gpu_test PRIVATE /W4 /permissive- /utf-8)
endif()
if(TARGET raisr_shaders)
  add_dependencies(raisr_gpu_test raisr_shaders)
  # GPU execution tests: reported PASS/FAIL, or SKIPPED (exit codes 10-12) - a skip is never a GPU validation pass.
  set(_gpu_args --model "${RAISR_MODEL_DIR}" --shader-dir "${CMAKE_BINARY_DIR}/shaders")
  add_test(NAME gpu_suite COMMAND raisr_gpu_test ${_gpu_args} --suite "${CMAKE_SOURCE_DIR}/tests/fixtures/phase3_golden"
           --output-dir "${CMAKE_BINARY_DIR}/gpu_validation")
  set_tests_properties(gpu_suite PROPERTIES
    SKIP_RETURN_CODE 10
    SKIP_REGULAR_EXPRESSION "STATUS: SKIPPED_MISSING_MODEL|STATUS: SKIPPED_UNSUPPORTED_SHADER_MODEL")
endif()
