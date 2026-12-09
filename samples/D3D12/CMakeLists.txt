# RAISR Studio (Phase 4). Headless front end today; Win32 + Dear ImGui viewer is a later slice of this phase.
execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} OUTPUT_VARIABLE RAISR_GIT_REV ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT RAISR_GIT_REV)
  set(RAISR_GIT_REV unknown)
endif()

add_library(raisr_upscaler STATIC ${CMAKE_SOURCE_DIR}/runtime/src/Upscaler.cpp)
target_link_libraries(raisr_upscaler PUBLIC raisr_d3d12)
if(MSVC)
  target_compile_options(raisr_upscaler PRIVATE /W4 /permissive-)
endif()

add_executable(RAISRStudio main.cpp ImageIO.cpp Metrics.cpp Benchmark.cpp)
target_link_libraries(RAISRStudio PRIVATE raisr_upscaler windowscodecs ole32)
target_compile_definitions(RAISRStudio PRIVATE RAISR_SOURCE_REVISION="${RAISR_GIT_REV}")
if(MSVC)
  target_compile_options(RAISRStudio PRIVATE /W4 /permissive-)
endif()
if(TARGET raisr_shaders)
  add_dependencies(RAISRStudio raisr_shaders)
  add_custom_command(TARGET RAISRStudio POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:RAISRStudio>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_BINARY_DIR}/shaders" "$<TARGET_FILE_DIR:RAISRStudio>/shaders"
    COMMENT "Staging shader bytecode next to RAISRStudio")
endif()

# ---- application unit tests (no GPU needed) ----
add_executable(studio_unit_tests ${CMAKE_SOURCE_DIR}/tests/application/studio_unit_tests.cpp ImageIO.cpp Metrics.cpp Benchmark.cpp)
target_include_directories(studio_unit_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(studio_unit_tests PRIVATE raisr_upscaler windowscodecs ole32)
if(MSVC)
  target_compile_options(studio_unit_tests PRIVATE /W4 /permissive-)
endif()
add_test(NAME studio_unit COMMAND studio_unit_tests)
