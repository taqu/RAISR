# RaisrBenchmark — Phase 10.6 GPU performance benchmark for all candidate methods.
# Requires raisr_d3d12 (and therefore raisr_shaders) to be built first.
if(NOT WIN32 OR NOT TARGET raisr_d3d12)
  return()
endif()

add_executable(RaisrBenchmark main.cpp)
target_link_libraries(RaisrBenchmark PRIVATE raisr_d3d12)
if(MSVC)
  target_compile_options(RaisrBenchmark PRIVATE /W4 /permissive- /utf-8)
endif()
if(TARGET raisr_shaders)
  add_dependencies(RaisrBenchmark raisr_shaders)
endif()
