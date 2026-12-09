# Shader build graph: generated model config -> DXC -> DXIL (+ disassembly). Rebuilds when an HLSL file, the generated
# configuration, the model metadata or the compiler flags change.

# ---- locate DXC (configurable, no workstation specific paths) -----------------------------------------------------------
# Candidates: -DRAISR_DXC, $DXC_PATH, dxc on PATH, standard Windows SDK layout (highest version first). The first candidate that
# has dxil.dll next to it wins (dxil.dll is what SIGNS the DXIL; unsigned DXIL is rejected by Direct3D 12).
set(_candidates)
if(RAISR_DXC)
  list(APPEND _candidates "${RAISR_DXC}")
endif()
if(DEFINED ENV{DXC_PATH})
  list(APPEND _candidates "$ENV{DXC_PATH}")
endif()
find_program(_dxc_on_path NAMES dxc NO_CACHE)
if(_dxc_on_path)
  list(APPEND _candidates "${_dxc_on_path}")
endif()
file(GLOB _sdk_dxc "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/*/x64/dxc.exe")
list(SORT _sdk_dxc COMPARE NATURAL ORDER DESCENDING)
list(APPEND _candidates ${_sdk_dxc})
set(_dxc "")
foreach(_c IN LISTS _candidates)
  if(EXISTS "${_c}")
    get_filename_component(_d "${_c}" DIRECTORY)
    if(EXISTS "${_d}/dxil.dll")
      set(_dxc "${_c}")
      break()
    elseif(NOT _dxc_unsigned)
      set(_dxc_unsigned "${_c}")
    endif()
  endif()
endforeach()
if(NOT _dxc AND _dxc_unsigned)
  set(_dxc "${_dxc_unsigned}")
  message(WARNING "No dxil.dll next to ${_dxc}: DXC will emit UNSIGNED DXIL that Direct3D 12 rejects. Install the Windows SDK or pass -DRAISR_DXC.")
endif()
if(NOT _dxc)
  message(FATAL_ERROR "dxc.exe not found. Install the Windows SDK or pass -DRAISR_DXC=<path to dxc.exe> (or set DXC_PATH).")
endif()
set(RAISR_DXC_EXE "${_dxc}")
message(STATUS "RAISR: dxc = ${RAISR_DXC_EXE}")

find_program(RAISR_UV uv)
find_package(Python3 COMPONENTS Interpreter)
if(RAISR_UV)
  set(_py_cmd "${RAISR_UV}" run python)
elseif(Python3_FOUND)
  set(_py_cmd "${Python3_EXECUTABLE}")
else()
  message(FATAL_ERROR "uv or python is required to generate the shader configuration")
endif()

set(RAISR_SHADER_OUT "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${RAISR_SHADER_OUT}")

# ---- generated configuration --------------------------------------------------------------------------------------------
add_custom_command(
  OUTPUT "${RAISR_SHADER_OUT}/RAISRModelConfig.hlsli" "${RAISR_SHADER_OUT}/shader_config.json"
  COMMAND ${_py_cmd} tools/generate_shader_config.py --model "${RAISR_MODEL_DIR}" --out "${RAISR_SHADER_OUT}"
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  DEPENDS "${CMAKE_SOURCE_DIR}/tools/generate_shader_config.py" "${RAISR_MODEL_DIR}/metadata.json" "${RAISR_MODEL_DIR}/weights_fp32.bin"
  COMMENT "Generating shader model configuration from ${RAISR_MODEL_DIR}"
  VERBATIM)

file(GLOB RAISR_HLSL_FILES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/shaders/*.hlsl" "${CMAKE_SOURCE_DIR}/shaders/*.hlsli"
     "${CMAKE_SOURCE_DIR}/shaders/baseline/*.hlsl")

# compiler settings are part of the dependency graph: touch-on-change flags file
set(_flags_file "${RAISR_SHADER_OUT}/dxc_flags.txt")
file(GENERATE OUTPUT "${_flags_file}" CONTENT "dxc=${RAISR_DXC_EXE}\nSM=cs_6_2\n")

# name  entry  source  extra-args...
function(raisr_add_shader name entry source)
  set(_out "${RAISR_SHADER_OUT}/${name}.dxil")
  add_custom_command(
    OUTPUT "${_out}" "${RAISR_SHADER_OUT}/${name}.asm"
    COMMAND "${RAISR_DXC_EXE}" -T cs_6_2 -E ${entry} ${ARGN}
            -I "${RAISR_SHADER_OUT}" -I "${CMAKE_SOURCE_DIR}/shaders"
            -Fo "${_out}" -Fc "${RAISR_SHADER_OUT}/${name}.asm" "${CMAKE_SOURCE_DIR}/shaders/${source}"
    DEPENDS ${RAISR_HLSL_FILES} "${RAISR_SHADER_OUT}/RAISRModelConfig.hlsli" "${_flags_file}"
    COMMENT "DXC ${name} (${entry}) ${ARGN}"
    VERBATIM)
  set_property(GLOBAL APPEND PROPERTY RAISR_SHADER_OUTPUTS "${_out}")
endfunction()

raisr_add_shader(raisr_raw               CSMain RAISR.hlsl -O3 -D RAISR_MODE=0)
raisr_add_shader(raisr_fixed_hash        CSMain RAISR.hlsl -O3 -D RAISR_MODE=1)
raisr_add_shader(raisr_debug             CSMain RAISR.hlsl -O3 -D RAISR_MODE=2)
raisr_add_shader(raisr_fixed_hash_debug  CSMain RAISR.hlsl -O3 -D RAISR_MODE=3)
raisr_add_shader(raisr_raw_nomad         CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_ACCUM_MAD=0)
raisr_add_shader(raisr_raw_debugbuild    CSMain RAISR.hlsl -Od -Zi -Qembed_debug -D RAISR_MODE=0)
raisr_add_shader(baseline_nearest        CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=0)
raisr_add_shader(baseline_bilinear       CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=1)
raisr_add_shader(baseline_bicubic        CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=2)
raisr_add_shader(raisr_probe_tensor      CSProbeTensor  RAISRProbe.hlsl -O3)
raisr_add_shader(raisr_probe_feature     CSProbeFeature RAISRProbe.hlsl -O3)

get_property(_all GLOBAL PROPERTY RAISR_SHADER_OUTPUTS)
add_custom_target(raisr_shaders ALL DEPENDS ${_all})
