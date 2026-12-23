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

file(GLOB RAISR_HLSL_FILES CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/shaders/*.hlsl" "${CMAKE_SOURCE_DIR}/shaders/*.hlsli"
     "${CMAKE_SOURCE_DIR}/shaders/baseline/*.hlsl" "${CMAKE_SOURCE_DIR}/shaders/fsr1/*.hlsl"
     "${CMAKE_SOURCE_DIR}/shaders/fsr1_reference/*.hlsl"
     "${CMAKE_SOURCE_DIR}/shaders/generated/*.hlsli")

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

# ---- production RAISR variants (RGBA32F reference) -----------------------------------------------------------------------
raisr_add_shader(raisr_raw               CSMain RAISR.hlsl -O3 -D RAISR_MODE=0)
raisr_add_shader(raisr_fixed_hash        CSMain RAISR.hlsl -O3 -D RAISR_MODE=1)
raisr_add_shader(raisr_debug             CSMain RAISR.hlsl -O3 -D RAISR_MODE=2)
raisr_add_shader(raisr_fixed_hash_debug  CSMain RAISR.hlsl -O3 -D RAISR_MODE=3)
raisr_add_shader(raisr_raw_nomad         CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_ACCUM_MAD=0)
raisr_add_shader(raisr_raw_debugbuild    CSMain RAISR.hlsl -Od -Zi -Qembed_debug -D RAISR_MODE=0)

# ---- RAISR RGBA16F output variants (Phase 4.5 bandwidth experiments) -----------------------------------------------------
# FP32 arithmetic; float16_t requires -enable-16bit-types (SM 6.2+); writes fp32->fp16 at store only.
raisr_add_shader(raisr_raw_rgba16f       CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)

# ---- RAISR RGBA8 output variant ------------------------------------------------------------------------------------------
raisr_add_shader(raisr_raw_rgba8         CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_OUTPUT_FMT=2)

# ---- Phase 7 coefficient storage variants (arithmetic stays FP32; only storage/decode differs) --------------------------------
# packed = StructuredBuffer<uint2> binary16 (RAISR_WEIGHT_STORAGE=1), cbv = FP32 root CBV b1 (RAISR_WEIGHT_STORAGE=2).
# Embedded FP32 (RAISR_WEIGHT_STORAGE=3) needs a single-hash model + a generated RAISREmbeddedWeights.hlsli, so it is compiled by
# tools/compile_phase7_variants.py against the matching model configuration, not here.
foreach(_ws IN ITEMS packed:1 cbv:2)
  string(REPLACE ":" ";" _p "${_ws}")
  list(GET _p 0 _wn)
  list(GET _p 1 _wv)
  raisr_add_shader(raisr_raw_${_wn}              CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_WEIGHT_STORAGE=${_wv})
  raisr_add_shader(raisr_fixed_hash_${_wn}       CSMain RAISR.hlsl -O3 -D RAISR_MODE=1 -D RAISR_WEIGHT_STORAGE=${_wv})
  raisr_add_shader(raisr_raw_${_wn}_rgba16f      CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_WEIGHT_STORAGE=${_wv} -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
  raisr_add_shader(raisr_raw_${_wn}_rgba8        CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_WEIGHT_STORAGE=${_wv} -D RAISR_OUTPUT_FMT=2)
endforeach()
raisr_add_shader(phase7_decode                   CSDecode Phase7Decode.hlsl -O3)

# ---- baseline shaders (RGBA32F reference) ---------------------------------------------------------------------------------
raisr_add_shader(baseline_nearest        CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=0)
raisr_add_shader(baseline_bilinear       CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=1)
raisr_add_shader(baseline_bicubic        CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=2)
raisr_add_shader(baseline_lanczos2       CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=3)

# ---- baseline RGBA16F and RGBA8 variants ---------------------------------------------------------------------------------
raisr_add_shader(baseline_nearest_rgba16f  CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=0 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
raisr_add_shader(baseline_bilinear_rgba16f CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=1 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
raisr_add_shader(baseline_bicubic_rgba16f  CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=2 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
raisr_add_shader(baseline_nearest_rgba8    CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=0 -D RAISR_OUTPUT_FMT=2)
raisr_add_shader(baseline_bilinear_rgba8   CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=1 -D RAISR_OUTPUT_FMT=2)
raisr_add_shader(baseline_bicubic_rgba8    CSMain baseline/Baseline.hlsl -O3 -D BASELINE_METHOD=2 -D RAISR_OUTPUT_FMT=2)

# ---- bandwidth diagnostic shaders (Phase 4.5) ---------------------------------------------------------------------------
raisr_add_shader(diag_write_only            CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=0)
raisr_add_shader(diag_read_replicate        CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=1)
raisr_add_shader(diag_write_only_rgba16f    CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=0 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
raisr_add_shader(diag_read_replicate_rgba16f CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=1 -D RAISR_OUTPUT_FMT=1 -enable-16bit-types)
raisr_add_shader(diag_write_only_rgba8      CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=0 -D RAISR_OUTPUT_FMT=2)
raisr_add_shader(diag_read_replicate_rgba8  CSMain Diagnostic.hlsl -O3 -D DIAGNOSTIC_METHOD=1 -D RAISR_OUTPUT_FMT=2)

# ---- Phase 5 sparse kernel variants -------------------------------------------------------------------------------------
# These use RAISR_SPARSE=1 and require RAISR_TAP_OFFSETS in the generated RAISRModelConfig.hlsli.
# The standard dense model config does NOT define RAISR_TAP_OFFSETS, so these variants are
# compile-tested only when a sparse model export is used (see §57 CI requirements).
# To enable: build with a sparse model dir, e.g.:
#   cmake -DRAISR_MODEL_DIR=models/phase5/d13_8x3x2 ...
#
# Dense 3x3 baseline (also dense, but different filter size from the reference 5x5):
# raisr_add_shader(raisr_dense_3x3       CSMain RAISR.hlsl -O3 -D RAISR_MODE=0)
# (3x3 models produce a different RAISRModelConfig.hlsli; built when RAISR_MODEL_DIR points to a 3x3 model.)
#
# Sparse D13 / K17 / N21 — compiled when RAISR_MODEL_DIR is a sparse export:
# raisr_add_shader(raisr_d13             CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_SPARSE=1)
# raisr_add_shader(raisr_k17             CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_SPARSE=1)
# raisr_add_shader(raisr_n21             CSMain RAISR.hlsl -O3 -D RAISR_MODE=0 -D RAISR_SPARSE=1)
#
# Uncomment and add to raisr_shaders target once sparse model exports are available.

# ---- probe kernels (Phase 3 debug, unchanged) ---------------------------------------------------------------------------
raisr_add_shader(raisr_probe_tensor      CSProbeTensor  RAISRProbe.hlsl -O3)
raisr_add_shader(raisr_probe_feature     CSProbeFeature RAISRProbe.hlsl -O3)

# ---- FSR1 shaders (Phase 10.6 benchmark) --------------------------------------------------------------------------------
# AMD FidelityFX FSR1 official HLSL — headers downloaded by cmake/FetchFsr1.cmake at configure time.
set(FSR1_HEADERS_DIR "")
include("${CMAKE_SOURCE_DIR}/cmake/FetchFsr1.cmake")
if(NOT FSR1_HEADERS_DIR)
  message(FATAL_ERROR "FSR1_HEADERS_DIR not set after FetchFsr1.cmake")
endif()

# Custom shader function that adds the FSR1 include path and header file dependencies.
function(raisr_add_fsr1_shader name entry source)
  set(_out "${RAISR_SHADER_OUT}/${name}.dxil")
  add_custom_command(
    OUTPUT "${_out}" "${RAISR_SHADER_OUT}/${name}.asm"
    COMMAND "${RAISR_DXC_EXE}" -T cs_6_2 -HV 2018 -E ${entry} ${ARGN}
            -I "${RAISR_SHADER_OUT}" -I "${CMAKE_SOURCE_DIR}/shaders" -I "${FSR1_HEADERS_DIR}"
            -Fo "${_out}" -Fc "${RAISR_SHADER_OUT}/${name}.asm" "${CMAKE_SOURCE_DIR}/shaders/${source}"
    DEPENDS ${RAISR_HLSL_FILES} "${RAISR_SHADER_OUT}/RAISRModelConfig.hlsli" "${_flags_file}"
            "${FSR1_HEADERS_DIR}/ffx_a.h" "${FSR1_HEADERS_DIR}/ffx_fsr1.h"
    COMMENT "DXC ${name} (${entry}) FSR1"
    VERBATIM)
  set_property(GLOBAL APPEND PROPERTY RAISR_SHADER_OUTPUTS "${_out}")
endfunction()

raisr_add_fsr1_shader(fsr1_easu CsEasu fsr1/Fsr1Easu.hlsl -O3)
raisr_add_fsr1_shader(fsr1_rcas CsRcas fsr1/Fsr1Rcas.hlsl -O3)
# Independent AMD reference entry points (Phase 10.6.1).
raisr_add_fsr1_shader(fsr1_ref_easu Main fsr1_reference/RefEasu.hlsl -O3)
raisr_add_fsr1_shader(fsr1_ref_rcas Main fsr1_reference/RefRcas.hlsl -O3)

get_property(_all GLOBAL PROPERTY RAISR_SHADER_OUTPUTS)
add_custom_target(raisr_shaders ALL DEPENDS ${_all})
