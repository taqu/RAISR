# FetchFsr1.cmake — downloads ffx_a.h + ffx_fsr1.h from AMD's archived FidelityFX-FSR repo.
# Sets FSR1_HEADERS_DIR after a successful download or local override.
# Cached after first configure; subsequent configures use the on-disk copy.
#
# Offline / corporate-network use:
#   cmake -DRAISR_FSR1_HEADERS_DIR=<dir_containing_ffx_a.h_and_ffx_fsr1.h> ...

set(RAISR_FSR1_HEADERS_DIR "" CACHE PATH
    "Local directory with ffx_a.h + ffx_fsr1.h (empty = download from GitHub)")

if(RAISR_FSR1_HEADERS_DIR)
  foreach(_f ffx_a.h ffx_fsr1.h)
    if(NOT EXISTS "${RAISR_FSR1_HEADERS_DIR}/${_f}")
      message(FATAL_ERROR
        "RAISR_FSR1_HEADERS_DIR=${RAISR_FSR1_HEADERS_DIR}: ${_f} not found.\n"
        "Download from: https://github.com/GPUOpen-Effects/FidelityFX-FSR/tree/master/ffx-fsr")
    endif()
  endforeach()
  set(FSR1_HEADERS_DIR "${RAISR_FSR1_HEADERS_DIR}")
  message(STATUS "RAISR: FSR1 headers from local path: ${RAISR_FSR1_HEADERS_DIR}")
  return()
endif()

set(_dest "${CMAKE_BINARY_DIR}/third_party/fsr1")

if(EXISTS "${_dest}/ffx_a.h" AND EXISTS "${_dest}/ffx_fsr1.h")
  set(FSR1_HEADERS_DIR "${_dest}")
  message(STATUS "RAISR: FSR1 headers cached at ${_dest}")
  return()
endif()

file(MAKE_DIRECTORY "${_dest}")

# Pinned upstream revision (FidelityFX FSR v1.0.2); header SHA-256 values are recorded in each Phase 10.6.1 manifest.
set(_ref "a21ffb8f6c13233ba336352bdff293894c706575")
set(_base "https://raw.githubusercontent.com/GPUOpen-Effects/FidelityFX-FSR/${_ref}/ffx-fsr")

message(STATUS "RAISR: Downloading AMD FidelityFX FSR1 headers (commit: ${_ref})...")
message(STATUS "RAISR:   ${_base}/ffx_a.h")
message(STATUS "RAISR:   ${_base}/ffx_fsr1.h")
message(STATUS "RAISR: (Offline? -DRAISR_FSR1_HEADERS_DIR=<path>)")

foreach(_f ffx_a.h ffx_fsr1.h)
  file(DOWNLOAD "${_base}/${_f}" "${_dest}/${_f}"
    STATUS     _status
    LOG        _log
    TLS_VERIFY ON)
  list(GET _status 0 _code)
  if(_code)
    file(REMOVE "${_dest}/${_f}")
    message(FATAL_ERROR
      "Failed to download ${_f} from AMD GitHub (error code ${_code}).\n"
      "Log: ${_log}\n\n"
      "Solutions:\n"
      "  1. Ensure network access and re-run cmake.\n"
      "  2. Download manually from:\n"
      "       https://github.com/GPUOpen-Effects/FidelityFX-FSR/tree/master/ffx-fsr\n"
      "     then pass: -DRAISR_FSR1_HEADERS_DIR=<directory>")
  endif()
  message(STATUS "RAISR:   OK ${_f}")
endforeach()

set(FSR1_HEADERS_DIR "${_dest}")
message(STATUS "RAISR: FSR1 headers ready at ${_dest}")
