# Fix FSR1 HLSL Compilation Compatibility

The official AMD FidelityFX FSR 1 headers fail to compile because the current DXC compiler uses HLSL 2021, which does not allow vector-valued conditions in ternary operators.

## Required changes

- Compile all FSR1 shaders, including EASU and RCAS, with the explicit DXC option `-HV 2018`.
- Apply this option only to FSR1 shader compilation.
- Preserve the existing shader model, optimization flags, precision settings, and other required compiler options.
- Do not change the HLSL language version of the RAISR shaders.
- Resolve any conflicting `-HV` arguments in the FSR1 compilation commands.
- Apply the fix to the CMake source configuration, not the generated Visual Studio project files.
- Preserve the unmodified official AMD FSR1 headers and pinned upstream commit.
- Reconfigure and rebuild the shader compilation targets.
- Verify that both EASU and RCAS compile successfully.

After resolving the compilation errors, continue the Phase 10.6 GPU reference validation and benchmark.

Do not modify the FSR1 algorithm or introduce numerical changes merely to work around compiler compatibility issues.
