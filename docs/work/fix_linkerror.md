# Fix RaisrBenchmark Linker Errors

The `RaisrBenchmark` CMake target now exists and its C++ source compiles successfully. However, the Release build fails with LNK2019 and LNK1120 due to two unresolved external symbols:

- `gpu::AdapterJson(const gpu::AdapterInfo&, uint64_t)`
- `gpu::LoadEnvironment(gpu::Environment&, const std::filesystem::path&, const std::filesystem::path&)`

## Required changes

1. Locate the declarations and definitions of both functions.
2. Verify that the implementation files are included in the appropriate CMake library target.
3. Verify that `RaisrBenchmark` links all required libraries.
4. Check namespace, parameter types, const qualifiers, calling conventions, and conditional compilation.
5. If these functions are currently implemented in a GPU test executable's source file, extract them into a shared source file and include it in the existing D3D12 support library.
6. Reuse the existing D3D12 infrastructure. Do not duplicate implementations or introduce placeholder functions.
7. Resolve the MSVC C4819 warnings by using UTF-8 source files and the `/utf-8` compiler option on the affected targets.
8. Apply all fixes to the source CMake configuration rather than generated `.vcxproj` files.

## Build verification

Reconfigure the existing CMake build using its established configuration and execute:

`cmake --build build --config Release --target RaisrBenchmark`

Verify that:

- Both unresolved external symbols are resolved.
- `RaisrBenchmark.exe` is generated successfully.
- Existing GPU test targets still compile and link.
- Official FSR1 shader compilation remains functional.
- No existing GPU validation functionality is removed.

After the successful build, execute the benchmark smoke test and continue Phase 10.6 GPU validation.

Do not report the build as complete until the actual Release executable has been successfully linked.
