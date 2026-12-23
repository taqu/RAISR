// RAISR validation session: owns the pipeline, descriptor heap, coefficient buffer and the image-sized resources.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "D3D12Context.h"
#include "TimingHarness.h"
#include "raisr/TextureFormat.h"

namespace gpu {

// Shader build flags (must match the DXIL that is loaded): bit0 fixed-hash (needs hash map), bit1 debug outputs.
inline constexpr uint32_t kModeRaw = 0, kModeFixedHash = 1, kModeDebug = 2, kModeFixedHashDebug = 3;

DXGI_FORMAT ToDxgi(raisr::TextureFormat fmt);

// Coefficient storage (Phase 7). Must match the DXIL's RAISR_WEIGHT_STORAGE.  Embedded (3) has no resource and is not a session option.
enum class WeightStorage { Fp32Structured = 0, PackedFp16 = 1, Fp32Cbv = 2 };
const char* ToString(WeightStorage s);
WeightStorage ParseWeightStorage(const std::string& s);   // "fp32" | "packed" | "cbv"; throws on anything else
uint16_t FloatToHalfBits(float f);                         // IEEE binary16, round-to-nearest-even (exact; subnormals preserved)
// Little-endian uint2-per-float4 payload: x = p0 | p1 << 16, y = p2 | p3 << 16 (8 bytes per element).
std::vector<uint8_t> PackWeightsFp16(const std::vector<float>& weights);

struct SessionConfig
{
    WeightStorage weightStorage = WeightStorage::Fp32Structured;
    uint32_t mode = kModeRaw;
    std::vector<uint8_t> dxil;
    uint32_t hashCount = 0;
    uint32_t taps = 0;
    uint32_t angleBins = 0, strengthBins = 0, coherenceBins = 0;   // for hash-map range validation
    raisr::TextureFormat inputFormat  = raisr::TextureFormat::Rgba32F;
    raisr::TextureFormat outputFormat = raisr::TextureFormat::Rgba32F;
    std::string sessionName;   // optional D3D12 resource name prefix (e.g. "RAISR", "Benchmark.WriteOnly")
};

struct DispatchOutput
{
    uint32_t outputWidth = 0, outputHeight = 0;
    std::vector<float> rgba;             // tightly packed (2H, 2W, 4), always FP32 regardless of output format
    std::vector<float> debugFloat;       // H*W*kDebugFloatStride (debug modes)
    std::vector<uint32_t> debugUint;     // H*W*kDebugUintStride  (debug modes)
    double gpuMs = 0.0;                  // dispatch only (timestamps around Dispatch)
    raisr::TextureFormat outputFormat = raisr::TextureFormat::Rgba32F;  // format used for output texture
    std::vector<std::string> debugLayerErrors;
};

class RaisrSession
{
public:
    RaisrSession(D3D12Context& ctx, SessionConfig cfg);

    // Uploads the FP32 coefficient table: StructuredBuffer<float4>, stride 16, hashCount*taps elements.
    void SetWeights(const std::vector<float>& weights);
    // (Re)creates the image-sized resources and uploads the RGB input (float32, w*h*3) as R32G32B32A32_FLOAT (alpha = 1) and,
    // for fixed-hash modes, the hash map as R32_UINT. Throws if a hash value is >= hashCount.
    void SetInput(uint32_t width, uint32_t height, const std::vector<float>& rgb, const std::vector<uint32_t>* hashMap);

    DispatchOutput Dispatch();                                    // one dispatch + full readback (state is restored: repeatable)
    GpuOperation Operation();                                     // timed operation (see TimingHarness.h); valid while the session lives
    std::vector<double> Benchmark(uint32_t warmup, uint32_t iterations);   // per-dispatch GPU ms, no readback inside the loop

    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    uint64_t WeightBytes() const { return weightBytes_; }           // bytes of coefficient data actually uploaded (before CBV alignment)
    uint64_t WeightAllocationBytes() const { return weightAllocBytes_; }
    const std::vector<uint8_t>& PackedPayload() const { return packedPayload_; }   // PackedFp16 only: the exact bytes uploaded

private:
    void WriteDescriptors();
    void RecordDispatch(ID3D12GraphicsCommandList* list);

    D3D12Context& ctx_;
    SessionConfig cfg_;
    ComPtr<ID3D12PipelineState> pso_;
    ComPtr<ID3D12DescriptorHeap> heap_;
    ComPtr<ID3D12CommandAllocator> allocator_;
    ComPtr<ID3D12GraphicsCommandList> list_;
    ComPtr<ID3D12Resource> constants_, weights_, input_, hash_, output_, dbgFloat_, dbgUint_;
    ComPtr<ID3D12Resource> keepAlive_[3];
    uint32_t width_ = 0, height_ = 0;
    uint32_t descriptorSize_ = 0;
    uint64_t weightBytes_ = 0, weightAllocBytes_ = 0;
    std::vector<uint8_t> packedPayload_;
};

// Phase 7 decode probe (shaders/Phase7Decode.hlsl): `elements` uint2 words in, 4 uints (asuint(f16tof32(half))) per element out.
std::vector<uint32_t> RunDecodeProbe(D3D12Context& ctx, const std::vector<uint8_t>& dxil, const std::vector<uint32_t>& packedWords, uint32_t elements);

// Probe kernels (RAISRProbe.hlsl): inputs N x float3, outputs N*8 floats and N*4 uints.
struct ProbeOutput
{
    std::vector<float> floats;
    std::vector<uint32_t> uints;
};
ProbeOutput RunProbe(D3D12Context& ctx, const std::vector<uint8_t>& dxil, const std::vector<float>& xyz, uint32_t count);

// Readback helpers (GpuReadback.cpp)
std::vector<uint8_t> MapReadbackTexture(ID3D12Resource* readback, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, uint32_t width, uint32_t height, uint32_t bytesPerPixel);
std::vector<uint8_t> MapReadbackBuffer(ID3D12Resource* readback, uint64_t bytes);

}  // namespace gpu
