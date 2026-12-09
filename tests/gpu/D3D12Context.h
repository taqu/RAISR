// Minimal Direct3D 12 context for shader validation: adapter selection, device, compute queue, fence, root signature, helpers.
#pragma once
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <string>
#include <vector>

#include "raisr/TextureFormat.h"

namespace gpu {

using Microsoft::WRL::ComPtr;

struct AdapterInfo
{
    int index = -1;
    std::string name;
    uint32_t vendorId = 0, deviceId = 0;
    uint64_t dedicatedVideoMemory = 0, sharedSystemMemory = 0;
    std::string driverVersion;
    bool software = false;
    std::string maxShaderModel;
};

struct ContextOptions
{
    int adapterIndex = -1;           // --adapter-index (index into the DXGI enumeration order printed by --list-adapters)
    std::string adapterName;         // --adapter-name (substring match)
    bool warp = false;               // --warp: software rasteriser, functional validation only
    bool debugLayer = false;         // --debug-layer
};

enum class GpuStatus { Ok, SkippedNoGpu, SkippedUnsupportedShaderModel };
const char* ToString(GpuStatus s);

[[noreturn]] void ThrowHr(const char* what, HRESULT hr);
inline void Check(HRESULT hr, const char* what) { if (FAILED(hr)) ThrowHr(what, hr); }

class D3D12Context
{
public:
    static std::vector<AdapterInfo> EnumerateAdapters();

    GpuStatus Init(const ContextOptions& options, std::string& message);

    ID3D12Device* Device() const { return device_.Get(); }
    ID3D12CommandQueue* Queue() const { return queue_.Get(); }
    ID3D12RootSignature* RootSignature() const { return rootSignature_.Get(); }
    const AdapterInfo& Adapter() const { return adapter_; }
    uint64_t TimestampFrequency() const { return timestampFrequency_; }
    bool DebugLayerEnabled() const { return debugLayer_; }

    // Creates a resettable command list (closed). Reset it with the returned allocator pair, then ExecuteAndWait.
    ComPtr<ID3D12GraphicsCommandList> NewCommandList();
    ComPtr<ID3D12CommandAllocator> NewAllocator();
    void ExecuteAndWait(ID3D12GraphicsCommandList* list);

    ComPtr<ID3D12Resource> CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initial);
    ComPtr<ID3D12Resource> CreateTexture2D(uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initial);
    ComPtr<ID3D12PipelineState> CreateComputePipeline(const std::vector<uint8_t>& dxil);

    // Texture upload / readback honouring the D3D12 copy footprint (row pitch is 256-byte aligned, not tight).
    // `data` is tightly packed rows of `bytesPerPixel` * width. The caller records transitions.
    void RecordTextureUpload(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, ComPtr<ID3D12Resource>& uploadKeepAlive,
                             const void* data, uint32_t bytesPerPixel);
    ComPtr<ID3D12Resource> RecordTextureReadbackCopy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint);

    // Returns drained D3D12 debug-layer ERROR/CORRUPTION messages (empty when the layer is off).
    std::vector<std::string> DrainDebugErrors();

    // Format capability queries. Returns true when the given usage is supported.
    bool SupportsTextureSrv(raisr::TextureFormat fmt) const;   // Texture2D SRV (integer load)
    bool SupportsTextureUav(raisr::TextureFormat fmt) const;   // RWTexture2D UAV typed store
    bool SupportsTypedUavLoad(raisr::TextureFormat fmt) const; // typed UAV load (read-back via UAV)
    std::string FormatSupportReport() const;                   // human-readable summary for all Phase 4.5 formats

private:
    ComPtr<IDXGIFactory6> factory_;
    ComPtr<ID3D12Device> device_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<ID3D12Fence> fence_;
    ComPtr<ID3D12RootSignature> rootSignature_;
    ComPtr<ID3D12InfoQueue> infoQueue_;
    void* fenceEvent_ = nullptr;
    uint64_t fenceValue_ = 0;
    uint64_t timestampFrequency_ = 0;
    AdapterInfo adapter_;
    bool debugLayer_ = false;
};

// Root signature shared by the main shader and the probe kernels:
//   [0] root CBV b0   [1] table SRV t0..t2   [2] table UAV u0..u2
inline constexpr uint32_t kSrvCount = 3;
inline constexpr uint32_t kUavCount = 3;

}  // namespace gpu
