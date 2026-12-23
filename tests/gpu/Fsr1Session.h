// Fsr1Session.h — D3D12 session for AMD FSR1 EASU and RCAS.
// Uses its own root signature (CBV b0, SRV t0, UAV u0, static LinearClamp sampler s0).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "D3D12Context.h"
#include "GpuResources.h"

namespace gpu {

struct Fsr1Config
{
    std::vector<uint8_t> easuDxil;   // compiled fsr1_easu.dxil
    std::vector<uint8_t> rcasDxil;   // compiled fsr1_rcas.dxil
    float sharpness = 0.3f;          // RCAS sharpness in [0,2]: 0=max, 2=none
};

class Fsr1Session
{
public:
    Fsr1Session(D3D12Context& ctx, Fsr1Config cfg);

    // Upload LR input (HxWx3 float32 RGB). Allocates 2× output textures.
    void SetInput(uint32_t width, uint32_t height, const std::vector<float>& rgb);

    // Run EASU only: returns RGBA32F HR output (2×W, 2×H, 4).
    DispatchOutput DispatchEasu();

    // Run EASU then RCAS: returns sharpened RGBA32F HR output.
    DispatchOutput DispatchEasuRcas();

    // Validation only: replace the EASU intermediate with the given HR RGB image and run RCAS alone on it.
    DispatchOutput DispatchRcasOnly(const std::vector<float>& hrRgb);

    // Timed operation (see TimingHarness.h); EASU only, or EASU + transition + RCAS. Valid while the session lives.
    GpuOperation Operation(bool withRcas);

    uint32_t InputWidth()  const { return width_; }
    uint32_t InputHeight() const { return height_; }
    uint32_t OutputWidth() const { return width_ * 2; }
    uint32_t OutputHeight()const { return height_ * 2; }

private:
    ComPtr<ID3D12RootSignature> CreateFsr1RootSignature();
    void WriteDescriptors();
    void SetEasuConstants();
    void SetRcasConstants();
    void EnsureRcasPso();
    void BindPass(ID3D12GraphicsCommandList* list, bool rcas);
    DispatchOutput RunOnce(bool withRcas);

    D3D12Context& ctx_;
    Fsr1Config cfg_;

    ComPtr<ID3D12RootSignature> rootSig_;
    ComPtr<ID3D12PipelineState> easuPso_, rcasPso_;
    ComPtr<ID3D12DescriptorHeap> heap_;
    ComPtr<ID3D12CommandAllocator> alloc_;
    ComPtr<ID3D12GraphicsCommandList> list_;

    // Resources
    ComPtr<ID3D12Resource> cb_;              // 64-byte constant buffer (EASU 4×uint4 or RCAS 1×uint4)
    ComPtr<ID3D12Resource> input_;           // LR input  (W×H  RGBA32F)
    ComPtr<ID3D12Resource> easuOut_;         // HR EASU output (2W×2H RGBA32F)
    ComPtr<ID3D12Resource> rcasOut_;         // HR RCAS output (2W×2H RGBA32F)
    ComPtr<ID3D12Resource> uploadKeepAlive_; // upload buffer for input texture

    uint32_t width_ = 0, height_ = 0;
    uint32_t descriptorSize_ = 0;

    // Heap layout: [0]=EASU input SRV, [1]=EASU output UAV, [2]=RCAS input SRV, [3]=RCAS output UAV
    static constexpr uint32_t kDescEasuSrv  = 0;
    static constexpr uint32_t kDescEasuUav  = 1;
    static constexpr uint32_t kDescRcasSrv  = 2;
    static constexpr uint32_t kDescRcasUav  = 3;
    static constexpr uint32_t kDescCount    = 4;
};

}  // namespace gpu
