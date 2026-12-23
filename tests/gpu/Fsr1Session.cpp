#include "Fsr1Session.h"

#include <cmath>
#include <utility>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "GpuResources.h"

namespace gpu {

// ---------------------------------------------------------------------------
// FSR1 constant-setup (CPU side) — matches AMD ffx_fsr1.h FsrEasuCon / FsrRcasCon.
// We implement the constants manually to avoid including the AMD CPU headers
// in a general compile unit (they define conflicting macros).
// ---------------------------------------------------------------------------

static inline uint32_t F32bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void EasuCon(uint32_t con[16],
    uint32_t srcW, uint32_t srcH,
    uint32_t dstW, uint32_t dstH)
{
    float iw = float(srcW), ih = float(srcH);
    float ow = float(dstW), oh = float(dstH);

    // con0: UV scale + bias from output pixel centre to input UV
    con[0]  = F32bits(iw / ow);
    con[1]  = F32bits(ih / oh);
    con[2]  = F32bits(0.5f * iw / ow - 0.5f);
    con[3]  = F32bits(0.5f * ih / oh - 0.5f);

    // con1: per-texel UV delta (1/textureSize) with V-axis negation used by FsrEasuF
    con[4]  = F32bits( 1.0f / iw);
    con[5]  = F32bits( 1.0f / ih);
    con[6]  = F32bits( 1.0f / iw);
    con[7]  = F32bits(-1.0f / ih);

    // con2
    con[8]  = F32bits(-1.0f / iw);
    con[9]  = F32bits( 2.0f / ih);
    con[10] = F32bits( 1.0f / iw);
    con[11] = F32bits( 2.0f / ih);

    // con3
    con[12] = 0;
    con[13] = F32bits(4.0f / ih);
    con[14] = 0;
    con[15] = 0;
}

static void RcasCon(uint32_t con[4], float sharpness)
{
    // sharpness in [0,2]: 0=max sharpening, 2=none.  AMD: con[0] = asuint(exp2(-sharpness)).
    con[0] = F32bits(std::pow(2.0f, -sharpness));
    con[1] = 0;
    con[2] = 0;
    con[3] = 0;
}

// ---------------------------------------------------------------------------
// Root signature
// ---------------------------------------------------------------------------

ComPtr<ID3D12RootSignature> Fsr1Session::CreateFsr1RootSignature()
{
    D3D12_DESCRIPTOR_RANGE srv = {};
    srv.RangeType                         = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srv.NumDescriptors                    = 1;
    srv.BaseShaderRegister                = 0;
    srv.RegisterSpace                     = 0;
    srv.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_DESCRIPTOR_RANGE uav = {};
    uav.RangeType                         = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav.NumDescriptors                    = 1;
    uav.BaseShaderRegister                = 0;
    uav.RegisterSpace                     = 0;
    uav.OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;

    D3D12_ROOT_PARAMETER params[3] = {};
    params[0].ParameterType             = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace  = 0;
    params[0].ShaderVisibility          = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType                       = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges   = &srv;
    params[1].ShaderVisibility                    = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType                       = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges   = &uav;
    params[2].ShaderVisibility                    = D3D12_SHADER_VISIBILITY_ALL;

    // Static LinearClamp sampler s0 for EASU GatherRed/GatherGreen/GatherBlue
    D3D12_STATIC_SAMPLER_DESC samp = {};
    samp.Filter           = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    samp.AddressU         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressV         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.AddressW         = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    samp.MipLODBias       = 0.0f;
    samp.MaxAnisotropy    = 1;
    samp.ComparisonFunc   = D3D12_COMPARISON_FUNC_NEVER;
    samp.BorderColor      = D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK;
    samp.MinLOD           = 0.0f;
    samp.MaxLOD           = 0.0f;
    samp.ShaderRegister   = 0;
    samp.RegisterSpace    = 0;
    samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters     = 3;
    rsd.pParameters       = params;
    rsd.NumStaticSamplers = 1;
    rsd.pStaticSamplers   = &samp;
    rsd.Flags             = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ComPtr<ID3DBlob> blob, err;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err);
    if (FAILED(hr))
        throw std::runtime_error(std::string("FSR1 root signature failed: ") +
            (err ? static_cast<const char*>(err->GetBufferPointer()) : "?"));

    ComPtr<ID3D12RootSignature> sig;
    Check(ctx_.Device()->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
        IID_PPV_ARGS(&sig)), "CreateFsr1RootSignature");
    return sig;
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

static ComPtr<ID3D12PipelineState> CreateFsrPso(
    D3D12Context& ctx, ID3D12RootSignature* root, const std::vector<uint8_t>& code,
    const char* stage)
{
    if (code.empty()) throw std::runtime_error(std::string(stage) + ": empty DXIL");
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc = {};
    desc.pRootSignature = root;
    desc.CS = {code.data(), code.size()};
    ComPtr<ID3D12PipelineState> pso;
    Check(ctx.Device()->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)), stage);
    return pso;
}

static constexpr UINT kRcasOffset = D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT;

static void TransitionEasu(ID3D12GraphicsCommandList* list, ID3D12Resource* tex,
                           D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier = {};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = tex;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &barrier);
}

Fsr1Session::Fsr1Session(D3D12Context& ctx, Fsr1Config cfg)
    : ctx_(ctx), cfg_(std::move(cfg))
{
    rootSig_  = CreateFsr1RootSignature();
    easuPso_ = CreateFsrPso(ctx_, rootSig_.Get(), cfg_.easuDxil,
                            "FSR1 EASU CreateComputePipelineState");
    // Create RCAS only on paths that execute it.

    // Descriptor heap (CBV_SRV_UAV)
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type           = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = kDescCount;
    hd.Flags          = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    Check(ctx_.Device()->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)), "CreateFsr1DescriptorHeap");
    descriptorSize_ = ctx_.Device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    alloc_ = ctx_.NewAllocator();
    list_  = ctx_.NewCommandList();

    // Separate aligned regions for the two passes in one upload allocation.
    cb_ = ctx_.CreateBuffer(2 * kRcasOffset, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
}

// ---------------------------------------------------------------------------
// SetInput
// ---------------------------------------------------------------------------

void Fsr1Session::SetInput(uint32_t width, uint32_t height, const std::vector<float>& rgb)
{
    if (rgb.size() != static_cast<size_t>(width) * height * 3)
        throw std::runtime_error("Fsr1Session::SetInput: rgb size mismatch");

    width_ = width; height_ = height;

    // Convert RGB to RGBA32F for upload
    std::vector<float> rgba(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i)
    {
        rgba[4 * i + 0] = rgb[3 * i + 0];
        rgba[4 * i + 1] = rgb[3 * i + 1];
        rgba[4 * i + 2] = rgb[3 * i + 2];
        rgba[4 * i + 3] = 1.0f;
    }

    input_   = ctx_.CreateTexture2D(width,     height,      DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE,              D3D12_RESOURCE_STATE_COPY_DEST);
    easuOut_ = ctx_.CreateTexture2D(width * 2, height * 2,  DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    rcasOut_ = ctx_.CreateTexture2D(width * 2, height * 2,  DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // Upload input texture
    Check(alloc_->Reset(), "alloc Reset");
    Check(list_->Reset(alloc_.Get(), nullptr), "list Reset");

    ctx_.RecordTextureUpload(list_.Get(), input_.Get(), uploadKeepAlive_, rgba.data(), 16);

    D3D12_RESOURCE_BARRIER bar = {};
    bar.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    bar.Transition.pResource   = input_.Get();
    bar.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    bar.Transition.StateAfter  = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    bar.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list_->ResourceBarrier(1, &bar);

    Check(list_->Close(), "list Close");
    ctx_.ExecuteAndWait(list_.Get());

    WriteDescriptors();
    SetEasuConstants();
    SetRcasConstants();
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

void Fsr1Session::WriteDescriptors()
{
    auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
    auto Slot = [&](uint32_t i) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        return {cpu.ptr + static_cast<SIZE_T>(i) * descriptorSize_};
    };

    // [0] EASU input SRV
    D3D12_SHADER_RESOURCE_VIEW_DESC srvd = {};
    srvd.Format                        = DXGI_FORMAT_R32G32B32A32_FLOAT;
    srvd.ViewDimension                 = D3D12_SRV_DIMENSION_TEXTURE2D;
    srvd.Shader4ComponentMapping       = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvd.Texture2D.MipLevels           = 1;
    ctx_.Device()->CreateShaderResourceView(input_.Get(), &srvd, Slot(kDescEasuSrv));

    // [1] EASU output UAV
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavd = {};
    uavd.Format             = DXGI_FORMAT_R32G32B32A32_FLOAT;
    uavd.ViewDimension      = D3D12_UAV_DIMENSION_TEXTURE2D;
    ctx_.Device()->CreateUnorderedAccessView(easuOut_.Get(), nullptr, &uavd, Slot(kDescEasuUav));

    // [2] RCAS input SRV (reads from EASU output)
    ctx_.Device()->CreateShaderResourceView(easuOut_.Get(), &srvd, Slot(kDescRcasSrv));

    // [3] RCAS output UAV
    ctx_.Device()->CreateUnorderedAccessView(rcasOut_.Get(), nullptr, &uavd, Slot(kDescRcasUav));
}

// ---------------------------------------------------------------------------
// Constant buffer uploads
// ---------------------------------------------------------------------------

void Fsr1Session::SetEasuConstants()
{
    uint32_t con[16];
    EasuCon(con, width_, height_, width_ * 2, height_ * 2);
    void* ptr = nullptr;
    D3D12_RANGE r = {0, 0};
    Check(cb_->Map(0, &r, &ptr), "CB Map EASU");
    std::memcpy(ptr, con, sizeof(con));
    cb_->Unmap(0, nullptr);
}

void Fsr1Session::SetRcasConstants()
{
    uint32_t con[4];
    RcasCon(con, cfg_.sharpness);
    void* ptr = nullptr;
    D3D12_RANGE r = {0, 0};
    Check(cb_->Map(0, &r, &ptr), "CB Map RCAS");
    std::memcpy(static_cast<uint8_t*>(ptr) + kRcasOffset, con, sizeof(con));
    cb_->Unmap(0, nullptr);
}

// ---------------------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------------------

static uint32_t Groups8(uint32_t dim) { return (dim + 7) / 8; }

static std::vector<float> ReadbackRgba32f(D3D12Context& ctx,
    ID3D12Resource* tex, uint32_t w, uint32_t h)
{
    ComPtr<ID3D12GraphicsCommandList> cl = ctx.NewCommandList();
    ComPtr<ID3D12CommandAllocator>    ca = ctx.NewAllocator();
    Check(ca->Reset(), "rb Reset");
    Check(cl->Reset(ca.Get(), nullptr), "rb cl Reset");

    // Outputs live in UNORDERED_ACCESS between operations: transition for the copy, then restore.
    TransitionEasu(cl.Get(), tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
    ComPtr<ID3D12Resource> rb = ctx.RecordTextureReadbackCopy(cl.Get(), tex, fp);
    TransitionEasu(cl.Get(), tex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    Check(cl->Close(), "rb cl Close");
    ctx.ExecuteAndWait(cl.Get());

    std::vector<uint8_t> raw = MapReadbackTexture(rb.Get(), fp, w, h, 16);
    std::vector<float> out(static_cast<size_t>(w) * h * 4);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

// ---------------------------------------------------------------------------
// Operation: the same recording is used by validation and timing
// ---------------------------------------------------------------------------

void Fsr1Session::EnsureRcasPso()
{
    if (!rcasPso_)
        rcasPso_ = CreateFsrPso(ctx_, rootSig_.Get(), cfg_.rcasDxil, "FSR1 RCAS CreateComputePipelineState");
}

void Fsr1Session::BindPass(ID3D12GraphicsCommandList* list, bool rcas)
{
    auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
    list->SetPipelineState(rcas ? rcasPso_.Get() : easuPso_.Get());
    list->SetComputeRootConstantBufferView(0, cb_->GetGPUVirtualAddress() + (rcas ? kRcasOffset : 0));
    list->SetComputeRootDescriptorTable(1, {gpu.ptr + (rcas ? kDescRcasSrv : kDescEasuSrv) * descriptorSize_});
    list->SetComputeRootDescriptorTable(2, {gpu.ptr + (rcas ? kDescRcasUav : kDescEasuUav) * descriptorSize_});
}

static void UavBarrierOn(ID3D12GraphicsCommandList* list, ID3D12Resource* tex)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = tex;
    list->ResourceBarrier(1, &b);
}

GpuOperation Fsr1Session::Operation(bool withRcas)
{
    if (!input_) throw std::runtime_error("Fsr1Session::Operation: SetInput first");
    if (withRcas) EnsureRcasPso();
    GpuOperation op;
    op.bind = [this](ID3D12GraphicsCommandList* list) {
        list->SetDescriptorHeaps(1, heap_.GetAddressOf());
        list->SetComputeRootSignature(rootSig_.Get());
        BindPass(list, false);
    };
    op.record = [this, withRcas](ID3D12GraphicsCommandList* list) {
        list->Dispatch(Groups8(width_ * 2), Groups8(height_ * 2), 1);
        if (!withRcas) return;
        // RCAS reads the EASU output as an SRV.
        TransitionEasu(list, easuOut_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        BindPass(list, true);
        list->Dispatch(Groups8(width_ * 2), Groups8(height_ * 2), 1);
    };
    op.after = [this, withRcas](ID3D12GraphicsCommandList* list) {
        if (withRcas)
        {
            TransitionEasu(list, easuOut_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            UavBarrierOn(list, rcasOut_.Get());
        }
        else UavBarrierOn(list, easuOut_.Get());
    };
    return op;
}

// ---------------------------------------------------------------------------
// Dispatch (single shot + readback)
// ---------------------------------------------------------------------------

DispatchOutput Fsr1Session::RunOnce(bool withRcas)
{
    const GpuOperation op = Operation(withRcas);
    Check(alloc_->Reset(), "alloc Reset");
    Check(list_->Reset(alloc_.Get(), nullptr), "list Reset");
    op.bind(list_.Get());
    op.record(list_.Get());
    op.after(list_.Get());
    Check(list_->Close(), "list Close");
    ctx_.ExecuteAndWait(list_.Get());

    DispatchOutput out;
    out.outputWidth  = width_ * 2;
    out.outputHeight = height_ * 2;
    out.rgba = ReadbackRgba32f(ctx_, (withRcas ? rcasOut_ : easuOut_).Get(), width_ * 2, height_ * 2);
    out.debugLayerErrors = ctx_.DrainDebugErrors();
    return out;
}

DispatchOutput Fsr1Session::DispatchEasu()     { return RunOnce(false); }
DispatchOutput Fsr1Session::DispatchEasuRcas() { return RunOnce(true); }

DispatchOutput Fsr1Session::DispatchRcasOnly(const std::vector<float>& hrRgb)
{
    const uint32_t w = width_ * 2, h = height_ * 2;
    if (hrRgb.size() != static_cast<size_t>(w) * h * 3) throw std::runtime_error("DispatchRcasOnly: HR image size mismatch");
    EnsureRcasPso();
    std::vector<float> rgba(static_cast<size_t>(w) * h * 4, 1.0f);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
        for (int c = 0; c < 3; ++c) rgba[4 * i + c] = hrRgb[3 * i + c];

    Check(alloc_->Reset(), "alloc Reset");
    Check(list_->Reset(alloc_.Get(), nullptr), "list Reset");
    ComPtr<ID3D12Resource> upload;
    TransitionEasu(list_.Get(), easuOut_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
    ctx_.RecordTextureUpload(list_.Get(), easuOut_.Get(), upload, rgba.data(), 16);
    TransitionEasu(list_.Get(), easuOut_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list_->SetDescriptorHeaps(1, heap_.GetAddressOf());
    list_->SetComputeRootSignature(rootSig_.Get());
    BindPass(list_.Get(), true);
    list_->Dispatch(Groups8(w), Groups8(h), 1);
    TransitionEasu(list_.Get(), easuOut_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Check(list_->Close(), "list Close");
    ctx_.ExecuteAndWait(list_.Get());

    DispatchOutput out;
    out.outputWidth = w;
    out.outputHeight = h;
    out.rgba = ReadbackRgba32f(ctx_, rcasOut_.Get(), w, h);
    out.debugLayerErrors = ctx_.DrainDebugErrors();
    return out;
}

}  // namespace gpu
