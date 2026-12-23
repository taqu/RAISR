#include "D3D12Context.h"

#include <windows.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace gpu {

const char* ToString(GpuStatus s)
{
    switch (s)
    {
    case GpuStatus::Ok: return "OK";
    case GpuStatus::SkippedNoGpu: return "SKIPPED_NO_GPU";
    case GpuStatus::SkippedUnsupportedShaderModel: return "SKIPPED_UNSUPPORTED_SHADER_MODEL";
    }
    return "UNKNOWN";
}

void ThrowHr(const char* what, HRESULT hr)
{
    std::ostringstream ss;
    ss << what << " failed (HRESULT 0x" << std::hex << static_cast<unsigned long>(hr) << ")";
    throw std::runtime_error(ss.str());
}

namespace {

std::string Narrow(const wchar_t* w)
{
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

std::string HighestShaderModel(ID3D12Device* device)
{
    static const D3D_SHADER_MODEL models[] = {(D3D_SHADER_MODEL)0x68, (D3D_SHADER_MODEL)0x67, D3D_SHADER_MODEL_6_6, D3D_SHADER_MODEL_6_5,
                                              D3D_SHADER_MODEL_6_4, D3D_SHADER_MODEL_6_3, D3D_SHADER_MODEL_6_2, D3D_SHADER_MODEL_6_1, D3D_SHADER_MODEL_6_0};
    for (D3D_SHADER_MODEL m : models)
    {
        D3D12_FEATURE_DATA_SHADER_MODEL sm = {m};
        if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))))
            return std::to_string((sm.HighestShaderModel >> 4) & 0xF) + "." + std::to_string(sm.HighestShaderModel & 0xF);
    }
    return "<6.0";
}

bool ShaderModelAtLeast62(const std::string& s) { return s != "<6.0" && s >= "6.2"; }

AdapterInfo Describe(IDXGIAdapter1* a, int index)
{
    DXGI_ADAPTER_DESC1 d;
    a->GetDesc1(&d);
    AdapterInfo info;
    info.index = index;
    info.name = Narrow(d.Description);
    info.vendorId = d.VendorId;
    info.deviceId = d.DeviceId;
    info.dedicatedVideoMemory = d.DedicatedVideoMemory;
    info.sharedSystemMemory = d.SharedSystemMemory;
    info.software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
    LARGE_INTEGER umd;
    if (SUCCEEDED(a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
    {
        std::ostringstream ss;
        ss << HIWORD(umd.HighPart) << "." << LOWORD(umd.HighPart) << "." << HIWORD(umd.LowPart) << "." << LOWORD(umd.LowPart);
        info.driverVersion = ss.str();
    }
    ComPtr<ID3D12Device> dev;
    if (SUCCEEDED(D3D12CreateDevice(a, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)))) info.maxShaderModel = HighestShaderModel(dev.Get());
    else info.maxShaderModel = "<no D3D12 device>";
    return info;
}

}  // namespace

std::vector<AdapterInfo> D3D12Context::EnumerateAdapters()
{
    std::vector<AdapterInfo> out;
    ComPtr<IDXGIFactory6> f;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&f)))) return out;
    for (UINT i = 0;; ++i)
    {
        ComPtr<IDXGIAdapter1> a;
        if (f->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == DXGI_ERROR_NOT_FOUND) break;
        out.push_back(Describe(a.Get(), static_cast<int>(i)));
    }
    return out;
}

GpuStatus D3D12Context::Init(const ContextOptions& opt, std::string& message)
{
    debugLayer_ = false;
    UINT factoryFlags = 0;
    if (opt.debugLayer)
    {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) { dbg->EnableDebugLayer(); factoryFlags |= DXGI_CREATE_FACTORY_DEBUG; debugLayer_ = true; }
        else message += "[debug layer requested but unavailable (install Graphics Tools)] ";
    }
    if (FAILED(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&factory_)))) { message += "DXGI factory creation failed"; return GpuStatus::SkippedNoGpu; }

    ComPtr<IDXGIAdapter1> chosen;
    int chosenIndex = -1;
    if (opt.warp)
    {
        if (FAILED(factory_->EnumWarpAdapter(IID_PPV_ARGS(&chosen)))) { message += "WARP adapter unavailable"; return GpuStatus::SkippedNoGpu; }
    }
    else
    {
        bool sawHardware = false;
        for (UINT i = 0;; ++i)
        {
            ComPtr<IDXGIAdapter1> a;
            if (factory_->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&a)) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 d;
            a->GetDesc1(&d);
            if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            if (opt.adapterIndex >= 0 && static_cast<int>(i) != opt.adapterIndex) continue;
            if (!opt.adapterName.empty() && Narrow(d.Description).find(opt.adapterName) == std::string::npos) continue;
            sawHardware = true;
            if (FAILED(D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr))) continue;
            chosen = a;
            chosenIndex = static_cast<int>(i);
            break;
        }
        if (!chosen) { message += sawHardware ? "no adapter supports Direct3D 12" : "no matching hardware adapter"; return GpuStatus::SkippedNoGpu; }
    }

    adapter_ = Describe(chosen.Get(), chosenIndex);
    Check(D3D12CreateDevice(chosen.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device_)), "D3D12CreateDevice");
    if (!ShaderModelAtLeast62(adapter_.maxShaderModel))
    {
        message += "adapter '" + adapter_.name + "' supports shader model " + adapter_.maxShaderModel + " (< 6.2)";
        return GpuStatus::SkippedUnsupportedShaderModel;
    }
    if (debugLayer_) device_.As(&infoQueue_);

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    Check(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)), "CreateCommandQueue");
    queue_->SetName(L"RAISR Compute Queue");   // PIX event export selects a queue by name
    Check(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Check(queue_->GetTimestampFrequency(&timestampFrequency_), "GetTimestampFrequency");

    D3D12_DESCRIPTOR_RANGE srv = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvCount, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE uav = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kUavCount, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_ROOT_PARAMETER params[4] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor = {0, 0};
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    // [3] root CBV b1: Phase 7 FP32 constant-buffer coefficients (RAISR_WEIGHT_STORAGE=2). Always bound (to the parameter buffer when unused).
    params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[3].Descriptor = {1, 0};
    params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = {1, &srv};
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable = {1, &uav};
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {4, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3DBlob> blob, err;
    HRESULT hr = D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err);
    if (FAILED(hr)) throw std::runtime_error(std::string("root signature serialization failed: ") + (err ? static_cast<const char*>(err->GetBufferPointer()) : ""));
    Check(device_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rootSignature_)), "CreateRootSignature");
    return GpuStatus::Ok;
}

ComPtr<ID3D12CommandAllocator> D3D12Context::NewAllocator()
{
    ComPtr<ID3D12CommandAllocator> a;
    Check(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a)), "CreateCommandAllocator");
    return a;
}

ComPtr<ID3D12GraphicsCommandList> D3D12Context::NewCommandList()
{
    ComPtr<ID3D12CommandAllocator> a = NewAllocator();
    ComPtr<ID3D12GraphicsCommandList> l;
    Check(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, a.Get(), nullptr, IID_PPV_ARGS(&l)), "CreateCommandList");
    l->Close();
    return l;
}

void D3D12Context::ExecuteAndWait(ID3D12GraphicsCommandList* list)
{
    ID3D12CommandList* lists[] = {list};
    queue_->ExecuteCommandLists(1, lists);
    const uint64_t v = ++fenceValue_;
    Check(queue_->Signal(fence_.Get(), v), "Signal");
    if (fence_->GetCompletedValue() < v)
    {
        Check(fence_->SetEventOnCompletion(v, static_cast<HANDLE>(fenceEvent_)), "SetEventOnCompletion");
        WaitForSingleObject(static_cast<HANDLE>(fenceEvent_), INFINITE);
    }
    HRESULT removed = device_->GetDeviceRemovedReason();
    if (FAILED(removed)) ThrowHr("GPU execution (device removed)", removed);
}

ComPtr<ID3D12Resource> D3D12Context::CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initial)
{
    D3D12_HEAP_PROPERTIES hp = {heap, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(size, 4);
    rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc = {1, 0};
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    if (heap == D3D12_HEAP_TYPE_UPLOAD) initial = D3D12_RESOURCE_STATE_GENERIC_READ;
    if (heap == D3D12_HEAP_TYPE_READBACK) initial = D3D12_RESOURCE_STATE_COPY_DEST;
    ComPtr<ID3D12Resource> r;
    Check(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource(buffer)");
    return r;
}

ComPtr<ID3D12Resource> D3D12Context::CreateTexture2D(uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initial)
{
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = format;
    rd.SampleDesc = {1, 0};
    rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> r;
    Check(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initial, nullptr, IID_PPV_ARGS(&r)), "CreateCommittedResource(texture)");
    return r;
}

ComPtr<ID3D12PipelineState> D3D12Context::CreateComputePipeline(const std::vector<uint8_t>& dxil)
{
    D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
    d.pRootSignature = rootSignature_.Get();
    d.CS = {dxil.data(), dxil.size()};
    ComPtr<ID3D12PipelineState> pso;
    Check(device_->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)), "CreateComputePipelineState (is the DXIL signed? use the Windows SDK dxc with dxil.dll)");
    return pso;
}

void D3D12Context::RecordTextureUpload(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, ComPtr<ID3D12Resource>& upload, const void* data, uint32_t bpp)
{
    D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 rowSize, total;
    device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &rows, &rowSize, &total);
    upload = CreateBuffer(total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* mapped = nullptr;
    D3D12_RANGE none = {0, 0};
    Check(upload->Map(0, &none, reinterpret_cast<void**>(&mapped)), "Map(upload)");
    const size_t tight = static_cast<size_t>(desc.Width) * bpp;
    for (UINT y = 0; y < rows; ++y)
        std::memcpy(mapped + fp.Offset + static_cast<size_t>(y) * fp.Footprint.RowPitch, static_cast<const uint8_t*>(data) + y * tight, tight);
    upload->Unmap(0, nullptr);
    D3D12_TEXTURE_COPY_LOCATION dst = {texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dst.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION src = {upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint = fp;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
}

ComPtr<ID3D12Resource> D3D12Context::RecordTextureReadbackCopy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp)
{
    D3D12_RESOURCE_DESC desc = texture->GetDesc();
    UINT rows;
    UINT64 rowSize, total;
    device_->GetCopyableFootprints(&desc, 0, 1, 0, &fp, &rows, &rowSize, &total);
    ComPtr<ID3D12Resource> rb = CreateBuffer(total, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dst = {rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION src = {texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = 0;
    list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    return rb;
}

std::vector<std::string> D3D12Context::DrainDebugErrors()
{
    std::vector<std::string> out;
    if (!infoQueue_) return out;
    const UINT64 n = infoQueue_->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; ++i)
    {
        SIZE_T len = 0;
        infoQueue_->GetMessage(i, nullptr, &len);
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(infoQueue_->GetMessage(i, msg, &len)) && msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
            out.emplace_back(msg->pDescription);
    }
    infoQueue_->ClearStoredMessages();
    return out;
}

namespace {
// Helper: query D3D12_FEATURE_DATA_FORMAT_SUPPORT for a DXGI format and check support bits.
bool CheckFormatBits(ID3D12Device* dev, DXGI_FORMAT fmt, D3D12_FORMAT_SUPPORT1 req1, D3D12_FORMAT_SUPPORT2 req2)
{
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fs = {fmt, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE};
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fs, sizeof(fs)))) return false;
    if (req1 != D3D12_FORMAT_SUPPORT1_NONE && (fs.Support1 & req1) != req1) return false;
    if (req2 != D3D12_FORMAT_SUPPORT2_NONE && (fs.Support2 & req2) != req2) return false;
    return true;
}
}  // namespace

bool D3D12Context::SupportsTextureSrv(raisr::TextureFormat fmt) const
{
    // SRV texture2d (non-pixel shader readable) + typed load via Load()
    DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN;
    switch (fmt)
    {
    case raisr::TextureFormat::Rgba32F: f = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
    case raisr::TextureFormat::Rgba16F: f = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
    case raisr::TextureFormat::Rgba8:   f = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    }
    return CheckFormatBits(device_.Get(), f,
        static_cast<D3D12_FORMAT_SUPPORT1>(D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD),
        D3D12_FORMAT_SUPPORT2_NONE);
}

bool D3D12Context::SupportsTextureUav(raisr::TextureFormat fmt) const
{
    DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN;
    switch (fmt)
    {
    case raisr::TextureFormat::Rgba32F: f = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
    case raisr::TextureFormat::Rgba16F: f = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
    case raisr::TextureFormat::Rgba8:   f = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    }
    return CheckFormatBits(device_.Get(), f, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
}

bool D3D12Context::SupportsTypedUavLoad(raisr::TextureFormat fmt) const
{
    DXGI_FORMAT f = DXGI_FORMAT_UNKNOWN;
    switch (fmt)
    {
    case raisr::TextureFormat::Rgba32F: f = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
    case raisr::TextureFormat::Rgba16F: f = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
    case raisr::TextureFormat::Rgba8:   f = DXGI_FORMAT_R8G8B8A8_UNORM; break;
    }
    return CheckFormatBits(device_.Get(), f, D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW,
        D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD);
}

std::string D3D12Context::FormatSupportReport() const
{
    std::ostringstream ss;
    ss << "Format support report:\n";
    for (auto fmt : {raisr::TextureFormat::Rgba32F, raisr::TextureFormat::Rgba16F, raisr::TextureFormat::Rgba8})
    {
        ss << "  " << raisr::ToString(fmt)
           << "  SRV=" << (SupportsTextureSrv(fmt) ? "yes" : "NO")
           << "  UAV_store=" << (SupportsTextureUav(fmt) ? "yes" : "NO")
           << "  UAV_load=" << (SupportsTypedUavLoad(fmt) ? "yes" : "NO")
           << "\n";
    }
    return ss.str();
}

}  // namespace gpu
