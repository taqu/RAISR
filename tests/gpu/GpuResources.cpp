#include "GpuResources.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

#include "raisr/ShaderParameters.h"

namespace gpu {

const char* ToString(WeightStorage s)
{
    switch (s)
    {
    case WeightStorage::Fp32Structured: return "fp32";
    case WeightStorage::PackedFp16: return "packed";
    case WeightStorage::Fp32Cbv: return "cbv";
    }
    return "?";
}

WeightStorage ParseWeightStorage(const std::string& s)
{
    if (s == "fp32") return WeightStorage::Fp32Structured;
    if (s == "packed") return WeightStorage::PackedFp16;
    if (s == "cbv") return WeightStorage::Fp32Cbv;
    throw std::runtime_error("unknown --weights '" + s + "' (fp32 | packed | cbv)");
}

uint16_t FloatToHalfBits(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (e == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (m ? 0x200u : 0u));
    const int32_t exp = static_cast<int32_t>(e) - 127 + 15;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);                 // overflow -> inf (callers reject non-finite results)
    if (exp <= 0)                                                                 // binary16 subnormal or zero
    {
        if (exp < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(exp) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;                 // a carry into the exponent is correct
    return static_cast<uint16_t>(sign | half);
}

std::vector<uint8_t> PackWeightsFp16(const std::vector<float>& w)
{
    if (w.size() % 4 != 0) throw std::runtime_error("coefficient count must be a multiple of 4");
    std::vector<uint8_t> out(w.size() / 4 * 8);
    for (size_t i = 0; i < w.size() / 4; ++i)
    {
        uint16_t h[4];
        for (int p = 0; p < 4; ++p)
        {
            h[p] = FloatToHalfBits(w[4 * i + p]);
            if ((h[p] & 0x7C00u) == 0x7C00u) throw std::runtime_error("coefficient not representable in binary16 (overflow or non-finite)");
        }
        const uint32_t x = h[0] | (static_cast<uint32_t>(h[1]) << 16), y = h[2] | (static_cast<uint32_t>(h[3]) << 16);
        std::memcpy(&out[8 * i], &x, 4);
        std::memcpy(&out[8 * i + 4], &y, 4);
    }
    return out;
}

DXGI_FORMAT ToDxgi(raisr::TextureFormat fmt)
{
    switch (fmt)
    {
    case raisr::TextureFormat::Rgba32F:    return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case raisr::TextureFormat::Rgba16F:    return DXGI_FORMAT_R16G16B16A16_FLOAT;
    case raisr::TextureFormat::Rgba8:      return DXGI_FORMAT_R8G8B8A8_UNORM;
    case raisr::TextureFormat::R10G10B10A2: return DXGI_FORMAT_R10G10B10A2_UNORM;
    }
    return DXGI_FORMAT_UNKNOWN;
}

namespace {

// Convert a tightly-packed rgba32f buffer to the target texture format for upload.
// Returns a byte buffer with bytesPerPixel-per-pixel packing.
std::vector<uint8_t> PackRgba(const std::vector<float>& rgba, raisr::TextureFormat fmt)
{
    const size_t n = rgba.size() / 4;
    if (fmt == raisr::TextureFormat::Rgba32F)
    {
        std::vector<uint8_t> out(rgba.size() * 4);
        std::memcpy(out.data(), rgba.data(), out.size());
        return out;
    }
    if (fmt == raisr::TextureFormat::Rgba16F)
    {
        std::vector<uint8_t> out(n * 8);
        for (size_t i = 0; i < n; ++i)
        {
            for (int c = 0; c < 4; ++c)
            {
                // IEEE 754 fp32 -> fp16 conversion (round-to-nearest-even).
                uint32_t f32;
                std::memcpy(&f32, &rgba[4 * i + c], 4);
                uint32_t sign = (f32 >> 31) & 0x1u;
                int exp = static_cast<int>((f32 >> 23) & 0xFFu) - 127;
                uint32_t mant = f32 & 0x7FFFFFu;
                uint16_t f16;
                if (exp >= 16)        { f16 = static_cast<uint16_t>((sign << 15) | 0x7C00u); }   // inf/overflow
                else if (exp < -24)   { f16 = static_cast<uint16_t>(sign << 15); }                // underflow -> zero
                else if (exp < -14)
                {
                    uint32_t shift = static_cast<uint32_t>(-(exp + 14));
                    uint32_t m = (mant | 0x800000u) >> (shift + 1);
                    uint32_t round = (mant | 0x800000u) >> shift & 1u;
                    f16 = static_cast<uint16_t>((sign << 15) | (uint16_t)(m + round));
                }
                else
                {
                    uint32_t e16 = static_cast<uint32_t>(exp + 15);
                    uint32_t m16 = mant >> 13;
                    uint32_t round = (mant >> 12) & 1u;
                    f16 = static_cast<uint16_t>((sign << 15) | (e16 << 10) | (m16 + round));
                }
                std::memcpy(&out[8 * i + 2 * c], &f16, 2);
            }
        }
        return out;
    }
    if (fmt == raisr::TextureFormat::R10G10B10A2)
    {
        // R10G10B10A2_UNORM: 10 bits per RGB channel, 2-bit alpha packed into uint32.
        // Alpha = 3 (maximum) for all pixels (opaque output policy).
        std::vector<uint8_t> out(n * 4);
        for (size_t i = 0; i < n; ++i)
        {
            auto clamp10 = [](float v) -> uint32_t {
                v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
                return static_cast<uint32_t>(v * 1023.f + 0.5f) & 0x3FFu;
            };
            uint32_t r = clamp10(rgba[4 * i + 0]);
            uint32_t g = clamp10(rgba[4 * i + 1]);
            uint32_t b = clamp10(rgba[4 * i + 2]);
            uint32_t packed = r | (g << 10u) | (b << 20u) | (3u << 30u);
            std::memcpy(&out[4 * i], &packed, 4);
        }
        return out;
    }
    // Rgba8: clamp to [0,1], convert to UNORM
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 4; ++c)
        {
            float v = rgba[4 * i + c];
            v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
            out[4 * i + c] = static_cast<uint8_t>(v * 255.f + 0.5f);
        }
    return out;
}

// Expand packed readback bytes to rgba32f floats.
std::vector<float> UnpackRgba(const std::vector<uint8_t>& raw, raisr::TextureFormat fmt, uint32_t nPixels)
{
    std::vector<float> out(static_cast<size_t>(nPixels) * 4);
    if (fmt == raisr::TextureFormat::Rgba32F)
    {
        std::memcpy(out.data(), raw.data(), nPixels * 16);
        return out;
    }
    if (fmt == raisr::TextureFormat::Rgba16F)
    {
        for (uint32_t i = 0; i < nPixels; ++i)
            for (int c = 0; c < 4; ++c)
            {
                uint16_t f16;
                std::memcpy(&f16, &raw[8 * i + 2 * c], 2);
                // fp16 -> fp32
                uint32_t sign = (f16 >> 15) & 0x1u;
                uint32_t exp  = (f16 >> 10) & 0x1Fu;
                uint32_t mant = f16 & 0x3FFu;
                uint32_t f32;
                if (exp == 0x1Fu)      { f32 = (sign << 31) | 0x7F800000u | (mant << 13); }   // inf/nan
                else if (exp == 0)     { f32 = (sign << 31) | (mant ? ((127 - 14 - 1) << 23) | (mant << 13) : 0u); }  // denorm/zero
                else                   { f32 = (sign << 31) | ((exp + 112u) << 23) | (mant << 13); }
                std::memcpy(&out[4 * i + c], &f32, 4);
            }
        return out;
    }
    if (fmt == raisr::TextureFormat::R10G10B10A2)
    {
        // Unpack uint32 R10G10B10A2_UNORM -> [0,1] floats.
        for (uint32_t i = 0; i < nPixels; ++i)
        {
            uint32_t packed;
            std::memcpy(&packed, &raw[4 * i], 4);
            out[4 * i + 0] = static_cast<float>( packed        & 0x3FFu) / 1023.f;
            out[4 * i + 1] = static_cast<float>((packed >> 10) & 0x3FFu) / 1023.f;
            out[4 * i + 2] = static_cast<float>((packed >> 20) & 0x3FFu) / 1023.f;
            out[4 * i + 3] = static_cast<float>((packed >> 30) & 0x3u)   / 3.f;
        }
        return out;
    }
    // Rgba8 UNORM -> [0,1]
    for (uint32_t i = 0; i < nPixels; ++i)
        for (int c = 0; c < 4; ++c)
            out[4 * i + c] = raw[4 * i + c] / 255.f;
    return out;
}

// Set a D3D12 object name (UTF-16 from ASCII; noop if name is empty or pObject is nullptr).
void NameObject(ID3D12Object* obj, const char* name)
{
    if (!obj || !name || !name[0]) return;
    int n = MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
    if (n <= 0) return;
    std::vector<wchar_t> w(static_cast<size_t>(n));
    MultiByteToWideChar(CP_UTF8, 0, name, -1, w.data(), n);
    obj->SetName(w.data());
}

D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    return b;
}

D3D12_RESOURCE_BARRIER UavBarrier(ID3D12Resource* r)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = r;
    return b;
}

void SrvTexture(ID3D12Device* d, ID3D12Resource* r, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC s = {};
    s.Format = fmt;
    s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    s.Texture2D.MipLevels = 1;
    d->CreateShaderResourceView(r, &s, h);        // r == nullptr creates a null descriptor
}

void SrvStructured(ID3D12Device* d, ID3D12Resource* r, uint32_t elements, uint32_t stride, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC s = {};
    s.Format = DXGI_FORMAT_UNKNOWN;
    s.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    s.Buffer.NumElements = r ? elements : 1;
    s.Buffer.StructureByteStride = stride;
    d->CreateShaderResourceView(r, &s, h);
}

void UavTexture(ID3D12Device* d, ID3D12Resource* r, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = fmt;
    u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    d->CreateUnorderedAccessView(r, nullptr, &u, h);
}

void UavStructured(ID3D12Device* d, ID3D12Resource* r, uint32_t elements, uint32_t stride, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC u = {};
    u.Format = DXGI_FORMAT_UNKNOWN;
    u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    u.Buffer.NumElements = r ? elements : 1;
    u.Buffer.StructureByteStride = stride;
    d->CreateUnorderedAccessView(r, nullptr, &u, h);
}

D3D12_CPU_DESCRIPTOR_HANDLE Slot(ID3D12DescriptorHeap* heap, uint32_t inc, uint32_t i)
{
    D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += static_cast<SIZE_T>(inc) * i;
    return h;
}

ComPtr<ID3D12DescriptorHeap> NewHeap(ID3D12Device* d)
{
    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount + kUavCount, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ComPtr<ID3D12DescriptorHeap> h;
    Check(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&h)), "CreateDescriptorHeap");
    return h;
}

void BindCompute(ID3D12GraphicsCommandList* list, D3D12Context& ctx, ID3D12DescriptorHeap* heap, ID3D12PipelineState* pso,
                 ID3D12Resource* constants, uint32_t descriptorSize, ID3D12Resource* weightsCbv = nullptr)
{
    ID3D12DescriptorHeap* heaps[] = {heap};
    list->SetDescriptorHeaps(1, heaps);
    list->SetComputeRootSignature(ctx.RootSignature());
    list->SetPipelineState(pso);
    list->SetComputeRootConstantBufferView(0, constants->GetGPUVirtualAddress());
    list->SetComputeRootConstantBufferView(3, (weightsCbv ? weightsCbv : constants)->GetGPUVirtualAddress());   // b1: coefficients (CBV mode) or an unused placeholder
    D3D12_GPU_DESCRIPTOR_HANDLE g = heap->GetGPUDescriptorHandleForHeapStart();
    list->SetComputeRootDescriptorTable(1, g);
    g.ptr += static_cast<UINT64>(descriptorSize) * kSrvCount;
    list->SetComputeRootDescriptorTable(2, g);
}

}  // namespace

RaisrSession::RaisrSession(D3D12Context& ctx, SessionConfig cfg) : ctx_(ctx), cfg_(std::move(cfg))
{
    pso_ = ctx_.CreateComputePipeline(cfg_.dxil);
    heap_ = NewHeap(ctx_.Device());
    descriptorSize_ = ctx_.Device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    allocator_ = ctx_.NewAllocator();
    Check(ctx_.Device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator_.Get(), nullptr, IID_PPV_ARGS(&list_)), "CreateCommandList");
    list_->Close();
    constants_ = ctx_.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);   // CBV: 256 B aligned allocation
}

void RaisrSession::SetWeights(const std::vector<float>& weights)
{
    const size_t expected = static_cast<size_t>(cfg_.hashCount) * cfg_.taps * 4;
    if (weights.size() != expected) throw std::runtime_error("coefficient count does not match the session configuration");
    if (cfg_.weightStorage == WeightStorage::Fp32Cbv)
    {
        // Constant buffer: hashCount*taps float4 rows read through root CBV b1. Upload-heap resident (no copy, no state transition).
        const uint64_t payload = expected * sizeof(float);
        const uint64_t aligned = (payload + 255) / 256 * 256;
        if (aligned > 65536) throw std::runtime_error("coefficient table exceeds the 64 KiB constant buffer limit (" + std::to_string(aligned) + " B)");
        weights_ = ctx_.CreateBuffer(aligned, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mp = nullptr;
        D3D12_RANGE none0 = {0, 0};
        Check(weights_->Map(0, &none0, &mp), "Map(weights cbv)");
        std::memset(mp, 0, aligned);
        std::memcpy(mp, weights.data(), payload);
        weights_->Unmap(0, nullptr);
        weightBytes_ = payload;
        weightAllocBytes_ = aligned;
        if (!cfg_.sessionName.empty()) NameObject(weights_.Get(), (cfg_.sessionName + ".Weights.CBV").c_str());
        if (input_) WriteDescriptors();
        return;
    }
    std::vector<uint8_t> packed;
    const void* src = weights.data();
    uint64_t bytes = expected * sizeof(float);
    if (cfg_.weightStorage == WeightStorage::PackedFp16)
    {
        packed = PackWeightsFp16(weights);
        packedPayload_ = packed;
        src = packed.data();
        bytes = packed.size();
    }
    weightBytes_ = bytes;
    weightAllocBytes_ = bytes;
    weights_ = ctx_.CreateBuffer(bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12Resource> upload = ctx_.CreateBuffer(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    D3D12_RANGE none = {0, 0};
    Check(upload->Map(0, &none, &p), "Map(weights upload)");
    std::memcpy(p, src, bytes);
    upload->Unmap(0, nullptr);
    allocator_->Reset();
    list_->Reset(allocator_.Get(), nullptr);
    list_->CopyBufferRegion(weights_.Get(), 0, upload.Get(), 0, bytes);
    D3D12_RESOURCE_BARRIER b = Transition(weights_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list_->ResourceBarrier(1, &b);
    Check(list_->Close(), "Close");
    ctx_.ExecuteAndWait(list_.Get());
    if (input_) WriteDescriptors();
}

void RaisrSession::SetInput(uint32_t w, uint32_t h, const std::vector<float>& rgb, const std::vector<uint32_t>* hashMap)
{
    if (rgb.size() != static_cast<size_t>(w) * h * 3) throw std::runtime_error("RGB input size does not match width*height*3");
    if (w == 0 || h == 0) throw std::runtime_error("empty input image");
    const bool fixed = (cfg_.mode & kModeFixedHash) != 0;
    if (fixed)
    {
        if (!hashMap || hashMap->size() != static_cast<size_t>(w) * h) throw std::runtime_error("fixed-hash mode requires a w*h hash map");
        for (uint32_t v : *hashMap)
            if (v >= cfg_.hashCount) throw std::runtime_error("hash map contains value " + std::to_string(v) + " >= hash count " + std::to_string(cfg_.hashCount));
    }
    width_ = w;
    height_ = h;
    std::vector<float> rgba(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
    {
        rgba[4 * i + 0] = rgb[3 * i + 0]; rgba[4 * i + 1] = rgb[3 * i + 1]; rgba[4 * i + 2] = rgb[3 * i + 2]; rgba[4 * i + 3] = 1.0f;
    }
    const DXGI_FORMAT inFmt  = ToDxgi(cfg_.inputFormat);
    const DXGI_FORMAT outFmt = ToDxgi(cfg_.outputFormat);
    input_ = ctx_.CreateTexture2D(w, h, inFmt, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    output_ = ctx_.CreateTexture2D(2 * w, 2 * h, outFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (!cfg_.sessionName.empty())
    {
        NameObject(input_.Get(),  (cfg_.sessionName + ".Input.LR").c_str());
        NameObject(output_.Get(), (cfg_.sessionName + ".Output.HR").c_str());
    }
    hash_.Reset();
    if (fixed) hash_ = ctx_.CreateTexture2D(w, h, DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    dbgFloat_.Reset();
    dbgUint_.Reset();
    if (cfg_.mode & kModeDebug)
    {
        const uint64_t px = static_cast<uint64_t>(w) * h;
        dbgFloat_ = ctx_.CreateBuffer(px * raisr::kDebugFloatStride * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        dbgUint_ = ctx_.CreateBuffer(px * raisr::kDebugUintStride * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    raisr::RAISRParameters params = {w, h, 2 * w, 2 * h, 1.0f / w, 1.0f / h, {0, 0}};
    void* p = nullptr;
    D3D12_RANGE none = {0, 0};
    Check(constants_->Map(0, &none, &p), "Map(constants)");
    std::memcpy(p, &params, sizeof(params));
    constants_->Unmap(0, nullptr);

    allocator_->Reset();
    list_->Reset(allocator_.Get(), nullptr);
    std::vector<uint8_t> inputPacked = PackRgba(rgba, cfg_.inputFormat);
    const uint32_t inBpp = raisr::BytesPerPixel(cfg_.inputFormat);
    ctx_.RecordTextureUpload(list_.Get(), input_.Get(), keepAlive_[0], inputPacked.data(), inBpp);
    D3D12_RESOURCE_BARRIER barriers[2];
    uint32_t nb = 0;
    barriers[nb++] = Transition(input_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (fixed)
    {
        ctx_.RecordTextureUpload(list_.Get(), hash_.Get(), keepAlive_[1], hashMap->data(), 4);
        barriers[nb++] = Transition(hash_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    list_->ResourceBarrier(nb, barriers);
    Check(list_->Close(), "Close");
    ctx_.ExecuteAndWait(list_.Get());
    keepAlive_[0].Reset();
    keepAlive_[1].Reset();
    if (weights_) WriteDescriptors();
}

void RaisrSession::WriteDescriptors()
{
    ID3D12Device* d = ctx_.Device();
    SrvTexture(d, input_.Get(), ToDxgi(cfg_.inputFormat), Slot(heap_.Get(), descriptorSize_, 0));
    switch (cfg_.weightStorage)
    {
    case WeightStorage::Fp32Structured: SrvStructured(d, weights_.Get(), cfg_.hashCount * cfg_.taps, 16, Slot(heap_.Get(), descriptorSize_, 1)); break;
    case WeightStorage::PackedFp16:     SrvStructured(d, weights_.Get(), cfg_.hashCount * cfg_.taps, 8, Slot(heap_.Get(), descriptorSize_, 1)); break;
    case WeightStorage::Fp32Cbv:        SrvStructured(d, nullptr, 1, 4, Slot(heap_.Get(), descriptorSize_, 1)); break;   // t1 unused: weights are read through b1
    }
    SrvTexture(d, hash_.Get(), DXGI_FORMAT_R32_UINT, Slot(heap_.Get(), descriptorSize_, 2));         // null when not in fixed-hash mode
    UavTexture(d, output_.Get(), ToDxgi(cfg_.outputFormat), Slot(heap_.Get(), descriptorSize_, kSrvCount + 0));
    UavStructured(d, dbgFloat_.Get(), width_ * height_ * raisr::kDebugFloatStride, 4, Slot(heap_.Get(), descriptorSize_, kSrvCount + 1));
    UavStructured(d, dbgUint_.Get(), width_ * height_ * raisr::kDebugUintStride, 4, Slot(heap_.Get(), descriptorSize_, kSrvCount + 2));
}

void RaisrSession::RecordDispatch(ID3D12GraphicsCommandList* list)
{
    list->Dispatch((width_ + 7) / 8, (height_ + 7) / 8, 1);
}

DispatchOutput RaisrSession::Dispatch()
{
    if (!input_ || !weights_) throw std::runtime_error("SetWeights and SetInput must be called before Dispatch");
    ID3D12Device* dev = ctx_.Device();
    D3D12_QUERY_HEAP_DESC qd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
    ComPtr<ID3D12QueryHeap> qh;
    Check(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)), "CreateQueryHeap");
    ComPtr<ID3D12Resource> qrb = ctx_.CreateBuffer(16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    allocator_->Reset();
    list_->Reset(allocator_.Get(), pso_.Get());
    BindCompute(list_.Get(), ctx_, heap_.Get(), pso_.Get(), constants_.Get(), descriptorSize_,
                cfg_.weightStorage == WeightStorage::Fp32Cbv ? weights_.Get() : nullptr);
    static const wchar_t kEvtDispatch[] = L"RAISR_Dispatch";
    list_->BeginEvent(1, kEvtDispatch, sizeof(kEvtDispatch));
    list_->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    RecordDispatch(list_.Get());
    list_->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    list_->EndEvent();

    // UAV writes -> copy source (explicit; no implicit promotion), copy out, restore to UAV so Dispatch() is repeatable.
    std::vector<D3D12_RESOURCE_BARRIER> toCopy, toUav;
    toCopy.push_back(UavBarrier(output_.Get()));
    toCopy.push_back(Transition(output_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
    toUav.push_back(Transition(output_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    if (dbgFloat_)
    {
        for (ID3D12Resource* r : {dbgFloat_.Get(), dbgUint_.Get()})
        {
            toCopy.push_back(UavBarrier(r));
            toCopy.push_back(Transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
            toUav.push_back(Transition(r, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        }
    }
    list_->ResourceBarrier(static_cast<UINT>(toCopy.size()), toCopy.data());

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    ComPtr<ID3D12Resource> outRb = ctx_.RecordTextureReadbackCopy(list_.Get(), output_.Get(), fp);
    ComPtr<ID3D12Resource> fRb, uRb;
    const uint64_t fBytes = static_cast<uint64_t>(width_) * height_ * raisr::kDebugFloatStride * 4;
    const uint64_t uBytes = static_cast<uint64_t>(width_) * height_ * raisr::kDebugUintStride * 4;
    if (dbgFloat_)
    {
        fRb = ctx_.CreateBuffer(fBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        uRb = ctx_.CreateBuffer(uBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        list_->CopyBufferRegion(fRb.Get(), 0, dbgFloat_.Get(), 0, fBytes);
        list_->CopyBufferRegion(uRb.Get(), 0, dbgUint_.Get(), 0, uBytes);
    }
    list_->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qrb.Get(), 0);
    list_->ResourceBarrier(static_cast<UINT>(toUav.size()), toUav.data());
    Check(list_->Close(), "Close");
    ctx_.ExecuteAndWait(list_.Get());

    DispatchOutput out;
    out.outputWidth = 2 * width_;
    out.outputHeight = 2 * height_;
    out.outputFormat = cfg_.outputFormat;
    const uint32_t outBpp = raisr::BytesPerPixel(cfg_.outputFormat);
    std::vector<uint8_t> raw = MapReadbackTexture(outRb.Get(), fp, out.outputWidth, out.outputHeight, outBpp);
    out.rgba = UnpackRgba(raw, cfg_.outputFormat, out.outputWidth * out.outputHeight);
    if (fRb)
    {
        std::vector<uint8_t> f = MapReadbackBuffer(fRb.Get(), fBytes), u = MapReadbackBuffer(uRb.Get(), uBytes);
        out.debugFloat.resize(f.size() / 4);
        out.debugUint.resize(u.size() / 4);
        std::memcpy(out.debugFloat.data(), f.data(), f.size());
        std::memcpy(out.debugUint.data(), u.data(), u.size());
    }
    std::vector<uint8_t> q = MapReadbackBuffer(qrb.Get(), 16);
    uint64_t t[2];
    std::memcpy(t, q.data(), 16);
    out.gpuMs = static_cast<double>(t[1] - t[0]) / static_cast<double>(ctx_.TimestampFrequency()) * 1000.0;
    out.debugLayerErrors = ctx_.DrainDebugErrors();
    return out;
}

std::vector<double> RaisrSession::Benchmark(uint32_t warmup, uint32_t iterations)
{
    if (!input_ || !weights_) throw std::runtime_error("SetWeights and SetInput must be called before Benchmark");
    ID3D12Device* dev = ctx_.Device();
    D3D12_QUERY_HEAP_DESC qd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * iterations, 0};
    ComPtr<ID3D12QueryHeap> qh;
    Check(dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh)), "CreateQueryHeap");
    ComPtr<ID3D12Resource> qrb = ctx_.CreateBuffer(static_cast<uint64_t>(16) * iterations, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    allocator_->Reset();
    list_->Reset(allocator_.Get(), pso_.Get());
    BindCompute(list_.Get(), ctx_, heap_.Get(), pso_.Get(), constants_.Get(), descriptorSize_,
                cfg_.weightStorage == WeightStorage::Fp32Cbv ? weights_.Get() : nullptr);
    const D3D12_RESOURCE_BARRIER uav = UavBarrier(output_.Get());
    static const wchar_t kEvtWarmup[] = L"RAISR_Warmup";
    static const wchar_t kEvtMeasured[] = L"RAISR_Measured";
    // Each dispatch overwrites the same UAV; the UAV barrier orders consecutive dispatches. Barriers sit OUTSIDE the timestamp pair.
    list_->BeginEvent(1, kEvtWarmup, sizeof(kEvtWarmup));
    for (uint32_t i = 0; i < warmup; ++i) { RecordDispatch(list_.Get()); list_->ResourceBarrier(1, &uav); }
    list_->EndEvent();
    list_->BeginEvent(1, kEvtMeasured, sizeof(kEvtMeasured));
    for (uint32_t i = 0; i < iterations; ++i)
    {
        list_->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * i);
        RecordDispatch(list_.Get());
        list_->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * i + 1);
        list_->ResourceBarrier(1, &uav);
    }
    list_->EndEvent();
    list_->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * iterations, qrb.Get(), 0);
    Check(list_->Close(), "Close");
    ctx_.ExecuteAndWait(list_.Get());

    std::vector<uint8_t> q = MapReadbackBuffer(qrb.Get(), static_cast<uint64_t>(16) * iterations);
    std::vector<uint64_t> t(2 * iterations);
    std::memcpy(t.data(), q.data(), q.size());
    std::vector<double> ms(iterations);
    for (uint32_t i = 0; i < iterations; ++i)
        ms[i] = static_cast<double>(t[2 * i + 1] - t[2 * i]) / static_cast<double>(ctx_.TimestampFrequency()) * 1000.0;
    return ms;
}

ProbeOutput RunProbe(D3D12Context& ctx, const std::vector<uint8_t>& dxil, const std::vector<float>& xyz, uint32_t count)
{
    if (xyz.size() != static_cast<size_t>(count) * 3) throw std::runtime_error("probe input must be count*3 floats");
    ID3D12Device* dev = ctx.Device();
    ComPtr<ID3D12PipelineState> pso = ctx.CreateComputePipeline(dxil);
    ComPtr<ID3D12DescriptorHeap> heap = NewHeap(dev);
    const uint32_t inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    const uint64_t inBytes = static_cast<uint64_t>(count) * 12, fBytes = static_cast<uint64_t>(count) * 8 * 4, uBytes = static_cast<uint64_t>(count) * 4 * 4;
    ComPtr<ID3D12Resource> in = ctx.CreateBuffer(inBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    D3D12_RANGE none = {0, 0};
    Check(in->Map(0, &none, &p), "Map(probe input)");
    std::memcpy(p, xyz.data(), inBytes);
    in->Unmap(0, nullptr);
    ComPtr<ID3D12Resource> cb = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    raisr::ProbeParameters pp = {count, {0, 0, 0}};
    Check(cb->Map(0, &none, &p), "Map(probe cb)");
    std::memcpy(p, &pp, sizeof(pp));
    cb->Unmap(0, nullptr);
    ComPtr<ID3D12Resource> fOut = ctx.CreateBuffer(fBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> uOut = ctx.CreateBuffer(uBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> fRb = ctx.CreateBuffer(fBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12Resource> uRb = ctx.CreateBuffer(uBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    SrvStructured(dev, in.Get(), count, 12, Slot(heap.Get(), inc, 0));
    SrvStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, 1));
    SrvStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, 2));
    UavStructured(dev, fOut.Get(), count * 8, 4, Slot(heap.Get(), inc, kSrvCount + 0));
    UavStructured(dev, uOut.Get(), count * 4, 4, Slot(heap.Get(), inc, kSrvCount + 1));
    UavStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, kSrvCount + 2));

    ComPtr<ID3D12CommandAllocator> alloc = ctx.NewAllocator();
    ComPtr<ID3D12GraphicsCommandList> list;
    Check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), pso.Get(), IID_PPV_ARGS(&list)), "CreateCommandList");
    BindCompute(list.Get(), ctx, heap.Get(), pso.Get(), cb.Get(), inc);
    list->Dispatch((count + 63) / 64, 1, 1);
    D3D12_RESOURCE_BARRIER b[4] = {UavBarrier(fOut.Get()), UavBarrier(uOut.Get()),
                                   Transition(fOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                                   Transition(uOut.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
    list->ResourceBarrier(4, b);
    list->CopyBufferRegion(fRb.Get(), 0, fOut.Get(), 0, fBytes);
    list->CopyBufferRegion(uRb.Get(), 0, uOut.Get(), 0, uBytes);
    Check(list->Close(), "Close");
    ctx.ExecuteAndWait(list.Get());

    ProbeOutput o;
    std::vector<uint8_t> f = MapReadbackBuffer(fRb.Get(), fBytes), u = MapReadbackBuffer(uRb.Get(), uBytes);
    o.floats.resize(f.size() / 4);
    o.uints.resize(u.size() / 4);
    std::memcpy(o.floats.data(), f.data(), f.size());
    std::memcpy(o.uints.data(), u.data(), u.size());
    return o;
}

std::vector<uint32_t> RunDecodeProbe(D3D12Context& ctx, const std::vector<uint8_t>& dxil, const std::vector<uint32_t>& packedWords, uint32_t elements)
{
    if (packedWords.size() != static_cast<size_t>(elements) * 2) throw std::runtime_error("decode probe input must be elements*2 uint32 words");
    ID3D12Device* dev = ctx.Device();
    ComPtr<ID3D12PipelineState> pso = ctx.CreateComputePipeline(dxil);
    ComPtr<ID3D12DescriptorHeap> heap = NewHeap(dev);
    const uint32_t inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const uint64_t inBytes = static_cast<uint64_t>(elements) * 8, outBytes = static_cast<uint64_t>(elements) * 16;

    ComPtr<ID3D12Resource> in = ctx.CreateBuffer(inBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* p = nullptr;
    D3D12_RANGE none = {0, 0};
    Check(in->Map(0, &none, &p), "Map(decode input)");
    std::memcpy(p, packedWords.data(), inBytes);
    in->Unmap(0, nullptr);
    ComPtr<ID3D12Resource> cb = ctx.CreateBuffer(256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    const uint32_t params[4] = {elements, 0, 0, 0};
    Check(cb->Map(0, &none, &p), "Map(decode cb)");
    std::memcpy(p, params, sizeof(params));
    cb->Unmap(0, nullptr);
    ComPtr<ID3D12Resource> out = ctx.CreateBuffer(outBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> rb = ctx.CreateBuffer(outBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    SrvStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, 0));
    SrvStructured(dev, in.Get(), elements, 8, Slot(heap.Get(), inc, 1));       // t1 = PackedFilterWeights (production binding)
    SrvStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, 2));
    UavStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, kSrvCount + 0));
    UavStructured(dev, out.Get(), elements * 4, 4, Slot(heap.Get(), inc, kSrvCount + 1));
    UavStructured(dev, nullptr, 1, 4, Slot(heap.Get(), inc, kSrvCount + 2));

    ComPtr<ID3D12CommandAllocator> alloc = ctx.NewAllocator();
    ComPtr<ID3D12GraphicsCommandList> list;
    Check(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), pso.Get(), IID_PPV_ARGS(&list)), "CreateCommandList");
    BindCompute(list.Get(), ctx, heap.Get(), pso.Get(), cb.Get(), inc);
    list->Dispatch((elements + 63) / 64, 1, 1);
    D3D12_RESOURCE_BARRIER b[2] = {UavBarrier(out.Get()), Transition(out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
    list->ResourceBarrier(2, b);
    list->CopyBufferRegion(rb.Get(), 0, out.Get(), 0, outBytes);
    Check(list->Close(), "Close");
    ctx.ExecuteAndWait(list.Get());

    std::vector<uint8_t> raw = MapReadbackBuffer(rb.Get(), outBytes);
    std::vector<uint32_t> bits(raw.size() / 4);
    std::memcpy(bits.data(), raw.data(), raw.size());
    return bits;
}

}  // namespace gpu
