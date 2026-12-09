#include "ImageIO.h"

#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "NpyIO.h"

using Microsoft::WRL::ComPtr;

namespace studio {
namespace {
namespace fs = std::filesystem;

std::string Lower(std::string s) { std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); }); return s; }

void Hr(HRESULT hr, const std::string& what)
{
    if (FAILED(hr)) { char b[32]; snprintf(b, sizeof b, "0x%08lX", static_cast<unsigned long>(hr)); throw std::runtime_error(what + " failed (HRESULT " + b + ")"); }
}

ComPtr<IWICImagingFactory> Factory()
{
    static bool com = SUCCEEDED(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) || true;   // RPC_E_CHANGED_MODE is tolerated
    (void)com;
    ComPtr<IWICImagingFactory> f;
    Hr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)), "create WIC factory");
    return f;
}

GUID EncoderFor(const std::string& ext)
{
    if (ext == ".png") return GUID_ContainerFormatPng;
    if (ext == ".bmp") return GUID_ContainerFormatBmp;
    if (ext == ".jpg" || ext == ".jpeg") return GUID_ContainerFormatJpeg;
    if (ext == ".tif" || ext == ".tiff") return GUID_ContainerFormatTiff;
    throw std::runtime_error("unsupported output image extension '" + ext + "'");
}
}  // namespace

raisr::ImageRgb32F LoadImage(const fs::path& path, ImageInfo* info)
{
    if (!fs::exists(path)) throw std::runtime_error("image not found: " + path.string());
    const std::string ext = Lower(path.extension().string());
    raisr::ImageRgb32F out;
    if (info) { *info = ImageInfo(); info->path = path.string(); info->container = ext.empty() ? "" : ext.substr(1); }

    if (ext == ".npy")
    {
        gpu::NpyArray a = gpu::LoadNpy(path);
        if (a.shape.size() != 3 || (a.shape[2] != 3 && a.shape[2] != 4)) throw std::runtime_error(path.string() + ": expected a (H, W, 3|4) float array");
        std::vector<float> v = gpu::NpyToFloat(a);
        out.height = static_cast<uint32_t>(a.shape[0]); out.width = static_cast<uint32_t>(a.shape[1]);
        const size_t ch = a.shape[2], n = static_cast<size_t>(out.width) * out.height;
        out.rgb.resize(n * 3);
        for (size_t i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) out.rgb[i * 3 + c] = v[i * ch + c];
        for (float f : out.rgb) if (!std::isfinite(f)) throw std::runtime_error(path.string() + ": contains non-finite values");
        if (info) { info->pixelFormat = a.descr + " RGB"; info->bitDepth = a.descr.find("f8") != std::string::npos ? 64 : 32; info->hadAlpha = ch == 4; }
        return out;
    }

    ComPtr<IWICImagingFactory> f = Factory();
    ComPtr<IWICBitmapDecoder> dec;
    HRESULT hr = f->CreateDecoderFromFilename(path.wstring().c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec);
    if (FAILED(hr)) throw std::runtime_error(path.string() + ": unsupported or corrupted image (WIC decoder creation failed)");
    ComPtr<IWICBitmapFrameDecode> frame;
    Hr(dec->GetFrame(0, &frame), "decode " + path.string());
    WICPixelFormatGUID srcFmt;
    frame->GetPixelFormat(&srcFmt);
    UINT w = 0, h = 0;
    frame->GetSize(&w, &h);
    if (w == 0 || h == 0) throw std::runtime_error(path.string() + ": empty image");
    ComPtr<IWICFormatConverter> conv;
    Hr(f->CreateFormatConverter(&conv), "create converter");
    Hr(conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom), "convert " + path.string());
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4);
    Hr(conv->CopyPixels(nullptr, w * 4, static_cast<UINT>(px.size()), px.data()), "read pixels of " + path.string());
    out.width = w; out.height = h;
    out.rgb.resize(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i)
    {
        out.rgb[i * 3 + 0] = px[i * 4 + 2] / 255.0f;
        out.rgb[i * 3 + 1] = px[i * 4 + 1] / 255.0f;
        out.rgb[i * 3 + 2] = px[i * 4 + 0] / 255.0f;
    }
    if (info)
    {
        ComPtr<IWICComponentInfo> ci; ComPtr<IWICPixelFormatInfo> pf;
        UINT bpp = 0, chans = 0;
        if (SUCCEEDED(f->CreateComponentInfo(srcFmt, &ci)) && SUCCEEDED(ci.As(&pf))) { pf->GetBitsPerPixel(&bpp); pf->GetChannelCount(&chans); }
        info->bitDepth = chans ? bpp / chans : bpp;
        info->hadAlpha = chans == 4;
        info->pixelFormat = std::to_string(bpp) + " bpp, " + std::to_string(chans) + " channels (converted to 8-bit RGB, alpha dropped)";
    }
    return out;
}

void SaveImage(const fs::path& path, const raisr::ImageRgb32F& img)
{
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    const std::string ext = Lower(path.extension().string());
    if (ext == ".npy")
    {
        gpu::SaveNpy(path, {img.height, img.width, 3}, img.rgb.data());
        return;
    }
    ComPtr<IWICImagingFactory> f = Factory();
    ComPtr<IWICBitmapEncoder> enc;
    Hr(f->CreateEncoder(EncoderFor(ext), nullptr, &enc), "create encoder");
    ComPtr<IWICStream> stream;
    Hr(f->CreateStream(&stream), "create stream");
    if (FAILED(stream->InitializeFromFilename(path.wstring().c_str(), GENERIC_WRITE))) throw std::runtime_error("cannot write " + path.string());
    Hr(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache), "initialise encoder");
    ComPtr<IWICBitmapFrameEncode> frame; ComPtr<IPropertyBag2> props;
    Hr(enc->CreateNewFrame(&frame, &props), "create frame");
    Hr(frame->Initialize(props.Get()), "initialise frame");
    Hr(frame->SetSize(img.width, img.height), "set size");
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    Hr(frame->SetPixelFormat(&fmt), "set pixel format");
    std::vector<uint8_t> px(static_cast<size_t>(img.width) * img.height * 3);
    for (size_t i = 0, n = static_cast<size_t>(img.width) * img.height; i < n; ++i)
        for (int c = 0; c < 3; ++c)
        {
            const float v = std::clamp(img.rgb[i * 3 + c], 0.0f, 1.0f);
            px[i * 3 + (2 - c)] = static_cast<uint8_t>(std::lround(v * 255.0f));
        }
    Hr(frame->WritePixels(img.height, img.width * 3, static_cast<UINT>(px.size()), px.data()), "write pixels");
    Hr(frame->Commit(), "commit frame");
    Hr(enc->Commit(), "commit image");
}

}  // namespace studio
