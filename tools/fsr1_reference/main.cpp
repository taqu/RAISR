// Fsr1Reference - independent AMD FSR1 GPU reference (Phase 10.6.1). Own root signature, resources, constants and
// shader entry points; shares only the device/queue helpers and the pinned AMD headers with the benchmark wrapper.
//
//   Fsr1Reference --jobs jobs.tsv --shader-dir DIR [--sharpness 0.3] [--constants out.json] [--adapter-index N] [--debug-layer]
//   jobs (tab separated): easu|easu_rcas <lr.npy> <out.npy>     rcas <hr.npy> <out.npy>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#pragma warning(push, 0)
#define A_CPU 1
#include "ffx_a.h"
#include "ffx_fsr1.h"
#pragma warning(pop)

#include "D3D12Context.h"
#include "GpuResources.h"
#include "GpuValidation.h"
#include "NpyIO.h"

namespace fs = std::filesystem;
using namespace gpu;

namespace {

struct Reference
{
    D3D12Context& ctx;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> easu, rcas;

    Reference(D3D12Context& c, const fs::path& dir) : ctx(c)
    {
        D3D12_DESCRIPTOR_RANGE ranges[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0}, {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 1}};
        D3D12_ROOT_PARAMETER p[2] = {};
        p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        p[0].Constants = {0, 0, 16};
        p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        p[1].DescriptorTable = {2, ranges};
        D3D12_STATIC_SAMPLER_DESC s = {};
        s.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
        s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        D3D12_ROOT_SIGNATURE_DESC d = {2, p, 1, &s, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> blob, err;
        Check(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &err), "serialize reference root signature");
        Check(ctx.Device()->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)), "reference root signature");
        easu = Pso(dir / "fsr1_ref_easu.dxil");
        rcas = Pso(dir / "fsr1_ref_rcas.dxil");
    }

    ComPtr<ID3D12PipelineState> Pso(const fs::path& file)
    {
        const std::vector<uint8_t> code = ReadBinary(file);
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = {};
        d.pRootSignature = root.Get();
        d.CS = {code.data(), code.size()};
        ComPtr<ID3D12PipelineState> pso;
        Check(ctx.Device()->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso)), "reference PSO");
        return pso;
    }

    // Runs one pass: RGBA32F source (sw x sh) -> RGBA32F target (tw x th).
    std::vector<float> Pass(ID3D12PipelineState* pso, const std::vector<float>& rgba, uint32_t sw, uint32_t sh, uint32_t tw, uint32_t th,
                            const uint32_t (&con)[16])
    {
        auto src = ctx.CreateTexture2D(sw, sh, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        auto dst = ctx.CreateTexture2D(tw, th, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        ComPtr<ID3D12DescriptorHeap> heap;
        Check(ctx.Device()->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "reference heap");
        D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
        ctx.Device()->CreateShaderResourceView(src.Get(), nullptr, h);
        h.ptr += ctx.Device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        ctx.Device()->CreateUnorderedAccessView(dst.Get(), nullptr, nullptr, h);

        auto alloc = ctx.NewAllocator();
        ComPtr<ID3D12GraphicsCommandList> list;
        Check(ctx.Device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&list)), "reference list");
        ComPtr<ID3D12Resource> upload;
        ctx.RecordTextureUpload(list.Get(), src.Get(), upload, rgba.data(), 16);
        auto transition = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
            D3D12_RESOURCE_BARRIER bar = {};
            bar.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bar.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
            list->ResourceBarrier(1, &bar);
        };
        transition(src.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        list->SetDescriptorHeaps(1, heap.GetAddressOf());
        list->SetComputeRootSignature(root.Get());
        list->SetPipelineState(pso);
        list->SetComputeRoot32BitConstants(0, 16, con, 0);
        list->SetComputeRootDescriptorTable(1, heap->GetGPUDescriptorHandleForHeapStart());
        list->Dispatch((tw + 7) / 8, (th + 7) / 8, 1);
        transition(dst.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
        auto rb = ctx.RecordTextureReadbackCopy(list.Get(), dst.Get(), fp);
        Check(list->Close(), "reference Close");
        ctx.ExecuteAndWait(list.Get());
        const std::vector<uint8_t> raw = MapReadbackTexture(rb.Get(), fp, tw, th, 16);
        std::vector<float> out(static_cast<size_t>(tw) * th * 4);
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }
};

}  // namespace

int main(int argc, char** argv)
{
    try
    {
        fs::path jobs, shaderDir, constantsOut;
        float sharpness = 0.3f;
        ContextOptions co;
        for (int i = 1; i < argc; ++i)
        {
            const std::string k = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
                return argv[++i];
            };
            if (k == "--jobs") jobs = val();
            else if (k == "--shader-dir") shaderDir = val();
            else if (k == "--constants") constantsOut = val();
            else if (k == "--sharpness") sharpness = std::stof(val());
            else if (k == "--adapter-index") co.adapterIndex = std::stoi(val());
            else if (k == "--debug-layer") co.debugLayer = true;
            else throw std::runtime_error("unknown option: " + k);
        }
        if (jobs.empty() || shaderDir.empty()) throw std::runtime_error("--jobs and --shader-dir are required");

        D3D12Context ctx;
        std::string msg;
        if (ctx.Init(co, msg) != GpuStatus::Ok) { std::cerr << "STATUS: " << msg << "\n"; return 10; }
        Reference ref(ctx, shaderDir);

        std::ifstream f(jobs);
        if (!f) throw std::runtime_error("cannot open " + jobs.string());
        std::ostringstream constants;
        constants << "[";
        bool first = true;
        for (std::string line; std::getline(f, line);)
        {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::istringstream ss(line);
            std::string kind, in, out;
            std::getline(ss, kind, '\t'); std::getline(ss, in, '\t'); std::getline(ss, out, '\t');
            if (kind != "easu" && kind != "easu_rcas" && kind != "rcas") throw std::runtime_error("unknown job: " + kind);
            const NpyArray a = LoadNpy(in);
            if (a.shape.size() != 3 || a.shape[2] != 3) throw std::runtime_error(in + ": expected (H, W, 3)");
            const uint32_t h = static_cast<uint32_t>(a.shape[0]), w = static_cast<uint32_t>(a.shape[1]);
            const std::vector<float> rgb = NpyToFloat(a);
            std::vector<float> img(static_cast<size_t>(w) * h * 4, 1.0f);
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i)
                for (int c = 0; c < 3; ++c) img[4 * i + c] = rgb[3 * i + c];

            uint32_t ow = w, oh = h;
            uint32_t easuCon[16] = {}, rcasCon[16] = {};
            FsrRcasCon(rcasCon, sharpness);
            if (kind != "rcas")
            {
                ow = 2 * w; oh = 2 * h;
                FsrEasuCon(easuCon, easuCon + 4, easuCon + 8, easuCon + 12, static_cast<AF1>(w), static_cast<AF1>(h),
                           static_cast<AF1>(w), static_cast<AF1>(h), static_cast<AF1>(ow), static_cast<AF1>(oh));
                img = ref.Pass(ref.easu.Get(), img, w, h, ow, oh, easuCon);
            }
            if (kind != "easu") img = ref.Pass(ref.rcas.Get(), img, ow, oh, ow, oh, rcasCon);
            if (fs::path(out).has_parent_path()) fs::create_directories(fs::path(out).parent_path());
            SaveNpy(out, {oh, ow, 4}, img.data());

            constants << (first ? "" : ",") << "\n {\"job\": \"" << kind << "\", \"lr\": [" << w << ", " << h << "], \"easu\": [";
            for (int i = 0; i < 16; ++i) constants << (i ? "," : "") << easuCon[i];
            constants << "], \"rcas\": [" << rcasCon[0] << "," << rcasCon[1] << "," << rcasCon[2] << "," << rcasCon[3] << "]}";
            first = false;
        }
        if (!constantsOut.empty()) WriteText(constantsOut, constants.str() + "\n]\n");
        for (const auto& e : ctx.DrainDebugErrors()) { std::cerr << "D3D12 ERROR: " << e << "\n"; return 1; }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
