#include "TimingHarness.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "GpuResources.h"

namespace gpu {

std::vector<TickPair> CollectTimestamps(D3D12Context& ctx, const GpuOperation& op, uint32_t warmup, uint32_t iterations,
                                        uint32_t batchSize, const std::wstring& marker)
{
    if (iterations == 0 || batchSize == 0) throw std::runtime_error("iterations and batch size must be > 0");
    if (ctx.TimestampFrequency() == 0) throw std::runtime_error("queue reports a zero timestamp frequency");
    batchSize = std::min(batchSize, std::max(iterations, warmup));

    D3D12_QUERY_HEAP_DESC qd = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * batchSize, 0};
    ComPtr<ID3D12QueryHeap> heap;
    Check(ctx.Device()->CreateQueryHeap(&qd, IID_PPV_ARGS(&heap)), "CreateQueryHeap");
    const uint64_t bytes = static_cast<uint64_t>(16) * batchSize;
    ComPtr<ID3D12Resource> readback = ctx.CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12CommandAllocator> alloc = ctx.NewAllocator();
    ComPtr<ID3D12GraphicsCommandList> list;
    Check(ctx.Device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, alloc.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
    Check(list->Close(), "Close");

    std::vector<TickPair> out;
    out.reserve(iterations);
    auto run = [&](uint32_t count, bool measured) {
        for (uint32_t done = 0; done < count;)
        {
            const uint32_t n = std::min(batchSize, count - done);
            Check(alloc->Reset(), "allocator Reset");
            Check(list->Reset(alloc.Get(), nullptr), "list Reset");
            // metadata 0 = UTF-16 marker string (PIX legacy event encoding)
            const std::wstring name = marker + (measured ? L"|measured" : L"|warmup");
            list->BeginEvent(0, name.c_str(), static_cast<UINT>((name.size() + 1) * sizeof(wchar_t)));
            for (uint32_t i = 0; i < n; ++i)
            {
                op.bind(list.Get());
                list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * i);
                op.record(list.Get());
                list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2 * i + 1);
                op.after(list.Get());
            }
            list->EndEvent();
            list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * n, readback.Get(), 0);
            Check(list->Close(), "list Close");
            ctx.ExecuteAndWait(list.Get());   // fence completion before the slots are read or reused
            if (measured)
            {
                const std::vector<uint8_t> raw = MapReadbackBuffer(readback.Get(), static_cast<uint64_t>(16) * n);
                for (uint32_t i = 0; i < n; ++i)
                {
                    TickPair t;
                    std::memcpy(&t.start, &raw[16 * i], 8);
                    std::memcpy(&t.end, &raw[16 * i + 8], 8);
                    out.push_back(t);
                }
            }
            done += n;
        }
    };
    run(warmup, false);
    run(iterations, true);
    return out;
}

std::vector<double> TicksToMs(const std::vector<TickPair>& ticks, uint64_t frequencyHz)
{
    if (frequencyHz == 0) throw std::runtime_error("zero timestamp frequency");
    std::vector<double> ms;
    ms.reserve(ticks.size());
    for (const TickPair& t : ticks)
    {
        if (t.end < t.start) throw std::runtime_error("reversed GPU timestamps");
        ms.push_back(1000.0 * static_cast<double>(t.end - t.start) / static_cast<double>(frequencyHz));
    }
    return ms;
}

}  // namespace gpu
