// Shared GPU timestamp collection (Phase 10.6.1). Every method is measured through CollectTimestamps().
//
// Interval contract: for each operation the list contains
//     bind()   - descriptor heap, root signature, first-pass PSO and bindings        (outside the interval)
//     EndQuery(begin)
//     record() - Dispatch; for multi-pass: Dispatch, inter-pass transition, rebind, Dispatch
//     EndQuery(end)
//     after()  - restore resource states and UAV barrier on the written outputs       (outside the interval)
// Query resolves, CPU waits, PSO creation and uploads are outside every interval.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "D3D12Context.h"

namespace gpu {

struct GpuOperation
{
    std::function<void(ID3D12GraphicsCommandList*)> bind, record, after;
};

struct TickPair
{
    uint64_t start = 0, end = 0;   // raw queue timestamps
};

// batchSize = 1: one command list per operation, submit and wait (the original FSR1 pattern).
// batchSize = N: N individually timestamped operations per command list (the original RAISR/baseline pattern).
// Warmup operations use the same list shape and are discarded. Returns exactly `iterations` pairs.
std::vector<TickPair> CollectTimestamps(D3D12Context& ctx, const GpuOperation& op, uint32_t warmup, uint32_t iterations,
                                        uint32_t batchSize, const std::wstring& marker);

// Same interval contract with a throw on reversed or zero-frequency timestamps.
std::vector<double> TicksToMs(const std::vector<TickPair>& ticks, uint64_t frequencyHz);

}  // namespace gpu
