# Cooperative Tile Loading

**Generated:** 2026-12-10
**Required by:** phase6.md §54

---

## Section 1: Overview

Cooperative tile loading distributes the work of filling `groupshared` memory across all threads in the group. All threads participate. No thread is idle during the loading stage.

**Strategy:** Linear strided loading (L0). Each thread uses `SV_GroupIndex` as its linear thread index. The thread iterates over tile elements in strides of `GROUP_X * GROUP_Y`, starting at its own index.

**Invariant:** Every element in the shared tile is written exactly once before the barrier.

---

## Section 2: Loading Schedule

### 8×8 Thread Group, halo=2 (12×12 = 144 element tile)

| Parameter | Value |
|---|---|
| Total threads | 64 |
| Total tile elements | 144 |
| Elements per thread (minimum) | 2 |
| Elements per thread (maximum) | 3 |
| Threads loading 2 elements | 48 (indices 32–63 in final stride — exact split depends on 144 mod 64 = 16; threads 0–15 load 3 elements, threads 16–63 load 2 elements) |
| Threads loading 3 elements | 16 (indices 0–15) |

**Loading loop:**

```hlsl
for (uint i = groupIndex; i < TILE_W * TILE_H; i += GROUP_X * GROUP_Y)
{
    uint tileX = i % TILE_W;
    uint tileY = i / TILE_W;
    // compute source coordinate and store to SharedLuma[i]
}
```

For 8×8 / 144: threads 0–15 execute the loop 3 times (i=0..15, 64..79, 128..143); threads 16–63 execute 2 times (i=16..63, 80..127).

### Other Group Sizes (halo=2)

| Group | Threads | Tile | Elements | Min/Max per Thread |
|---|---|---|---|---|
| 8×8 | 64 | 12×12 | 144 | 2 / 3 |
| 16×8 | 128 | 20×12 | 240 | 1 / 2 |
| 8×16 | 128 | 12×20 | 240 | 1 / 2 |
| 16×16 | 256 | 20×20 | 400 | 1 / 2 |

For 128-thread groups and 240-element tiles: 240/128 = 1.875 — 112 threads load 2 elements, 16 threads load 1 element. For 256-thread groups and 400-element tiles: 400/256 = 1.5625 — 144 threads load 2 elements, 112 threads load 1 element.

---

## Section 3: Coordinate Arithmetic

**All intermediate coordinates must be SIGNED before clamping.** Subtracting the halo from an unsigned coordinate produces wrap-around for border groups.

```hlsl
int2 groupOrigin = int2(groupID.xy) * int2(GROUP_X, GROUP_Y);

// tileX, tileY are unsigned indices into the TILE_W × TILE_H tile
int2 srcCoord = groupOrigin + int2(tileX, tileY) - int2(HALO, HALO);

// Clamp to valid image range BEFORE indexing InputTexture
srcCoord = clamp(srcCoord, int2(0, 0), int2(InputWidth - 1, InputHeight - 1));

float4 rgba = InputTexture[srcCoord];
SharedLuma[i] = dot(rgba.rgb, float3(0.2126, 0.7152, 0.0722));
```

**Rule:** Never subtract halo from an unsigned coordinate. Cast to `int2` first. The clamp is always applied to signed coordinates.

---

## Section 4: Partial Thread Groups

Groups at image edges have output threads that map to output pixels outside the image bounds. Dispatch rounds up to cover the full image:

```
dispatchX = (imageWidth  + GROUP_X - 1) / GROUP_X
dispatchY = (imageHeight + GROUP_Y - 1) / GROUP_Y
```

Cooperative tile loading at edge groups loads from clamped positions (Section 3). Threads whose output pixel is outside the image bounds should early-exit **after** the loading barrier, not before. This ensures all threads participate in the cooperative load.

```hlsl
// CORRECT: participate in load, then early-exit
[numthreads(GROUP_X, GROUP_Y, 1)]
void main(uint3 dtID : SV_DispatchThreadID, uint groupIndex : SV_GroupIndex, ...)
{
    // --- Cooperative load stage ---
    for (uint i = groupIndex; i < TILE_SIZE; i += GROUP_X * GROUP_Y)
    {
        // ... load SharedLuma[i]
    }
    GroupMemoryBarrierWithGroupSync();

    // --- Early exit after barrier ---
    if (dtID.x >= OutputWidth || dtID.y >= OutputHeight)
        return;

    // --- Per-thread computation ---
    // ...
}
```

**Incorrect pattern (do not use):**
```hlsl
// WRONG: early-return before load skips participation in cooperative stage
if (dtID.x >= OutputWidth || dtID.y >= OutputHeight) return;  // BAD
```

---

## Section 5: Synchronization Requirements

| Rule | Description |
|---|---|
| After every cooperative load stage | `GroupMemoryBarrierWithGroupSync()` must be called |
| Group-uniform execution | The barrier must be reached by all threads. It must not be inside a conditional branch that some threads skip. |
| Count of barriers | G1: 1, G2: 1, G3: 2, G4: 2, G5: 3 |
| No barriers in G0 | G0 uses no groupshared memory and requires no barrier |

**HLSL compiler warning:** The DXC compiler (and PIX) will warn or error on barriers inside non-uniform control flow. Ensure all barriers are outside `if` blocks that might not execute uniformly.

---

## Section 6: CPU-Side Verification

The loading strategy is verified by CPU simulation before GPU execution. Test suite covers:

| Test Case | Verification |
|---|---|
| Coverage | Every tile element [0, TILE_W×TILE_H) is written exactly once |
| No duplicates | No index is written more than once |
| Correct clamping | For border groups, clamped coordinates match expected clamp(coord, 0, dim-1) |
| Load count per thread | Each thread writes ceil(TILE_SIZE / THREADS) or floor(TILE_SIZE / THREADS) elements |
| Image size 1×1 | All tile elements clamp to (0,0) |
| Image size 1920×1080 | Last group at bottom-right loads only from valid clamped positions |
| Arbitrary image sizes | Test sweep from 1×1 to 1920×1080 in irregular steps |

CPU simulation instantiates the loading loop logic in C++ with the same signed-coordinate arithmetic. Outputs a coverage bitmap per tile. All tests must pass before proceeding to GPU compilation.
