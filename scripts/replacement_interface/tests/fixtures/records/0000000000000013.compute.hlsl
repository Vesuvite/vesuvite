// Three ray structures picked from the view heap by numbers in data, as CS_TraceShadowRays_* pick a light's: the numbers stand in the buffer of entry 0 of root slot 1, in bits 0 to 23; the result goes to entry 2.
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"
#include "rays.hlsli"

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView lights = li_view(li_entry(1u, 0u));
    LiView result = li_view(li_entry(1u, 64u));
    uint ray = id.y * RAY_GRID + id.x;
    for (uint scene = 0u; scene < 3u; scene++)
    {
        uint pick = li_load(lights, li_start(lights) + 4u * scene) & 16777215u;
        uint4 seen = uint4(0xffffffffu, 0u, 0u, 0u);
        if (li_shows_structure(pick))
            seen = trace(li_RaytracingAccelerationStructure(li_heap_tested(pick)), id.xy);
        li_rw_store4(result, li_start(result) + 4u * RAY_WORDS * (scene * RAY_GRID * RAY_GRID + ray), seen);
    }
}
