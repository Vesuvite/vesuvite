// Three ray structures of one table, traced as the replacements do: entries 0, 1 and 3 of root slot 1, the result in entry 2.
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"
#include "rays.hlsli"

LI_SCENE(first, 0, 1, 0)
LI_SCENE(second, 1, 1, 8)
LI_SCENE(third, 2, 1, 24)

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView result = li_view(li_entry(1u, 64u));
    uint ray = id.y * RAY_GRID + id.x;
    uint4 seen[3] = {trace(li_scene(first), id.xy), trace(li_scene(second), id.xy), trace(li_scene(third), id.xy)};
    for (uint scene = 0u; scene < 3u; scene++)
        li_rw_store4(result, li_start(result) + 4u * RAY_WORDS * (scene * RAY_GRID * RAY_GRID + ray), seen[scene]);
}
