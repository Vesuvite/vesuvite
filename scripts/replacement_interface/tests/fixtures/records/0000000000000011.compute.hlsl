// More entries than a stage of the first kind holds: 13 slots of table 1, 12 of table 2 with constants, 3 of table 3.
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"

uint sum(uint root, uint count)
{
    uint x = 0u;
    [unroll] for (uint i = 0u; i < count; ++i) { LiView v = li_view(li_entry(root, i * 32u)); x += li_load(v, li_start(v)); }
    return x;
}

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView result = li_view(li_entry(1u, 0u));
    LiView b = li_const_view(li_entry(2u, 384u));
    li_rw_store(result, li_start(result), sum(1u, 13u) + sum(2u, 12u) + sum(3u, 3u));
    li_rw_store(result, li_start(result) + 4u, li_const_literal(b, li_const_start(b) + 36u, 36u));
}
