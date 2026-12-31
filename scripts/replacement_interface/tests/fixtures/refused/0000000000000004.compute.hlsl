// expect ('9', '0') at
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView result = li_view(li_entry(1u, 0u));
    li_rw_store(result, li_start(result), li_load(li_view(li_entry(1u, id.x * 32u)), 0u));
}
