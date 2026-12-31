// expect a load by address
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView result = li_view(li_entry(1u, 0u));
    li_rw_store(result, li_start(result), li_word(li_address(uint2(li_user(6u), li_user(7u)))));
}
