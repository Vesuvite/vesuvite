// expect 10: a load of table_lists in a form that is not known
#include "view_heap_layout.hlsli"
cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
RWByteAddressBuffer keep : register(u254, space1);
ByteAddressBuffer raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
[numthreads(1, 1, 1)] void main(uint3 id : SV_GroupID) {
    RWByteAddressBuffer o = ResourceDescriptorHeap[min(table_lists.Load(((ud[1].x + 32u) >> 5u) << 2u), NULL_SLOT)];
    o.Store(0u, table_lists.Load(id.x));
}
