// The forms of the generated shaders.
#include "view_heap_layout.hlsli"

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
ByteAddressBuffer view_strides : register(t255, space1);
cbuffer _36_38 : register(b0, space0)
{
    float4 _38_m0[4] : packoffset(c0);
};
SamplerState _61 : register(s0, space0);
uniform RaytracingAccelerationStructure _32 : register(t248, space1);

#ifdef __spirv__
Buffer<uint4> heap_Buffer_float4(uint i) { Buffer<uint4> r = ResourceDescriptorHeap[i]; return r; }
#else
Buffer<float4> heap_Buffer_float4(uint i) { Buffer<float4> r = ResourceDescriptorHeap[i]; return r; }
#endif
ByteAddressBuffer heap_ByteAddressBuffer(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer heap_RWByteAddressBuffer(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> heap_Texture2D_float4(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }
static RayQuery<RAY_FLAG_FORCE_OPAQUE> _241;

bool candidate(uint a0, uint row)
{
    uint b4 = asuint(asfloat(table_lists.Load<uint>((a0 >> 2u) * 4 + 0)));
    uint b5 = min(b4, NULL_SLOT);
    uint b6 = asuint(asfloat(view_shifts.Load<uint>((min((min(b4, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    uint b9 = row * 116u;
    uint b10 = b9 + b6;
    return 0u == (32u & asuint(asfloat(heap_ByteAddressBuffer(b5).Load<uint>((min(((b10 < b6) ? b9 : b10), 2147483584u) >> 2u) * 4 + 0))));
}

void comp_main(uint3 id, uint lane)
{
    uint4 _51 = asuint(_38_m0[1u]);
    uint4 _52 = asuint(_38_m0[3u]);
    uint _64 = _51.y;
    uint _67 = ((id.x + _52.x) << 5u) + lane;
    uint _70 = asuint(heap_Buffer_float4(min(asuint(asfloat(table_lists.Load<uint>((min((((_64 + 64u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0))), NULL_SLOT)).Load(min(_67, 134217727u)).x);
    // a raw buffer at a literal and a computed offset
    uint _113 = asuint(asfloat(table_lists.Load<uint>((min((((_51.x + 160u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    uint _114 = min(_113, NULL_SLOT);
    uint _125 = asuint(asfloat(view_shifts.Load<uint>((min((min(_113, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    uint _126 = 1420u + _125;
    uint _127 = _70 * 512u;
    uint _128 = _127 + _125;
    uint _130 = asuint(asfloat(heap_ByteAddressBuffer(_114).Load<uint>((min(((_126 < _125) ? 1420u : _126), 2147483584u) >> 2u) * 4 + 0)));
    uint _131 = asuint(asfloat(heap_ByteAddressBuffer(_114).Load<uint>((min(((_128 < _125) ? _127 : _128), 2147483584u) >> 2u) * 4 + 0)));
    // constants
    uint _146 = asuint(asfloat(table_lists.Load<uint>((min((((_64 + 224u) >> 5u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    bool _149 = (_146 >> 31u) != 0u;
    uint _154 = min((_149 ? HEAP_VIEW_SLOT : _146), NULL_SLOT);
    uint _169 = heap_ByteAddressBuffer(_154).Load<uint>(((min(((_149 ? (_146 << 4u) : 0u) + 16u), 2147483584u) >> 2u) + 1u) * 4 + 0);
    // a texture picked by data, per lane, and the title address of a structure that only dead code reads
    uint _205 = _52.w;
    uint _209 = min((_205 + _131), NULL_SLOT);
    float4 _215 = heap_Texture2D_float4(NonUniformResourceIndex(min(min(((_131 << 5u) >> 5u), TITLE_LIMIT), NULL_SLOT))).SampleLevel(_61, float2(0.5f, 0.5f), 0.0f);
    uint _220 = 256u * (asuint(asfloat(view_strides.Load<uint>((min((min(_113, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0))) & 1073741823u);
    uint _300 = _52.y & 4294967040u;
    uint _400;
    if (_70 > 3u)
    {
        _400 = _300;
    }
    RayDesc ray = {float3(0.0f, 0.0f, 0.0f), 0.0f, float3(0.0f, 0.0f, 1.0f), asfloat(_130)};
    _241.TraceRayInline(_32, 17u, 213u, ray);
    while (_241.Proceed())
    {
    }
    uint _500 = min((((_64 + 32u) >> 5u) << 2u), 2147483584u);
    bool _501 = candidate(_500, _70);
    uint _600 = asuint(asfloat(table_lists.Load<uint>((_500 >> 2u) * 4 + 0)));
    uint _601 = asuint(asfloat(view_shifts.Load<uint>((min((min(_600, 2097151u) << 2u), 2147483584u) >> 2u) * 4 + 0)));
    uint _602 = _67 * 8u + _601;
    heap_RWByteAddressBuffer(min(_600, NULL_SLOT)).Store<uint>((min(_602, 2147483584u) >> 2u) * 4 + 0, _169 + _220 + asuint(_215.x) + _52.z + uint(_501) + _241.CommittedStatus());
}

[numthreads(32, 1, 1)]
void main(uint3 id : SV_GroupID, uint lane : SV_GroupIndex)
{
    comp_main(id, lane);
}
