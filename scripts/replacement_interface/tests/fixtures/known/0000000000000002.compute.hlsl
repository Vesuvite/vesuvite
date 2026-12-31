// The forms of the shaders written by hand: views in structs, offsets through functions.
#include "view_heap_layout.hlsli"
#define P precise
cbuffer UserData : register(b0, space0) { uint4 ud[2]; };
ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
static const uint MAX_BYTE = 2147483584u;
static uint table0;
groupshared uint shared_words[4];

uint entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }
uint tbl_b(uint b) { return entry(ud[1].y, b); }
struct Cbv { uint slot; uint base; };
Cbv cbv(uint e)
{
    Cbv c;
    bool placed = (e >> 31u) != 0u;
    c.slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    c.base = placed ? (e << 4u) : 0u;
    return c;
}
uint cbv_u(Cbv c, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[c.slot];
    return b.Load((min(c.base + off, MAX_BYTE) >> 2u) << 2u);
}
uint cbv_row(Cbv c, uint row) { ByteAddressBuffer b = ResourceDescriptorHeap[c.slot]; return b.Load((min(c.base + (row << 4u), MAX_BYTE) >> 2u) << 2u); }
float cbv_f(Cbv c, uint off) { P float x = asfloat(cbv_u(c, off)) * 3.0f; return x; }
uint shifted(uint slot, uint off) { uint s = view_shifts.Load(min(slot, 2097151u) * 4u); uint b = off + s; return b < s ? off : b; }

uint first_form(uint x) { return x + 1u; }
#if VSV_FIRST_FORM
#define NEXT(x) first_form(x)
#else
#define NEXT(x) ((x) + 2u)
#endif

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    table0 = ud[1].x;
    Cbv c = cbv(tbl_b(0xc0u));
    shared_words[0] = min(entry(table0, 0x40u), NULL_SLOT);
    shared_words[1] = id.x;
    uint x = cbv_u(c, 0x90u) + cbv_u(c, id.x * 4u) + asuint(cbv_f(c, 0x18u)) + cbv_row(c, 5u) + cbv_u(c, 0x52u);
    uint s = min(tbl_b(0x20u), NULL_SLOT);
    ByteAddressBuffer raw = ResourceDescriptorHeap[s];
    x += raw.Load(shifted(s, 8u));
    Texture2D<uint4> t = ResourceDescriptorHeap[shared_words[0]];
    RWBuffer<uint4> list = ResourceDescriptorHeap[min(tbl_b(0x80u), NULL_SLOT)];
    list[shared_words[1]] = t.Load(int3(id.xy, 0)).x + NEXT(x);
}
