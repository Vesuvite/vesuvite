// The interface of today (shaders/replace/README.md): table lists t252, starts t253, strides t255, the descriptor heap,
// user data b0. Made to compile to what the shaders were before the conversion; compare.py checks that.
#ifndef LI_INCLUDED
#define LI_INCLUDED

#include "view_heap_layout.hlsli"

#define LI_BIGGEST_OFFSET 2147483584u
#define LI_LAST_LISTED 2097151u

cbuffer LiUserData : register(b0, space0) { uint4 li_user_data[LI_USER_ROWS]; };
ByteAddressBuffer li_table_lists : register(t252, space1);
ByteAddressBuffer li_view_starts : register(t253, space1);
ByteAddressBuffer li_view_strides : register(t255, space1);

// A dword of a table's list: a heap slot, or with bit 31 a place in the graphics heap, in 16 bytes.
struct LiView { uint e; };
// A view that may differ between the lanes of a wave.
struct LiViewNu { uint e; };
struct LiPlace { LiView view; uint at; };

LiView li_make(uint e) { LiView v; v.e = e; return v; }
LiViewNu li_nonuniform(LiView v) { LiViewNu r; r.e = v.e; return r; }
LiViewNu li_nonuniform(LiViewNu v) { return v; }
LiView li_no_view() { return li_make(0u); }
LiPlace li_place(LiView view, uint at) { LiPlace p; p.view = view; p.at = at; return p; }

uint li_user(uint i) { return li_user_data[i >> 2u][i & 3u]; }
#define li_group_base() li_user(LI_GROUP_BASE_WORD)
#define li_quad_mask() li_user(LI_QUAD_MASK_WORD)
#define li_structure_address(p, d) uint2(li_user(LI_STRUCTURE_ADDRESS_##p##_##d), li_user(LI_STRUCTURE_ADDRESS_##p##_##d + 1u))

// The list of the table at root parameter `root` begins at an eighth of the dword the host puts there.
uint li_entry_key(uint root, uint byte)
{
    return min((((li_user(LI_ROOT_WORD + root) + byte) >> 5u) << 2u), LI_BIGGEST_OFFSET);
}
LiView li_entry_by_key(uint key) { return li_make(li_table_lists.Load((key >> 2u) * 4 + 0)); }
LiView li_entry(uint root, uint byte) { return li_entry_by_key(li_entry_key(root, byte)); }
LiView li_heap(uint i) { return li_make(min(i, TITLE_LIMIT)); }
LiView li_heap_tested(uint i) { return li_make(i); }

bool li_placed(LiView v) { return (v.e >> 31u) != 0u; }
LiView li_view(LiView v) { return li_make(min(v.e, NULL_SLOT)); }
LiView li_const_view(LiView v) { return li_make(min((li_placed(v) ? HEAP_VIEW_SLOT : v.e), NULL_SLOT)); }
uint li_listed(uint e) { return (min((min(e, LI_LAST_LISTED) << 2u), LI_BIGGEST_OFFSET) >> 2u) * 4 + 0; }
uint li_start(LiView v) { return li_view_starts.Load(li_listed(v.e)); }
uint li_const_start(LiView v) { return li_placed(v) ? (v.e << 4u) : 0u; }
uint li_any_start(LiView v) { return li_placed(v) ? (v.e << 4u) : li_start(v); }
uint li_stride(LiView v) { return li_view_strides.Load(li_listed(v.e)) & 1073741823u; }
uint li_const_place(LiView v, uint off) { return li_placed(v) ? min((v.e << 4u) + off, LI_BIGGEST_OFFSET) : off; }

uint li_pack(LiView v) { return v.e; }
LiView li_unpack(uint x) { return li_make(x); }
LiView li_half(LiView v) { return v; }  // the host lists the twin itself

bool li_shows_structure(uint i) { return i < TITLE_LIMIT && li_view_starts.Load(i * 4) == 0x80u; }

// LI_LANES_AS_BEFORE: the mark on an index that differs between lanes stays on the index, as it did when it went through
// a function of the shader. Only for the comparison: SPIR-V wants it on the access, which is what the other branch does.
#ifdef LI_LANES_AS_BEFORE
#define LI_RESOURCE(T, name) \
    T li_at_##name(uint i) { T r = ResourceDescriptorHeap[i]; return r; } \
    T li_##name(LiView v) { return li_at_##name(v.e); } \
    T li_##name(LiViewNu v) { return li_at_##name(NonUniformResourceIndex(v.e)); }
ByteAddressBuffer li_buffer_at(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer li_rw_buffer_at(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
ByteAddressBuffer li_buffer(LiView v) { return li_buffer_at(v.e); }
ByteAddressBuffer li_buffer(LiViewNu v) { return li_buffer_at(NonUniformResourceIndex(v.e)); }
RWByteAddressBuffer li_rw_buffer(LiView v) { return li_rw_buffer_at(v.e); }
RWByteAddressBuffer li_rw_buffer(LiViewNu v) { return li_rw_buffer_at(NonUniformResourceIndex(v.e)); }
#else
#define LI_RESOURCE(T, name) \
    T li_##name(LiView v) { T r = ResourceDescriptorHeap[v.e]; return r; } \
    T li_##name(LiViewNu v) { T r = ResourceDescriptorHeap[NonUniformResourceIndex(v.e)]; return r; }
ByteAddressBuffer li_buffer(LiView v) { ByteAddressBuffer r = ResourceDescriptorHeap[v.e]; return r; }
ByteAddressBuffer li_buffer(LiViewNu v) { ByteAddressBuffer r = ResourceDescriptorHeap[NonUniformResourceIndex(v.e)]; return r; }
RWByteAddressBuffer li_rw_buffer(LiView v) { RWByteAddressBuffer r = ResourceDescriptorHeap[v.e]; return r; }
RWByteAddressBuffer li_rw_buffer(LiViewNu v) { RWByteAddressBuffer r = ResourceDescriptorHeap[NonUniformResourceIndex(v.e)]; return r; }
#endif
#define LI_BUFFER(v) li_buffer(v)
#define LI_RW_BUFFER(v) li_rw_buffer(v)

#include "../shapes.hlsli"

#define li_load_literal(v, at, literal) li_load(v, at)
#define li_load_literal2(v, at, literal) li_load2(v, at)
#define li_load_literal3(v, at, literal) li_load3(v, at)
#define li_load_literal4(v, at, literal) li_load4(v, at)
#define li_const_literal(v, at, literal) li_load(v, at)
#define li_const_literal2(v, at, literal) li_load2(v, at)
#define li_const_literal3(v, at, literal) li_load3(v, at)
#define li_const_literal4(v, at, literal) li_load4(v, at)

#define LI_SAMPLER(name, n) SamplerState name : register(s##n, space0);
#define LI_SAMPLER_COMPARISON(name, n) SamplerComparisonState name : register(s##n, space0);
#define li_sampler(name) name
#define li_sampler_comparison(name) name

#define LI_SCENE_REGISTER_0 t248
#define LI_SCENE_REGISTER_1 t249
#define LI_SCENE_REGISTER_2 t250
#define LI_SCENE_REGISTER_3 t251
#define LI_INSTANCES_REGISTER_0 u248
#define LI_INSTANCES_REGISTER_1 u249
#define LI_INSTANCES_REGISTER_2 u250
#define LI_INSTANCES_REGISTER_3 u251
#define LI_SCENE(name, k, p, d) RaytracingAccelerationStructure name : register(LI_SCENE_REGISTER_##k, space1);
#define LI_INSTANCES(name, k, p, d) RWByteAddressBuffer name : register(LI_INSTANCES_REGISTER_##k, space1);
#define LI_POSITIONS(name) RWByteAddressBuffer li_positions : register(u254, space1);
#define LI_COUNTS(name) RWByteAddressBuffer li_counts : register(u252, space1);
#define li_scene(name) name
#define li_instances_load(name, at) (name).Load(at)
#define li_positions_load(at) li_positions.Load(at)
#define li_positions_load2(at) li_positions.Load2(at)
#define li_positions_load3(at) li_positions.Load3(at)
#define li_counts_add(at, x, old) li_counts.InterlockedAdd(at, x, old)

#endif
