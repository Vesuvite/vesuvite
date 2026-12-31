// The new interface, version 1 (records/interface.md): 32-byte records in the title's tables, and push data by a plan.
// records.py puts these in front of the shader:
//   LI_ROOTS(X)          X(root slot, first user dword, words, place) for each root parameter with words
//   LI_PLAN(X)           X(root slot, entry, kind, place) for each plan word. LI_DRAFT instead: the plan is not made yet, and
//                        each word is a read of its own dword of a buffer nobody binds, from which plan.py lists the words
//   LI_PERSISTENT        root slot of the persistent table, 255 if there is none
//   LI_TABLES_IN_MEMORY  bit per root slot: the persistent table, and tables whose words do not fit the stage
// The builder may give LI_PERSISTENT_UNIFORM (the persistent table is a uniform buffer, not read by address) and LI_K_HIGH.
#ifndef LI_INCLUDED
#define LI_INCLUDED

#ifndef LI_K_HIGH
#define LI_K_HIGH 0  // upper word of K, a card address less the title's: 0 on NVIDIA. A plain number
#endif

// vesuvite_gpu_abi::view_record
#define LI_SLOT_BITS 0x000fffffu
#define LI_START_SHIFT 20u
#define LI_START_MASK 15u
#define LI_STRIDE_BITS 0x0007ffffu
#define LI_NUMBERED 0x00080000u  // an image or a ray structure: word 2 is a number, not a size
#define LI_WORD_SIZE 2u
#define LI_WORD_SHAPE 3u
#define LI_WORD_SLOT 4u

#define LI_HEAP_VIEWS 360448u    // places of the view heap
#define LI_NULL_PLACE 6064128u   // seen from the heap: the first record of the table of null records, 0x2b920000

#define LI_HOST_VIEW_HEAP 16u
#define LI_HOST_RAY_COUNTS 32u
#define LI_HOST_POSITIONS 56u

struct LiPush { uint word[64]; };
[[vk::push_constant]] LiPush li_push;
#define LI_PUSH_HOST_BLOCK 0u
#define LI_PUSH_QUAD_MASK 2u
#define LI_PUSH_NO_PLACE 3u  // reserved, 0. What has no place reads it, and records.py refuses a shader that does

// Slot and start of a view, and what else its record says. Parts nothing reads are not loaded.
struct LiView { uint2 address; uint shape; uint where; uint literal_entry; };
struct LiViewNu { uint2 address; uint shape; uint where; uint literal_entry; };
struct LiPlace { LiView view; uint at; };

uint64_t li_address(uint2 a) { return uint64_t(a.x) | (uint64_t(a.y) << 32u); }
// The card address of a place in the title's memory below 4 GiB. With K = 0 nothing is added.
uint64_t li_low_address(uint at)
{
#if LI_K_HIGH
    return li_address(uint2(at, LI_K_HIGH));
#else
    return uint64_t(at);
#endif
}
uint li_word(uint64_t at) { return vk::RawBufferLoad<uint>(at, 4); }

LiViewNu li_nonuniform(LiView v)
{
    LiViewNu r;
    r.address = v.address; r.shape = v.shape; r.where = v.where; r.literal_entry = v.literal_entry;
    return r;
}
LiViewNu li_nonuniform(LiViewNu v) { return v; }
LiView li_no_view() { LiView v; v.address = 0u; v.shape = 0u; v.where = 0u; v.literal_entry = 0u; return v; }
LiPlace li_place(LiView view, uint at) { LiPlace p; p.view = view; p.at = at; return p; }

// Push data. Each place is a sum in which one term at most is not 0; with a literal key it folds to one number.
#define LI_USER_TERM(slot, user, words, at) + select(i - user##u < words##u, at##u + i - user##u - LI_PUSH_NO_PLACE, 0u)
#define LI_ROOT_TERM(slot, user, words, at) + select(root == slot##u, at##u - LI_PUSH_NO_PLACE, 0u)
uint li_user(uint i) { return li_push.word[LI_PUSH_NO_PLACE LI_ROOTS(LI_USER_TERM)]; }
uint li_root(uint root) { return li_push.word[LI_PUSH_NO_PLACE LI_ROOTS(LI_ROOT_TERM)]; }
uint li_group_base() { return 0u; }  // no dispatch is split
uint li_quad_mask() { return li_push.word[LI_PUSH_QUAD_MASK]; }

#define LI_KIND_Slot 1u
#define LI_KIND_Constant 2u
#define LI_KIND_Records 3u
#define LI_KIND_TitleAddress 4u
#define LI_KIND_CardAddress 5u
#define LI_KIND_Shape 7u  // not in the interface: plan.py refuses it
// A key is root slot << 16 | byte in the table. An entry has a code per kind.
uint li_code(uint key, uint kind) { return ((key >> 5u) << 3u) | kind; }
#define LI_PLAN_TERM(slot, entry, kind, at) \
    + select(code == ((((slot##u << 11u) | entry##u) << 3u) | LI_KIND_##kind), at##u + half_ - LI_PUSH_NO_PLACE, 0u)
#ifdef LI_DRAFT
[[vk::binding(0, 9)]] ByteAddressBuffer li_draft;
#endif
uint li_plan_word(uint key, uint kind, uint half_)
{
    uint code = li_code(key, kind);
#ifdef LI_DRAFT
    return li_draft.Load(code * 8u + half_ * 4u);
#else
    return li_push.word[LI_PUSH_NO_PLACE LI_PLAN(LI_PLAN_TERM)];
#endif
}

// OPEN in version 1: how the persistent table is read. Both forms stand in this one function, which gives a word of a record.
#ifdef LI_PERSISTENT_UNIFORM
[[vk::binding(0, 3)]] cbuffer LiPersistent { uint4 li_persistent[2048]; };
#endif
bool li_in_memory(uint key) { return ((LI_TABLES_IN_MEMORY >> (key >> 16u)) & 1u) != 0u; }
uint li_table_word(uint key, uint word)
{
    uint byte = (key & 0xffe0u) + 4u * word;
#ifdef LI_PERSISTENT_UNIFORM
    if ((key >> 16u) == LI_PERSISTENT) return li_persistent[byte >> 4u][(byte >> 2u) & 3u];
#endif
    return li_word(li_low_address(li_root(key >> 16u) + byte));
}

// Literal entries
uint li_entry_word(uint key, uint word, uint kind, uint half_)
{
    if (li_in_memory(key)) return li_table_word(key, word);
    return li_plan_word(key, kind, half_);
}
uint li_entry_key(uint root, uint byte) { return (root << 16u) | byte; }
LiView li_entry_by_key(uint key)
{
    LiView v;
    v.address = uint2(li_entry_word(key, 0u, LI_KIND_Constant, 0u), li_entry_word(key, 1u, LI_KIND_Constant, 1u));
    v.shape = li_entry_word(key, LI_WORD_SHAPE, LI_KIND_Shape, 0u);
    v.where = li_entry_word(key, LI_WORD_SLOT, LI_KIND_Slot, 0u);
    v.literal_entry = 1u;
    return v;
}
LiView li_entry(uint root, uint byte) { return li_entry_by_key(li_entry_key(root, byte)); }

// The view heap at an index in data. Outside it: a null record.
uint2 li_block(uint byte)
{
    uint64_t block = li_address(uint2(li_push.word[LI_PUSH_HOST_BLOCK], li_push.word[LI_PUSH_HOST_BLOCK + 1u]));
    return uint2(li_word(block + byte), li_word(block + byte + 4u));
}
uint li_heap_word(uint i, uint word)
{
    return li_word(li_address(li_block(LI_HOST_VIEW_HEAP)) + 32u * (i < LI_HEAP_VIEWS ? i : LI_NULL_PLACE) + 4u * word);
}
LiView li_heap(uint i)
{
    LiView v = li_no_view();
    v.shape = li_heap_word(i, LI_WORD_SHAPE);
    v.where = li_heap_word(i, LI_WORD_SLOT);
    return v;
}
LiView li_heap_tested(uint i) { return li_heap(i); }
// A slot that shows no ray structure is null in the array of structures: the ray misses.
bool li_shows_structure(uint i) { return i < LI_HEAP_VIEWS; }

// What a view is, read as data: number of records and the title's address, 0 of a null view. The host says it of an entry
// with a plan word. Of a record in memory it is worked out here, where one with a number in word 2 counts as null.
bool li_is_memory(uint size, uint shape) { return size != 0u && (shape & LI_NUMBERED) == 0u; }
uint li_records_of(uint size, uint shape)
{
    return li_is_memory(size, shape) ? size / max(shape & LI_STRIDE_BITS, 1u) : 0u;
}
uint2 li_title_address_of(uint2 address, uint size, uint shape)
{
    return select(li_is_memory(size, shape), uint2(address.x, address.y - uint(LI_K_HIGH)), uint2(0u, 0u));
}
uint li_records(uint root, uint byte)
{
    uint key = li_entry_key(root, byte);
    if (li_in_memory(key)) return li_records_of(li_table_word(key, LI_WORD_SIZE), li_table_word(key, LI_WORD_SHAPE));
    return li_plan_word(key, LI_KIND_Records, 0u);
}
uint2 li_title_address(uint root, uint byte)
{
    uint key = li_entry_key(root, byte);
    if (li_in_memory(key))
        return li_title_address_of(uint2(li_table_word(key, 0u), li_table_word(key, 1u)), li_table_word(key, LI_WORD_SIZE),
                                   li_table_word(key, LI_WORD_SHAPE));
    return uint2(li_plan_word(key, LI_KIND_TitleAddress, 0u), li_plan_word(key, LI_KIND_TitleAddress, 1u));
}
uint li_heap_records(uint i) { return li_records_of(li_heap_word(i, LI_WORD_SIZE), li_heap_word(i, LI_WORD_SHAPE)); }
uint2 li_heap_title_address(uint i)
{
    return li_title_address_of(uint2(li_heap_word(i, 0u), li_heap_word(i, 1u)), li_heap_word(i, LI_WORD_SIZE),
                               li_heap_word(i, LI_WORD_SHAPE));
}

LiView li_view(LiView v) { return v; }
LiView li_const_view(LiView v) { return v; }
uint li_start(LiView v) { return (v.where >> LI_START_SHIFT) & LI_START_MASK; }
uint li_const_start(LiView v) { return li_start(v); }
uint li_any_start(LiView v) { return li_start(v); }
uint li_const_place(LiView v, uint off) { return min(li_start(v) + off, 2147483584u); }
uint li_stride(LiView v) { return v.shape & LI_STRIDE_BITS; }

// A view in group-shared memory keeps slot and start. The address is gone, so its constants are read through the descriptor.
uint li_pack(LiView v) { return v.where; }
LiView li_unpack(uint x) { LiView v = li_no_view(); v.where = x; return v; }
LiView li_half(LiView v) { v.where += 1u; return v; }

#define LI_SLOT(v) ((v).where & LI_SLOT_BITS)
#define LI_ARRAY(T, name, binding_) [[vk::binding(binding_, 0)]] T li_array_##name[];
#define LI_READ(T, name) \
    T li_##name(LiView v) { return li_array_##name[LI_SLOT(v)]; } \
    T li_##name(LiViewNu v) { return li_array_##name[NonUniformResourceIndex(LI_SLOT(v))]; }
#define LI_RESOURCE(T, name) LI_ARRAY(T, name, LI_BINDING_##name) LI_READ(T, name)

#define LI_BINDING_Texture1D_float4 0
#define LI_BINDING_Texture2D_float4 0
#define LI_BINDING_Texture2D_uint4 0
#define LI_BINDING_Texture2DArray_float4 0
#define LI_BINDING_Texture3D_float4 0
#define LI_BINDING_Texture3D_uint4 0
#define LI_BINDING_TextureCube_float4 0
#define LI_BINDING_RWTexture2D_float 1
#define LI_BINDING_RWTexture2D_float4 1
#define LI_BINDING_RWTexture2D_uint 1
#define LI_BINDING_RWTexture2D_uint4 1
#define LI_BINDING_RWTexture3D_float4 1
#define LI_BINDING_RWTexture3D_uint 1
#define LI_BINDING_RWTexture3D_uint4 1
#define LI_BINDING_Buffer_float4 3
#define LI_BINDING_Buffer_int4 3
#define LI_BINDING_Buffer_uint 3
#define LI_BINDING_Buffer_uint4 3
#define LI_BINDING_RaytracingAccelerationStructure 5
#define LI_BINDING_RWBuffer_float 6
#define LI_BINDING_RWBuffer_float4 6
#define LI_BINDING_RWBuffer_uint4 6

LI_ARRAY(ByteAddressBuffer, buffers, 2)
LI_ARRAY(RWByteAddressBuffer, rw_buffers, 2)
#define LI_BUFFER(v) li_buffer(v)
#define LI_RW_BUFFER(v) li_rw_buffer(v)
ByteAddressBuffer li_buffer(LiView v) { return li_array_buffers[LI_SLOT(v)]; }
ByteAddressBuffer li_buffer(LiViewNu v) { return li_array_buffers[NonUniformResourceIndex(LI_SLOT(v))]; }
RWByteAddressBuffer li_rw_buffer(LiView v) { return li_array_rw_buffers[LI_SLOT(v)]; }
RWByteAddressBuffer li_rw_buffer(LiViewNu v) { return li_array_rw_buffers[NonUniformResourceIndex(LI_SLOT(v))]; }

#include "../shapes.hlsli"

// Buffers with a size keep the check of their descriptor at any offset.
#define li_load_literal(v, at, literal) li_load(v, at)
#define li_load_literal2(v, at, literal) li_load2(v, at)
#define li_load_literal3(v, at, literal) li_load3(v, at)
#define li_load_literal4(v, at, literal) li_load4(v, at)

// Constants at a literal offset. Of a literal entry: by address, as a whole row and without a check. The host passes a padded
// copy of a view that ends before the last literal byte, so what lies past the end is 0, as on the console. Of any other
// view: through the descriptor, since the host cannot check a view it does not know.
#define LI_CONSTANTS(V) \
    uint li_const_literal(V v, uint at, uint literal) \
    { \
        if (v.literal_entry == 0u) return li_load(v, at); \
        return vk::RawBufferLoad<uint4>(li_address(v.address) + (literal & ~15u), 16)[(literal >> 2u) & 3u]; \
    } \
    uint2 li_const_literal2(V v, uint at, uint literal) \
    { \
        return uint2(li_const_literal(v, at, literal), li_const_literal(v, at + 4u, literal + 4u)); \
    } \
    uint3 li_const_literal3(V v, uint at, uint literal) \
    { \
        return uint3(li_const_literal2(v, at, literal), li_const_literal(v, at + 8u, literal + 8u)); \
    } \
    uint4 li_const_literal4(V v, uint at, uint literal) \
    { \
        return uint4(li_const_literal2(v, at, literal), li_const_literal2(v, at + 8u, literal + 8u)); \
    }
LI_CONSTANTS(LiView)
LI_CONSTANTS(LiViewNu)

// Static samplers, embedded: set 1 for the first stage, set 2 for the pixel stage.
#define LI_SAMPLER(name, n) [[vk::binding(n, LI_SAMPLER_SET)]] SamplerState name;
#define LI_SAMPLER_COMPARISON(name, n) [[vk::binding(n, LI_SAMPLER_SET)]] SamplerComparisonState name;
#define li_sampler(name) name
#define li_sampler_comparison(name) name

// A structure view: its slot. As data it has the title's address and the card's address of its instance table, both plan
// words: a table in memory does not say them, so such an entry there is refused. Both are 0 for a null view. The instance
// table is read only after a hit, and a null view has none.
#define LI_SCENE(name, k, p, d) RaytracingAccelerationStructure li_scene_##name() \
    { return li_RaytracingAccelerationStructure(li_entry(p, 4u * d)); }
#define li_scene(name) li_scene_##name()
uint2 li_structure_address(uint root, uint dword)
{
    uint key = li_entry_key(root, 4u * dword);
    return uint2(li_plan_word(key, LI_KIND_TitleAddress, 0u), li_plan_word(key, LI_KIND_TitleAddress, 1u));
}
#define LI_INSTANCES(name, k, p, d) static const uint name = (p##u << 16u) | (4u * d##u);
uint li_instances_load(uint key, uint at)
{
    return li_word(li_address(uint2(li_plan_word(key, LI_KIND_CardAddress, 0u), li_plan_word(key, LI_KIND_CardAddress, 1u))) + at);
}
#define LI_POSITIONS(name)
uint li_positions_load(uint at) { return li_word(li_address(li_block(LI_HOST_POSITIONS)) + at); }
uint2 li_positions_load2(uint at) { return uint2(li_positions_load(at), li_positions_load(at + 4u)); }
uint3 li_positions_load3(uint at) { return uint3(li_positions_load2(at), li_positions_load(at + 8u)); }
#define LI_COUNTS(name)
void li_counts_add(uint at, uint x, out uint old)
{
    vk::BufferPointer<uint, 4> place = vk::BufferPointer<uint, 4>(li_address(li_block(LI_HOST_RAY_COUNTS)) + at);
    InterlockedAdd(place.Get(), x, old);
}

#endif
