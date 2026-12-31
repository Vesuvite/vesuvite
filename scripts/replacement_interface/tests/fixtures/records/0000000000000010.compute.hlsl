// Each way to read a view as constants or as data, from a transient table (root slot 1), the persistent table (0) and the view
// heap. Every result goes to its own dword of the buffer at entry 0 of table 1.
#define LI_SAMPLER_SET 1
#include "replacement_interface.hlsli"

LI_INSTANCES(structures, 0, 1, 24)

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    LiView result = li_view(li_entry(1u, 0u));
#define OUT(i, x) li_rw_store(result, li_start(result) + 4u * i, x);
    uint computed = id.x * 4u;
    // entries of the transient table: 1 a buffer, 2 constants, 3 a ray structure
    LiView a = li_view(li_entry(1u, 32u));
    OUT(0u, li_records(1u, 32u))
    OUT(1u, li_title_address(1u, 32u).x)
    OUT(2u, li_title_address(1u, 32u).y)
    OUT(3u, li_load_literal(a, li_start(a) + 8u, 8u))
    LiView b = li_const_view(li_entry(1u, 64u));
    OUT(4u, li_const_literal(b, li_const_start(b) + 20u, 20u))
    OUT(5u, li_load(b, li_const_start(b) + computed))
    uint2 title = li_structure_address(1, 24);
    OUT(6u, title.x)
    OUT(7u, title.y)
    if (title.x != 0u) { OUT(8u, li_instances_load(structures, computed + 48u)) }
    // entries of the persistent table: 5 a buffer, 6 constants
    LiView c = li_view(li_entry(0u, 160u));
    OUT(9u, li_records(0u, 160u))
    OUT(10u, li_title_address(0u, 160u).x)
    OUT(11u, li_title_address(0u, 160u).y)
    OUT(12u, li_load_literal(c, li_start(c) + 8u, 8u))
    LiView d = li_const_view(li_entry(0u, 192u));
    OUT(13u, li_const_literal(d, li_const_start(d) + 20u, 20u))
    OUT(14u, li_load(d, li_const_start(d) + computed))
    // the view heap at an index in the title's constants
    uint i = li_user(6u);
    LiView e = li_view(li_heap(i));
    OUT(15u, li_heap_records(i))
    OUT(16u, li_heap_title_address(i).x)
    OUT(17u, li_heap_title_address(i).y)
    OUT(18u, li_load(e, li_start(e) + li_user(7u) * li_stride(e)))
    LiView f = li_const_view(li_heap(i));
    OUT(19u, li_const_literal(f, li_const_start(f) + 20u, 20u))
    OUT(20u, li_group_base())
}
