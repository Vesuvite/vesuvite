#ifndef VSV_RT_POSITIONS_INCLUDED
#define VSV_RT_POSITIONS_INCLUDED

#if defined(VSV_RT_POSITION_FETCH) && VSV_RT_POSITION_FETCH && defined(__spirv__)
#define VSV_USE_RT_POSITION_FETCH 1
#else
#define VSV_USE_RT_POSITION_FETCH 0
#endif

#if VSV_USE_RT_POSITION_FETCH

typedef float3 vesuvite_rt_tri_verts[3];

struct vesuvite_rt_tri_positions
{
    bool valid;
    float3 v[3];
};

// SPIR-V RayQueryPositionFetchKHR (5391) + OpRayQueryGetIntersectionTriangleVertexPositionsKHR (5340).
[[vk::ext_capability(5391)]]
[[vk::ext_extension("SPV_KHR_ray_tracing_position_fetch")]]
[[vk::ext_instruction(5340)]]
vesuvite_rt_tri_verts vesuvite_rq_committed_tri_positions(
    [[vk::ext_reference]] RayQuery<RAY_FLAG_CULL_BACK_FACING_TRIANGLES> rq,
    uint intersection);

vesuvite_rt_tri_positions vesuvite_rt_tri_make(vesuvite_rt_tri_verts verts)
{
    vesuvite_rt_tri_positions t;
    t.valid = true;
    t.v = verts;
    return t;
}

#define RT_TRI_DECL(tri) vesuvite_rt_tri_positions tri = (vesuvite_rt_tri_positions)0
#define RT_TRI_CAPTURE(tri, rq, instances) (tri) = vesuvite_rt_tri_make(vesuvite_rq_committed_tri_positions((rq), 1u))
#define RT_TRI_HAS(tri) ((tri).valid)
#define RT_TRI_WORD(tri, vert, comp) asuint((tri).v[vert][comp])
#define RT_TRI_LOAD3(tri, vert) asuint((tri).v[vert])

#else

#define RT_TRI_DECL(tri) uint tri = RT_NONE
#define RT_TRI_CAPTURE(tri, rq, instances) tri = rt_triangle((instances).Load(4u * (rq).CommittedInstanceIndex()), (rq).CommittedGeometryIndex(), (rq).CommittedPrimitiveIndex())
#define RT_TRI_HAS(tri) ((tri) != RT_NONE)
#define RT_TRI_WORD(tri, vert, comp) rt_pool.Load((tri) + 12u * (vert) + 4u * (comp))
#define RT_TRI_LOAD3(tri, vert) rt_pool.Load3((tri) + 12u * (vert))

#endif

#endif
