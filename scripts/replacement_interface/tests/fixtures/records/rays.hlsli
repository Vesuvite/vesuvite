// The rays both forms of rays.hlsl trace: GRID x GRID straight ones over the scene, all but the last column tilted by the same
// amount. RAY_ROWS dwords each: what was hit, the bits of the distance, and of the place in the triangle.
#define RAY_GRID 32u
#define RAY_WORDS 4u

uint4 trace(RaytracingAccelerationStructure scene, uint2 at)
{
    RayDesc ray;
    ray.Origin = float3((float2(at) + 0.37f) * 0.5f, -8.0f);
    ray.Direction = float3(at.x == RAY_GRID - 1u ? 0.0f : 0.125f, 0.0625f, 1.0f);
    ray.TMin = 0.0f;
    ray.TMax = 64.0f;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(scene, 0u, 0xffu, ray);
    query.Proceed();
    if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
        return uint4(0u, 0u, 0u, 0u);
    float2 place = query.CommittedTriangleBarycentrics();
    return uint4(1u | query.CommittedInstanceID() << 8u | query.CommittedPrimitiveIndex() << 16u, asuint(query.CommittedRayT()), asuint(place));
}
