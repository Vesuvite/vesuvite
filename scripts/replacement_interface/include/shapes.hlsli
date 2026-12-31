// The li_ functions that are the same text for every interface: one per resource type the shaders read a view as.
// The interface gives LI_RESOURCE(T, name).
#ifndef LI_SHAPES_INCLUDED
#define LI_SHAPES_INCLUDED

LI_RESOURCE(Texture1D<float4>, Texture1D_float4)
LI_RESOURCE(Texture2D<float4>, Texture2D_float4)
LI_RESOURCE(Texture2D<uint4>, Texture2D_uint4)
LI_RESOURCE(Texture2DArray<float4>, Texture2DArray_float4)
LI_RESOURCE(Texture3D<float4>, Texture3D_float4)
LI_RESOURCE(Texture3D<uint4>, Texture3D_uint4)
LI_RESOURCE(TextureCube<float4>, TextureCube_float4)
LI_RESOURCE(RWTexture2D<float>, RWTexture2D_float)
LI_RESOURCE(RWTexture2D<float4>, RWTexture2D_float4)
LI_RESOURCE(RWTexture2D<uint>, RWTexture2D_uint)
LI_RESOURCE(RWTexture2D<uint4>, RWTexture2D_uint4)
LI_RESOURCE(RWTexture3D<float4>, RWTexture3D_float4)
LI_RESOURCE(RWTexture3D<uint>, RWTexture3D_uint)
LI_RESOURCE(RWTexture3D<uint4>, RWTexture3D_uint4)
LI_RESOURCE(Buffer<float4>, Buffer_float4)
LI_RESOURCE(Buffer<int4>, Buffer_int4)
LI_RESOURCE(Buffer<uint>, Buffer_uint)
LI_RESOURCE(Buffer<uint4>, Buffer_uint4)
LI_RESOURCE(RWBuffer<float>, RWBuffer_float)
LI_RESOURCE(RWBuffer<float4>, RWBuffer_float4)
LI_RESOURCE(RWBuffer<uint4>, RWBuffer_uint4)
LI_RESOURCE(RaytracingAccelerationStructure, RaytracingAccelerationStructure)

// Raw buffers. `at` is a byte offset in the descriptor, start included; `literal` the same place from the view's start.
#define LI_RAW(V) \
    uint li_load(V v, uint at) { return LI_BUFFER(v).Load(at); } \
    uint2 li_load2(V v, uint at) { return LI_BUFFER(v).Load2(at); } \
    uint3 li_load3(V v, uint at) { return LI_BUFFER(v).Load3(at); } \
    uint4 li_load4(V v, uint at) { return LI_BUFFER(v).Load4(at); } \
    uint li_rw_load(V v, uint at) { return LI_RW_BUFFER(v).Load(at); } \
    uint2 li_rw_load2(V v, uint at) { return LI_RW_BUFFER(v).Load2(at); } \
    uint3 li_rw_load3(V v, uint at) { return LI_RW_BUFFER(v).Load3(at); } \
    uint4 li_rw_load4(V v, uint at) { return LI_RW_BUFFER(v).Load4(at); } \
    void li_rw_store(V v, uint at, uint x) { LI_RW_BUFFER(v).Store(at, x); } \
    void li_rw_store2(V v, uint at, uint2 x) { LI_RW_BUFFER(v).Store2(at, x); } \
    void li_rw_store3(V v, uint at, uint3 x) { LI_RW_BUFFER(v).Store3(at, x); } \
    void li_rw_store4(V v, uint at, uint4 x) { LI_RW_BUFFER(v).Store4(at, x); } \
    void li_rw_InterlockedAdd(V v, uint at, uint x, out uint old) { LI_RW_BUFFER(v).InterlockedAdd(at, x, old); } \
    void li_rw_InterlockedMax(V v, uint at, uint x, out uint old) { LI_RW_BUFFER(v).InterlockedMax(at, x, old); }

LI_RAW(LiView)
LI_RAW(LiViewNu)

#endif
