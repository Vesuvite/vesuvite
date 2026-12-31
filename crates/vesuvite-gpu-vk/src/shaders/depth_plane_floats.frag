// Build: glslangValidator -V --target-env vulkan1.3 -S frag depth_plane_floats.frag -o depth_plane_floats.frag.spv
#version 460
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 0, binding = 0) uniform texture2DArray twin;

void main() {
    gl_FragDepth = texelFetch(twin, ivec3(ivec2(gl_FragCoord.xy), 0), 0).x;
}
