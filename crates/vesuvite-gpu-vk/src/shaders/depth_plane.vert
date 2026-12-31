// Build: glslangValidator -V --target-env vulkan1.3 -S vert depth_plane.vert -o depth_plane.vert.spv
#version 460

void main() {
    uint i = uint(gl_VertexIndex);
    gl_Position = vec4(float(i & 1u) * 4.0 - 1.0, float(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
