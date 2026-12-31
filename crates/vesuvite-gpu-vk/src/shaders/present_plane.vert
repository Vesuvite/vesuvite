// Build: glslangValidator -V --target-env vulkan1.3 -S vert present_plane.vert -o present_plane.vert.spv
#version 460

layout(location = 0) out vec2 out_uv;

void main() {
    uint i = uint(gl_VertexIndex);
    out_uv = vec2(float(i & 1u), float(i >> 1u)) * 2.0;
    gl_Position = vec4(out_uv.x * 2.0 - 1.0, out_uv.y * 2.0 - 1.0, 0.0, 1.0);
}
