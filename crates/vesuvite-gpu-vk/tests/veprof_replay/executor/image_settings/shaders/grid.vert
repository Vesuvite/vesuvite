#version 460
layout(push_constant) uniform P { uvec2 cells; float base_z; float step_z; float noise; uint order; } p;
layout(location = 0) out vec2 uv;
layout(location = 1) flat out uint layer;
invariant gl_Position;
const vec2 CORNER[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(0, 1), vec2(1, 0), vec2(1, 1));
void main() {
    uint cell = uint(gl_VertexIndex) / 6u;
    vec2 at = vec2(cell % p.cells.x, cell / p.cells.x) + CORNER[gl_VertexIndex % 6];
    uv = at / vec2(p.cells);
    layer = (p.order >> (4u * (uint(gl_InstanceIndex) & 7u))) & 15u;
    float bump = 0.004 * sin(uv.x * 40.0 + float(layer)) * cos(uv.y * 25.0);
    gl_Position = vec4(uv * 2.0 - 1.0, p.base_z + p.step_z * float(layer) + bump, 1.0);
}
