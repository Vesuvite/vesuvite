#version 460
#extension GL_GOOGLE_include_directive : require
#include "probe.glsl"

layout(location = 0) flat out uvec2 turn_and_word;

void main() {
    turn_and_word = uvec2(gl_InstanceIndex, pc.w[9]);
    gl_Position = vec4(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0, 0.5, 1.0);
}
