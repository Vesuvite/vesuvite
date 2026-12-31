#version 460
#extension GL_GOOGLE_include_directive : require
#include "scene_first.glsl"

layout(location = 0) flat out uvec4 known[4];
layout(location = 4) flat out vec4 sampled;

const uint CORNERS[6] = uint[6](0, 1, 2, 2, 1, 3);

void main() {
    sampled = four_samples(first_word(1), FIRST_SAMPLES_AT);
    gl_Position = corner(gl_InstanceIndex, CORNERS[min(gl_VertexIndex, 5)], sampled.x);
    known[0] = root_words();
    for (uint k = 0; k < 3; k++) known[k + 1] = first_words(4 * k);
}
