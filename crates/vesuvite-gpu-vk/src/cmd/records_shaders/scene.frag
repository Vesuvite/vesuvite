#version 460
#extension GL_GOOGLE_include_directive : require
#define SAMPLER_SET 2
#include "scene.glsl"

layout(location = 0) flat in uvec4 known[4];
layout(location = 4) flat in vec4 sampled;
layout(location = 0) out vec4 colour;
layout(location = 1) out uvec4 numbers;

void main() {
    uvec2 at = uvec2(gl_FragCoord.xy) & 1;
    if ((pc.w[QUAD_AT] >> (at.x | at.y << 1) & 1) == 0) discard;
    vec4 s = four_samples(pc.w[PIXEL_AT + 1], PIXEL_SAMPLES_AT);
    write_row(known, sampled, s);
    colour = vec4(quarters(vec4(s.xy, sampled.xy))) / 255;
    numbers = uvec4(pc.w[PIXEL_AT], known[1].w, root_words().w, known[1].x);
}
