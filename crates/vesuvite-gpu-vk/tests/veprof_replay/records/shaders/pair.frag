#version 460
#extension GL_GOOGLE_include_directive : require
#include "interface.glsl"
layout(set = 2, binding = 0) uniform sampler fixed_sampler;
layout(location = 0) flat in vec4 shade;
layout(location = 0) out vec4 color;

void main() {
    vec4 texel = textureLod(sampler2D(images[push.words[63]], fixed_sampler), vec2(0.75, 0.5), 0.0);
    vec4 add = uintBitsToFloat(vector_at(uvec2(push.words[61], push.words[62]), 0u));
    color = shade + texel + add;
}
