#version 460
#extension GL_GOOGLE_include_directive : require
#include "targets.glsl"
layout(location = 0) out vec4 o;
void main() { o = lit(ivec2(gl_FragCoord.xy)); }
