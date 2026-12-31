#version 460
layout(location = 0) out vec4 o;
void main() { o = vec4(gl_FragCoord.xy * 1e-4, 0.1, 0.5); }
