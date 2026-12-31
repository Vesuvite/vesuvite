#version 460
#extension GL_GOOGLE_include_directive : require
#include "noise.glsl"
layout(push_constant) uniform P { uvec2 cells; float base_z; float step_z; float noise; uint order; } p;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint layer;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec2 o4;
layout(location = 5) out vec4 o5;
void main() {
    uvec2 at = uvec2(gl_FragCoord.xy);
    vec4 grain = p.noise * vec4(noise(at, 1u), noise(at, 2u), noise(at, 3u), noise(at, 4u));
    vec4 slow = 0.5 + 0.4 * sin(vec4(6.0, 9.0, 4.0, 11.0) * uv.xyxy + float(layer));
    o0 = slow + grain;
    o1 = slow.yzwx + grain.yzwx;
    o2 = vec4(slow.zw, 0.25, 1.0) + grain * vec4(1, 1, 0, 0);
    o3 = vec4(0.0, 0.5, float(layer) / 8.0, 1.0);
    o4 = slow.xy * 0.02 + grain.xy * 0.001;
    o5 = slow.wzyx + grain.wzyx;
}
