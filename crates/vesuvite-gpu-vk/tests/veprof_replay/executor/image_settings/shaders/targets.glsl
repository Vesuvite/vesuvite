#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D color[6];
layout(set = 0, binding = 1) uniform texture2D depth;
layout(set = 0, binding = 2) uniform texture2D hdr;
layout(set = 0, binding = 3) uniform texture2D linear_z;
layout(set = 0, binding = 4) uniform texture2D mask;
layout(set = 0, binding = 5) uniform texture2D shadow;
vec4 lit(ivec2 at) {
    vec4 sum = vec4(0);
    for (int i = 0; i < 6; i++) sum += texelFetch(color[i], at, 0) * float(i + 1);
    return sum * texelFetch(depth, at, 0).x;
}
