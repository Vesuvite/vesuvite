// Build: glslangValidator -V --target-env vulkan1.3 -S frag present_plane.frag -o present_plane.frag.spv
#version 460

layout(set = 0, binding = 0) uniform sampler2D plane;
layout(location = 0) in vec2 in_uv;
layout(location = 0) out vec4 out_color;

layout(push_constant) uniform Params {
    float exposure_mul;
    float paper_white_nits;
    uint flags;
} pc;

vec3 pq_to_linear(vec3 pq) {
    vec3 p = pow(max(pq, vec3(0.0)), vec3(1.0 / 78.84375));
    vec3 num = max(p - vec3(0.8359375), vec3(0.0));
    vec3 den = max(vec3(18.8515625) - 18.6875 * p, vec3(1e-6));
    return pow(num / den, vec3(1.0 / 0.1593017578125)) * 10000.0;
}

vec3 linear_to_pq(vec3 nits) {
    vec3 y = clamp(nits / 10000.0, vec3(0.0), vec3(1.0));
    vec3 p = pow(y, vec3(0.1593017578125));
    return pow((vec3(0.8359375) + p * 18.8515625) / (vec3(1.0) + p * 18.6875), vec3(78.84375));
}

void main() {
    vec4 col = texture(plane, in_uv);
    if ((pc.flags & 2u) != 0u) {
        vec3 lin709 = pow(clamp(col.rgb, vec3(0.0), vec3(1.0)), vec3(2.2)) * pc.exposure_mul;
        vec3 lin2020 = vec3(
            0.627403915 * lin709.x + 0.329282999 * lin709.y + 0.0433131009 * lin709.z,
            0.0690973029 * lin709.x + 0.919540405 * lin709.y + 0.0113623003 * lin709.z,
            0.0163914002 * lin709.x + 0.0880132988 * lin709.y + 0.895595312 * lin709.z);
        col.rgb = linear_to_pq(lin2020 * pc.paper_white_nits);
        out_color = col;
        return;
    }
    if ((pc.flags & 4u) != 0u) {
        vec3 lin2020 = pq_to_linear(col.rgb) * pc.exposure_mul / pc.paper_white_nits;
        vec3 lin709 = vec3(
            1.66049100 * lin2020.x - 0.58764114 * lin2020.y - 0.07284986 * lin2020.z,
            -0.12455047 * lin2020.x + 1.13289990 * lin2020.y - 0.00834942 * lin2020.z,
            -0.01815076 * lin2020.x - 0.10057890 * lin2020.y + 1.11872966 * lin2020.z);
        col.rgb = pow(clamp(lin709, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        out_color = col;
        return;
    }
    if (pc.exposure_mul != 1.0) {
        if ((pc.flags & 1u) != 0u) {
            col.rgb = linear_to_pq(pq_to_linear(col.rgb) * pc.exposure_mul);
        } else {
            vec3 lin = pow(max(col.rgb, vec3(0.0)), vec3(2.2)) * pc.exposure_mul;
            col.rgb = pow(clamp(lin, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        }
    }
    out_color = col;
}
