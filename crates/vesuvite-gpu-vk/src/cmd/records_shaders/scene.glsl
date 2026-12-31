#extension GL_EXT_nonuniform_qualifier : require

// One draw's words by name; each interface has places of its own for them (records_mesh_tests.rs, `Words::placed`).
#ifdef PLAIN
const uint FIRST = 8;
const uint PIXEL = 7;
#else
const uint FIRST = 12;
const uint PIXEL = 11;
#endif
const uint FIRST_AT = 8;
const uint WORDS = 64;
const uint QUAD_AT = 2;
const uint ROOT_AT = 4;
const uint PIXEL_AT = 64 - PIXEL;
layout(push_constant) uniform Push { uint w[WORDS]; } pc;

// Fixed places, in bounds whatever the push data holds: words that were lost must give a wrong number, not a wild access.
const uint ROW = 56;
const uint LAST_ROW = 127;
const uint VIEW_SLOT = 300;
const uint ROWS_SLOT = 301;
const uint IMAGES = 310;
layout(set = 0, binding = 0) uniform texture2D images[];
layout(set = 0, binding = 2, std430) buffer View { uint v[]; } views[];
layout(set = 0, binding = 4) uniform sampler samplers[];

#ifndef PLAIN
layout(set = SAMPLER_SET, binding = 0) uniform sampler static0;
layout(set = SAMPLER_SET, binding = 3) uniform sampler static3;
#endif

float shown(uint word, sampler by, vec2 at) {
    return textureLod(sampler2D(images[IMAGES + (word & 1)], by), at, 0).x;
}

// Two static samplers, then two of set 0's, all at one place outside the 4x4 image and beside a texel's middle.
vec4 four_samples(uint word, vec2 at) {
    vec4 s = vec4(0);
#ifndef PLAIN
    s.xy = vec2(shown(word, static0, at), shown(word, static3, at));
#endif
    s.zw = vec2(shown(word, samplers[3], at), shown(word, samplers[5], at));
    return s;
}

const vec2 FIRST_SAMPLES_AT = vec2(5.25, -0.75) / 4;
const vec2 PIXEL_SAMPLES_AT = vec2(-0.75, 5.25) / 4;

uvec4 root_words() {
    return uvec4(pc.w[ROOT_AT], pc.w[ROOT_AT + 1], pc.w[ROOT_AT + 2], pc.w[ROOT_AT + 3]);
}

uint first_word(uint i) {
    return i < FIRST ? pc.w[FIRST_AT + i] : 0;
}

uvec4 first_words(uint from) {
    return uvec4(first_word(from), first_word(from + 1), first_word(from + 2), first_word(from + 3));
}

uint tile_of(uint word) {
    return min(word, LAST_ROW);
}

// Samples are whole quarters.
uvec4 quarters(vec4 s) {
    return uvec4(round(s * 4));
}

void write4(uint at, uvec4 v) {
    for (uint i = 0; i < 4; i++) views[ROWS_SLOT].v[at + i] = v[i];
}

// `known`: the root words and the first stage's, as that stage read them.
void write_row(uvec4 known[4], vec4 first, vec4 pixel) {
    uint at = tile_of(known[1].x) * ROW;
    write4(at, uvec4(pc.w[0], pc.w[1], pc.w[QUAD_AT], views[VIEW_SLOT].v[0]));
    write4(at + 4, root_words());
    for (uint i = 0; i < 4; i++) write4(at + 8 + 4 * i, known[i]);
    for (uint i = 0; i < 11; i++) views[ROWS_SLOT].v[at + 24 + i] = i < PIXEL ? pc.w[PIXEL_AT + i] : 0;
    write4(at + 36, quarters(first));
    write4(at + 40, quarters(pixel));
    write4(at + 44, floatBitsToUint(first));
    write4(at + 48, floatBitsToUint(pixel));
}
