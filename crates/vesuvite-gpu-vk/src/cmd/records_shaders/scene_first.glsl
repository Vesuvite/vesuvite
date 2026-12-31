#define SAMPLER_SET 1
#include "scene.glsl"

// Tiles of 8x8 in a picture of 128x64; `part` is the left or the right half.
vec4 corner(uint part, uint i, float sampled) {
    uint tile = tile_of(first_word(0));
    vec2 at = vec2(tile % 16 * 8 + min(part, 1) * 4 + (i & 1) * 4, tile / 16 * 8 + (i >> 1) * 8);
    float depth = (float(first_word(2) & 127) * 128 + round(sampled * 4)) / 16384;
    return vec4(at.x / 64 - 1, 1 - at.y / 32, depth, 1);
}
