#version 460
#extension GL_GOOGLE_include_directive : require
#include "probe.glsl"

layout(location = 0) flat in uvec2 turn_and_word;

void main() {
    uint at = row_at(turn_and_word.x);
    for (uint i = 0; i < WORDS; i++) views[ROWS_SLOT].v[at + i] = pc.w[i];
    views[ROWS_SLOT].v[at + 64] = views[VIEW_SLOT].v[0];
    views[ROWS_SLOT].v[at + 65] = turn_and_word.y;
}
