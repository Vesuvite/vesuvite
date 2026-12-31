#extension GL_EXT_nonuniform_qualifier : require

const uint WORDS = 64;
const uint ROW = 72;
// Fixed places, in bounds whatever the push data holds: words that were lost must give a wrong number, not a wild write.
const uint ROWS_SLOT = 299;
const uint VIEW_SLOT = 300;

layout(set = 0, binding = 2, std430) buffer View { uint v[]; } views[];
layout(push_constant) uniform Push { uint w[WORDS]; } pc;

uint row_at(uint turn) {
    return min(pc.w[5] + min(turn, 63), 63) * ROW;
}
