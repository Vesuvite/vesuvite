#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_samplerless_texture_functions : require

layout(push_constant) uniform Push { uint words[64]; } push;
layout(set = 0, binding = 0) uniform texture2D images[];
layout(set = 0, binding = 2) buffer Bytes { uint words[]; } buffers[];
layout(set = 0, binding = 3) uniform textureBuffer floats[];
layout(set = 0, binding = 3) uniform utextureBuffer integers[];

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint value; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Vector { uvec4 value; };

uvec2 at(uvec2 address, uint bytes) {
    uint carry;
    uint low = uaddCarry(address.x, bytes, carry);
    return uvec2(low, address.y + carry);
}

uint word_at(uvec2 address, uint bytes) { return Word(at(address, bytes)).value; }
uvec4 vector_at(uvec2 address, uint bytes) { return Vector(at(address, bytes)).value; }

uvec2 block_address(uint field) {
    uvec2 block = uvec2(push.words[0], push.words[1]);
    return uvec2(word_at(block, field), word_at(block, field + 4u));
}

// A macro, so that the push word stays a literal: the replay checks which words a module reads.
#define table_word(root, entry, word) word_at(uvec2(push.words[root], 0u), 32u * (entry) + 4u * (word))

uint pick_word(uint index, uint word) {
    uint place = index < 360448u ? index : 6064128u;
    return word_at(block_address(16u), 32u * place + 4u * word);
}

uint buffer_word(uint slot_word, uint byte) {
    return buffers[nonuniformEXT(slot_word & 0xfffffu)].words[(byte + (slot_word >> 20 & 15u)) >> 2];
}
