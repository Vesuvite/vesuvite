#extension GL_EXT_samplerless_texture_functions : require
bool vesuviteInside(ivec2 p, ivec2 size) { return all(lessThan(uvec2(p), uvec2(size))); }
vec4 vesuviteFetch(texture2D t, ivec2 p, int l) { ivec2 s = textureSize(t, l); vec4 v = texelFetch(t, clamp(p, ivec2(0), s - 1), l); return vesuviteInside(p, s) ? v : vec4(0.0); }
uvec4 vesuviteFetch(utexture2D t, ivec2 p, int l) { ivec2 s = textureSize(t, l); uvec4 v = texelFetch(t, clamp(p, ivec2(0), s - 1), l); return vesuviteInside(p, s) ? v : uvec4(0u); }
#define texelFetch(t, p, l) vesuviteFetch(t, p, l)
#define imageLoad(i, p) (vesuviteInside(p, imageSize(i)) ? imageLoad(i, clamp(p, ivec2(0), imageSize(i) - 1)) : vec4(0.0))
#define imageStore(i, p, v) if (vesuviteInside(p, imageSize(i))) imageStore(i, p, v)
