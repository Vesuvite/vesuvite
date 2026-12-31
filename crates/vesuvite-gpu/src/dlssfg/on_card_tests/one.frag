// Build: glslangValidator -V --target-env vulkan1.3 -S frag one.frag -o one.frag.spv
#version 460

layout(location = 0) out vec4 color;

// The blend factor makes a value of it.
void main() {
    color = vec4(1.0, 0.5, 0.0, 1.0);
}
