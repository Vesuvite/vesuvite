# AMD FSR 3.1.4 upscaler: source of these files

## From AMD

- Repository: `https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK`, tag `v1.1.4`, commit `c6efa6bf7f2027b3ec94f28578bb5965eabb9e55`.
- `sdk/` holds 30 of its files in AMD's folder layout, unchanged: 22 headers and 8 passes. `SHA256SUMS` lists them. Do not edit them; they are not ours to split or format either.
- `sdk/include/FidelityFX/gpu/fsr1/ffx_fsr1.h` was missing in our partial clone. It comes from the same tag as a raw file, SHA-256 `5d608d9d0645da03a3aa6c729c5ad990c6f222053eab850b8e218607c1baaa9d`.
- `LICENSE.txt` is AMD's MIT licence, from the root of the repository.
- All AMD files have LF line endings, as in AMD's repository. A checkout that converts them fails the test below.

## Ours, not AMD's

- `bounds.glsl`: checks accesses outside a picture. AMD's shaders are written for D3D12, where a read outside gives 0 and a write outside does nothing, and they rely on it. Vulkan forbids such accesses unless something checks them, and vesuvite's shader objects cannot ask for robustness. This file gives AMD's `texelFetch`, `imageLoad` and `imageStore` D3D12's rule. `build.sh` puts it in front of every pass, so AMD's files stay as they are. It has no comments because every line is an argument: glslang takes only the first line of each `-P` and drops the rest without a word, so each line has a `-P` of its own.
- `output.glsl`: behind `bounds.glsl` in the two passes that write the title's output, `accumulate` and `rcas`. The title's picture may be larger than the output (1920x1080 in 1920x1088) and groups are rounded up, so a store to `rw_upscaled_output` is also held to AMD's `UpscaleSize()`; `rcas` binds `cbFSR3Upscaler` for that alone. It names every picture these two passes store to: another one does not compile. The same rule for its lines.
- `nan.glsl`: behind `bounds.glsl` in the seven passes that fetch the title's colour (`prepare_inputs`, `accumulate`, `accumulate_sharp`) or exposure (`shading_change_pyramid`, `prepare_reactivity`, `luma_instability`, `accumulate`, `accumulate_sharp`, `rcas`). AMD writes `max(0, colour)`, which in D3D12 turns a NaN into 0, whereas in Vulkan's GLSL the result for NaN is undefined; and a NaN in `r_input_exposure` reaches every pixel and misses AMD's `exposure == 0.0` fallback to 1. On those two pictures `vesuviteZeroNan` turns a NaN component into 0 by testing its IEEE-754 bits with `floatBitsToUint` (exponent all ones, mantissa non-zero, so no driver can fold `isnan` away) and leaves every other value, infinities included, bit for bit. It names every picture those seven passes fetch: another one does not compile. `luma_pyramid` and `shading_change` do not include it. The same rule for its lines.
- `build.sh`, `SHA256SUMS`, this file, and the 9 `.spv`, which are built from AMD's files, `bounds.glsl`, `output.glsl` and `nan.glsl`.

## The 9 modules

`build.sh <folder>` writes them and is the only list of passes and defines. After a change run it on this folder.

Compiler: glslangValidator 11:16.7.0

`crates/vesuvite-gpu-vk/tests/fsr3_shader_sources.rs` checks the hashes, builds the modules again and compares the bytes, runs `spirv-val`, compares the bindings of each module with a table, and checks that every access by position has a size query of the same picture, which `bounds.glsl` brings. It fails when the installed compiler has another version than the line above: then build again, look at the difference, and change the line.

`luma_instability` is built with `-Drgba8=rgba16f`: AMD's header declares the luma history as `rgba8`, but AMD's own CPU part makes that image RGBA16F and the pass stores HDR luminance in it.
