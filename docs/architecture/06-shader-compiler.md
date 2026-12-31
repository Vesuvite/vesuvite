# 06 — Shader Compiler (`vesuvite-shader`, `vesuvite-pipeline`)

Decodes Xbox Series DXBC containers carrying RDNA2 (GFX10) native shader binaries, reconstructs structured control flow, and lowers them directly to SPIR-V 1.6 (with legacy DXIL support) for `vesuvite-gpu-vk`.

## Crates & Key Modules

### `crates/vesuvite-shader` (DXBC/GFX10 → IR → SPIR-V 1.6)
- `src/dxbc.rs`, `src/dxil.rs`, `src/native.rs` — Parses DXBC containers (`Container`, `FourCC`, `Part`), Xbox `XDAT`/`xbop` extensions, zlib-compressed GFX10 ISA blobs, root parameters, and stage metadata (`NativeProgram`, `HwStage`, `UsedResource`).
- `src/gfx10/` (`opcodes.rs`, `fields.rs`, `sp3.rs`, `mod.rs`) — RDNA2 / GFX10 instruction decoder covering SOP/VOP/SMEM/VMEM/MUBUF/MIMG/LDS/EXP/ray-tracing instructions and SP3 disassembly.
- `src/ir.rs`, `src/ir/` (`construct.rs`, `graph.rs`, `dataflow.rs`, `regset.rs`, `early_outs.rs`), `src/spill.rs` — Builds SSA-like basic-block IR, tracks SGPR/VGPR/EXEC/VCC dataflow, handles register spills, and detects early-outs.
- `src/structure.rs`, `src/structure/` (`build.rs`, `walk.rs`, `entry.rs`, `bools.rs`, `tables.rs`) — Converts unstructured GFX10 EXEC-mask CFG into structured control flow (loops, conditionals, switches) suitable for SPIR-V.
- `src/resource.rs`, `src/resource/` (`classify.rs`, `addressing.rs`, `operands.rs`, `per_lane.rs`, `setup.rs`, `spill.rs`), `src/io.rs`, `src/bvh.rs` — Classifies buffer/image/sampler/RT resources, descriptor indexing, shader stage I/O signatures, and BVH ray-intersection lowering.
- `src/emit_spirv/` (`translate.rs`, `builder.rs`, `program.rs`, `types.rs`, `instruction.rs`, `lower_alu.rs`, `lower_cfg.rs`, `lower_io.rs`, `lower_mem.rs`, `lower_mesh.rs`, `lower_rt.rs`, `lower_wave.rs`, `ctx_bda.rs`, `ctx_eval.rs`, `ctx_value.rs`, `pairs.rs`, `phis.rs`, `quad_mask.rs`, `opt.rs`, `analysis.rs`, `retry.rs`, `validate.rs`) — Emits validated SPIR-V 1.6 modules:
  - **Wave32 / Wave64 lowering (`lower_wave.rs`, `pairs.rs`):** Emulates 64-lane console waves on 32-lane NVIDIA GPUs (lane-pair / subgroup lowering) while preserving native wave64 execution on AMD RDNA/CDNA.
  - **BDA & VMM (`ctx_bda.rs`, `lower_mem.rs`):** Lowers raw 64-bit buffer device address (BDA) loads/stores and virtual memory accesses.
  - **Mesh, RT & ROV (`lower_mesh.rs`, `lower_rt.rs`, `quad_mask.rs`):** Lowers mesh/amplification shaders (`SPV_EXT_mesh_shader`), inline ray queries (`SPV_KHR_ray_query`), quad derivatives, and rasterizer-ordered views (`SPV_EXT_fragment_shader_interlock`).
- `src/emit/` — Shared emission utilities, per-hash/per-site translation rules (`by_hash.rs`, `sites.rs`), wave/threading helpers, and DXIL bitcode emitter (`bitcode.rs`).
- `src/lib.rs` (`sources()`) — Embeds the translator's source files into a content hash used by `vesuvite-gpu::shader_cache` to invalidate stale on-disk translations automatically whenever compiler logic changes.

### `crates/vesuvite-pipeline` (Offline Content-Addressed Conversion Cache)
- `src/lib.rs` — Defines the deterministic `Converter` trait (`id()`, `version()`, `convert(&[u8])`).
- `src/cache.rs` — Content-addressed on-disk `Cache` (`CacheKey` over converter ID, version, and input bytes) stored in the user's cache directory outside the repository.

## Key Invariants

- **Cache invalidation discipline (`AGENTS.md`):** Any new source module added under `crates/vesuvite-shader/src/` (outside `emit/by_hash/*.rs` and `emit/sites/table.rs`) must be registered in `vesuvite_shader::sources()` so stale translated shaders are never silently reused.
- **Wave32 + Wave64 parity:** Changes to `vesuvite-shader` must preserve correctness on both wave32 (NVIDIA) and wave64 (AMD) targets; see [docs/vulkan-shader-fixing.md](../vulkan-shader-fixing.md) for shader debugging procedures.
- **Offline verification:** `vesuvite translate --spirv --validate --jobs 8 <path>` runs offline translation and `spirv-val` checks across game shader archives (`SGD5`).
