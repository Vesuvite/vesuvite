# 03 — Game & Formats (`vesuvite-game`, `vesuvite-formats`)

Separates pure, reusable console data-format codecs (`vesuvite-formats`) from title-specific build identification, byte-pattern hooks, and engine metadata (`vesuvite-game`).

## Crates & Key Modules

### `crates/vesuvite-formats` (Pure Console Data Codecs — No I/O)
- `src/texture/` (`layout.rs`, `macro_tile.rs`, `swizzle.rs`, `gpu.rs`) — RDNA2 / Xbox Series tiled texture addressing (`64KB_S`, `64KB_D`, `64KB_R_X`, etc.), macro-tile equations, and linear-to/from-tiled row conversions shared by CPU detiling and GPU retile passes.
- `src/bcpack/` (`bc6.rs`, `bc7.rs`, `lanes.rs`, `plain.rs`, `tables.rs`) — Pure-Rust decoder for Xbox Series hardware BCPack compressed block textures (BC6H / BC7 / plain streams) invoked by DirectStorage and texture streaming.
- `src/xma/` (`decoder.rs`, `frames.rs`, `imdct.rs`, `bits.rs`, `tables.rs`) — Pure-Rust XMA2 audio decoder (bitstream parsing, IMDCT synthesis) for console audio streams.
- `src/gfx/` (`movie.rs`, `read.rs`, `shape.rs`) — Scaleform GFx movie/shape reader used for HUD and UI prompt inspection.

### `crates/vesuvite-game` (Build Identity & Title-Specific Hooks)
- `src/lib.rs` — Identifies supported builds by executable BLAKE3 hash (`KnownBuild`, `KNOWN_BUILDS`, `identify`) without storing any copyrighted assets.
- `src/hooks/` (`table.rs`, `frame.rs`, `render.rs`, `copyback.rs`, `writes.rs`, `pieces.rs`, `audio.rs`, `systems.rs`) — Byte-pattern and offset hook descriptors locating engine frame boundaries, heap write notifications, render-phase markers, copyback sites, and audio hooks.
- `src/sgd5.rs` — Parser for the engine's `SGD5` shader-group containers used by `vesuvite translate` and `vesuvite shader-info`.
- `src/mips.rs`, `src/subrender.rs`, `src/subrender_table.rs` — Mip-streaming descriptors and subrender pass tables consumed by `apps/vesuvite` and `vesuvite-gpu`.
- `src/prompts/` (`hook.rs`, `font.rs`, `icons.rs`, `labels.rs`, `playstation.rs`, `read.rs`) — Controller glyph remapping (Xbox / PlayStation / keyboard prompts).
- `src/settings.rs` — Title graphics/display settings schema and overrides.

## Key Invariants

- **Strict separation:** `vesuvite-formats` is completely title-agnostic and pure (`&[u8]` in, decoded bytes out, zero filesystem I/O).
- **No game assets in repo:** `vesuvite-game` stores only BLAKE3 hashes, structural offsets, and byte-pattern signatures; all user game data stays outside the repository (enforced by `vesuvite-core::policy`).
