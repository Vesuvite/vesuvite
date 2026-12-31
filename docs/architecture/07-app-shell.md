# 07 — App Shell & Telemetry (`apps/vesuvite`, `vesuvite-core`, `vesuvite-tracy`)

Provides the `vesuvite` CLI front end, boot/runtime orchestration, user configuration and repository safety policy, internationalization, and profiler instrumentation.

## Crates & Key Modules

### `apps/vesuvite` (CLI Front End & Runtime Orchestrator)
- `src/main.rs` — `clap` CLI entry point (`inspect`, `census`, `lib-exports`, `shader-info`, `translate`, `run`, `zip-logs`) and global allocator selection (`mimalloc`, wrapped in `vesuvite_gpu::Counting` under `--features diagnostics`).
- `src/run.rs` — End-to-end boot sequence: enforces `vesuvite_core::policy::ensure_outside_repo`, parses CLI flags (`--card-budget`, display/output flags, profile), initializes `vesuvite-hle` and `vesuvite-gpu`/`vesuvite-gpu-vk`, loads and patches the title PE via `vesuvite-loader`, installs title hooks, and enters the title entry point.
- `src/hooks.rs` (`hooks/{boot_order,display,frame,heaps,pager}.rs`), `src/heap_events.rs` (`heap_events/{enqueue,flips,material,record}.rs`), `src/mips.rs` (`mips/{loaded,readback,readers,residency,views}.rs`), `src/copyback.rs`, `src/pieces.rs`, `src/subrender.rs`, `src/hud_virtual.rs` — Runtime glue connecting `vesuvite-game` hook locations to `vesuvite-gpu` frame/heap/mip/copyback subsystems.
- `src/translate.rs` (`translate/{program,spirv,tally}.rs`), `src/shader.rs`, `src/inspect.rs`, `src/census.rs` — Offline analysis, import coverage census, and parallel shader translation commands.
- `src/mods.rs`, `src/advisor.rs`, `src/ziplogs.rs`, `src/agility.rs`, `src/nvprofile.rs` — Mod loading, runtime environment advisor, bug-report log bundler (`vesuvite zip-logs`), and platform-specific profile helpers.

### `crates/vesuvite-core` (Shared Plumbing, Policy & i18n)
- `src/config.rs` — Resolves user-local game, cache, and log directories (`VSV_GAME_DIR`, `VSV_CACHE_DIR`), always outside the git repository.
- `src/policy.rs` — Runtime enforcement (`ensure_outside_repo`, `PolicyError`) refusing to write game-derived files or caches into the source tree.
- `src/logging.rs` — Unified `tracing` / `tracing-subscriber` setup shared by all subcommands.
- `src/i18n.rs` — Loads `locales/*.json` UTF-8 translation tables (`--lang`).
- `src/pad.rs`, `src/switch.rs` — Gamepad configuration and feature-switch helpers.

### `crates/vesuvite-tracy` (Zero-Cost Profiler Instrumentation)
- `src/lib.rs` — Feature-gated (`--features tracy`, `cargo build --profile tracy`) Tracy client macros (`zone!`, `zone_fine!`, `location!`, `frame_mark`, `plot!`, `message!`, `CardRow`). Compiles to zero overhead when disabled. Supports `VSV_TRACY_WAIT=<sec>` and `VSV_TRACY_FINE=1`.
- **Overlay & Upcoming `.veprof` Captures:** Runtime performance HUD (F9/F10 overlay in `vesuvite-gpu/src/overlay.rs`) displays live frame time, 1%/0.1% lows, VRAM/RSS, and upload bandwidth. Raw benchmark runs, logs, and upcoming `.veprof` profiler captures live in gitignored `.local/runs/<run>/` (see [docs/benchmarks/README.md](../benchmarks/README.md)).

## Build Profiles (`Cargo.toml`)

| Profile | Command | Purpose |
|---|---|---|
| `release` | `cargo build --release -p vesuvite --bin vesuvite` | Thin-LTO release binary with `line-tables-only` debug info and `mimalloc` |
| `diag` | `cargo build --profile diag -p vesuvite --features diagnostics` | Release codegen + `Counting` allocator + `READ_IN_AIR`/`VSV_HEAP_CHECK`/`VSV_DIAG_CENSUS` probes |
| `tracy` | `cargo build --profile tracy -p vesuvite --features tracy` | Release codegen + live Tracy CPU/GPU timeline zones |
