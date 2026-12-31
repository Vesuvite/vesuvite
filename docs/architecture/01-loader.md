# 01 — Loader (`vesuvite-pe`, `vesuvite-loader`)

Maps the unmodified x86-64 Xbox Series PE32+ executable into the host address space, binds its imports to HLE shims, installs runtime hooks, and emulates console-only Zen 2 CPU instructions on host CPUs that lack them.

## Crates & Key Modules

### `crates/vesuvite-pe` (Read-Only PE32+ & Import Library Analysis)
- `src/image.rs` — Parses x86-64 PE32+ headers, sections, imports, exports, TLS directories, and CodeView metadata (`ImageInfo`, `ImportModule`, `TlsInfo`).
- `src/layout.rs` — Exposes raw file/RVA layout offsets used by `vesuvite-loader` without mutating any bytes.
- `src/implib.rs` — Parses COFF `.lib` import libraries (`vesuvite lib-exports`).

### `crates/vesuvite-loader` (Mapping, Relocation, Hooks & Fault Handling)
- `src/prepare.rs`, `src/relocate.rs`, `src/resolve.rs`, `src/thunks.rs` — Reserves and maps sections, applies base relocations when needed, resolves `dll!symbol` imports against the `vesuvite-hle` registry, and generates IAT thunks.
- `src/detour.rs`, `src/callhook.rs`, `src/hooks.rs`, `src/after.rs` — Inline detours, call-site patching, and post-call wrappers used by `vesuvite-game` and `apps/vesuvite` hooks.
- `src/console_insn.rs` — Software emulation of Zen 2 / console-specific instructions (`clzero`, `rdpru`, `monitorx`, `mwaitx`, SSE4a `extrq`/`insertq`, `rdpid`, `clwb`) triggered via illegal-instruction fault handling. Recognizes `clzero` zeroing loops and completes whole runs in a single exception without allocating or blocking.
- `src/tls.rs`, `src/tls_watch.rs`, `src/threads.rs`, `src/stacks.rs` — Guest TLS directory setup and thread lifecycle hooks.
- `src/crash.rs`, `src/replay.rs` — Crash diagnostics, stack capture, and fault reporting.
- `src/linux/` (`mmap.rs`, `teb.rs`, `seh.rs`, `signal.rs`, `threads.rs`) — Native Linux PE mapping (`mmap`), Windows x64 TEB/GS-base setup, SEH unwind dispatch, and `SIGILL`/`SIGSEGV` signal handling.
- `src/windows.rs` — Windows-host mapping and vectored exception handling.

## Key Invariants

- **Zero modification on disk:** `vesuvite-pe` is strictly read-only; all relocations, IAT patches, and detours happen in-memory after mapping.
- **Zero-allocation fault path:** `console_insn::emulate` caches page readability and region writability per thread so `clzero` bursts never stall on OS virtual-memory queries.
- **No copyrighted assets:** Only generic PE32+ mechanics and instruction decoding (`iced-x86`) live here; title-specific addresses belong in `vesuvite-game`.
