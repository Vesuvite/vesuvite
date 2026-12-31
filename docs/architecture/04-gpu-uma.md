# 04 — GPU & UMA Layer (`vesuvite-gpu`)

Translates Xbox Series D3D12.X interfaces and Unified Memory Architecture (UMA) assumptions onto a discrete desktop GPU through `vesuvite-gpu-abi::HostBackend`.

On console, CPU and GPU share one physical address space; on desktop, `vesuvite-gpu` bridges that gap by tracking page ownership, mirroring live CPU writes to card memory, syncing GPU readbacks, and managing VRAM under an explicit card budget.

## Core Modules

### D3D12.X Objects, Command Lists & Descriptors
- `src/device.rs`, `src/queue.rs`, `src/queues.rs`, `src/queue/` (`fence.rs`, `present.rs`, `table.rs`) — Guest D3D12.X device, direct/compute/copy queues, fence timeline tracking, and present orchestration.
- `src/list.rs`, `src/list/` (`create.rs`, `state.rs`, `barriers.rs`, `copy.rs`, `clear.rs`, `tables.rs`, `waits.rs`, `detach.rs`), `src/draw.rs` — Guest command-list recording, root signature / descriptor table binding, enhanced and legacy barrier narrowing (`src/barriers/`), and indirect draw/dispatch argument clamping (`src/indirect.rs`).
- `src/descriptor.rs`, `src/descriptor/` (`encode.rs`, `host.rs`, `records.rs`, `stage.rs`, `vtable.rs`), `src/tablefill.rs`, `src/tableslots.rs`, `src/nullviews.rs` — Guest descriptor heap translation into host bindless tables and staged upload batches.
- `src/pipeline.rs`, `src/pipeline/` (`make.rs`, `translate.rs`, `host.rs`, `created.rs`, `blobs.rs`, `samplers.rs`), `src/shader_cache.rs` — PSO translation, disk/memory caching, and on-demand shader compilation via `vesuvite-shader`.
- `src/rt.rs`, `src/bvh.rs` — Ray-tracing acceleration structure (BLAS/TLAS) builds, updates, and BVH instance/triangle preparation.

### UMA Page Ownership & Memory Bridging
- `src/titlepages.rs` — Single-owner page registry for title virtual memory (`Backing::{Title, HostImport, Placed, Discarded}`). Every non-plain backing (`HostImport`, `Placed`) is retired strictly behind a `reclaim::HOST` epoch ticket (`src/reclaim.rs`) so pages are never unmapped or reused while GPU work can still read them.
- `src/shadow.rs`, `src/shadow/` (`placed.rs`, `registry.rs`, `uploads.rs`, `staging.rs`, `resolve.rs`, `copies.rs`, `interval.rs`, `views.rs`, `writes.rs`, `scan.rs`) — Mirrors title CPU buffers into device-local card memory, tracks dirty intervals, coalesces uploads, and implements opt-in **Placed ReBAR Arenas** (`VSV_PLACED_ARENAS=1`, `shadow/placed.rs`) that map 64 KiB-aligned write-only write-combined buffer objects directly over title VA via `VK_EXT_map_memory_placed`.
- `src/fixed.rs`, `src/listmem.rs` — Title memory whose card address is its own title address: one buffer over one memory object the CPU maps in place (`HostBackend::create_fixed`, `vesuvite-gpu-vk/src/memory/placed.rs`), answered by one permanent `Shadow::fixed` that nothing refreshes or copies back. `listmem.rs` is its first user: the pool command lists hand memory out from.
- `src/wcheap.rs` (`wcheap/{check,lifetime,report}.rs`), `src/wcdemand.rs`, `src/bufobj.rs` (`bufobj/{seen,rings,check}.rs`) — Write-combined heap lifetime tracking, demand-paging/upload routing, and buffer-object classification.
- `src/streamed.rs`, `src/texevents.rs` (`texevents/`), `src/mips.rs` (`mips/`), `src/retile.rs` — Streamed texture slab pool, mip-residency events, and GPU/CPU tiled-to-linear retiling.
- `src/copyback.rs` (`copyback/{buffers,readbacks}.rs`), `src/copystat.rs` — GPU-to-CPU readback scheduling and coherence tracking for console queries and CPU-read GPU outputs.
- `src/heapfeed.rs` (`heapfeed/{handoff,follow,settle,compare,reads_sent,report}.rs`) — Feeds title heap-write announcements (cache write-backs, transient releases, material constants, record pools) into host upload batches. Their destination is made at start by `VulkanBackend::new_for_title`, ahead of all other card memory, at the title's own address (`vesuvite-gpu-abi/src/graphics_heap.rs`); a refused address is counted in `gpu.fixed/graphics_heap_address_refused`.
- `src/watch.rs` (`watch/{pagemap,protect,faults,handler,writes}.rs`), `src/droptrap.rs`, `src/pager.rs` — Linux `PAGEMAP_SCAN` / page-protection write-watch and diagnostic fault traps.

### VRAM Budgeting, Frame Scheduling & Telemetry
- `src/cardmem.rs`, `src/regions.rs` (`regions/{pool,refusals,report}.rs`), `src/poolheap.rs`, `src/heaps.rs` — Explicit card-memory accounting (`--card-budget`), per-class budget tracking (cache, placeable, streaming, required, idle heaps), and slab reclamation.
- `src/frame.rs`, `src/framewaits.rs`, `src/submitzones.rs`, `src/cardzones.rs` (`cardzones/report.rs`, `cardzones/work.rs`) — Per-frame lifecycle, `prep_ms` phase breakdown (`plan`, `ask`, `refresh`, `textures`, `open_uses`, `small_sends`, `heap_feed`, `copy_route`, `side`, `behind`, `flight`, `settle`), GPU timestamp zone aggregation (`VSV_CARD_TIMES=1`) with rows of their own for shaders, barriers, clears, copies, acceleration structures and the layer's work (told by the backend through `CardWorkWatch`; what a row holds is in the module doc), and starvation attribution.
- `src/host.rs` (`host/linux.rs`, `host/win.rs`), `src/hostmem.rs`, `src/backend.rs` — Host backend binding and per-platform submission helpers.
- `src/overlay.rs` (`overlay/{panels,perf,raster,blend,font}.rs`), `src/dlss.rs`, `src/fsr.rs`, `src/reflex.rs` — In-frame F9/F10 HUD overlay, upscaler/frame-gen hooks, and low-latency pacing.

## Key Invariants

- **One page owner at a time:** `titlepages` refuses overlapping non-`Title` backings and blocks discard/unmap until `reclaim::HOST` retires the holding run.
- **No silent VRAM drift:** `cardmem` accounts for every card allocation class against `--card-budget`; idle slab slack is tracked explicitly in `vkmem` telemetry.
- **PSO blob scoping:** `crates/vesuvite-gpu/src/pipeline/blobs.rs` strictly scopes native Windows PSO blobs by adapter, driver, and PIX state (PR #376 invariant).
