# Vesuvite Architecture

Vesuvite (`larpcity/vesuvite`) runs an unmodified x86-64 Xbox Series X|S title natively on desktop Linux and Windows through one shared **Pure-Vulkan + SPIR-V** engine.

The console CPU is an x86-64 Zen 2, so title machine code executes natively without CPU emulation. Console OS calls, UMA memory semantics, D3D12.X GPU commands, and RDNA2 (GFX10) shaders are translated into host OS primitives, Vulkan 1.4 commands, and SPIR-V 1.6 modules.

## System Overview

```mermaid
flowchart LR
    Title["Xbox Series PE32+ Title (x86-64)"] --> Loader["01 Loader (vesuvite-pe, vesuvite-loader)"]
    Loader --> HLE["02 HLE & OS Shim (vesuvite-hle, vesuvite-win32-linux)"]
    Loader --> Game["03 Game & Formats (vesuvite-game, vesuvite-formats)"]
    HLE --> GPU["04 GPU & UMA Layer (vesuvite-gpu)"]
    Game --> GPU
    GPU --> ABI["HostBackend ABI (vesuvite-gpu-abi)"]
    ABI --> VK["05 Vulkan 1.4 Backend (vesuvite-gpu-vk)"]
    GPU --> Shader["06 Shader Compiler (vesuvite-shader, vesuvite-pipeline)"]
    Shader --> VK
    App["07 App Shell & Telemetry (apps/vesuvite, vesuvite-core, vesuvite-tracy)"] --> Loader
    App --> HLE
    App --> GPU
```

## Unified Pure-Vulkan Engine (Linux & Windows)

- **One GPU backend ABI:** `vesuvite-gpu` translates Xbox D3D12.X objects, descriptors, UMA page tracking, and frame scheduling into the backend-agnostic `HostBackend` trait in `crates/vesuvite-gpu-abi/src/backend.rs`.
- **One graphics & shader pipeline:** `vesuvite-shader` lowers console DXBC/GFX10 (RDNA2) shaders directly into SPIR-V 1.6 (`emit_spirv`), targeting `vesuvite-gpu-vk` (`VulkanBackend`) over Vulkan 1.4.
- **Thin OS boundary:** Host differences are isolated to `crates/vesuvite-loader/src/{linux,windows}.rs`, `crates/vesuvite-win32-linux/` (Linux Win32/CRT/SDL3 shim), and `crates/vesuvite-gpu-vk/src/instance.rs` + `swapchain/` (WSI surface creation). Everything above `HostBackend` is shared.

## Subsystem Index

| # | Subsystem | Crates | Scope |
|---|---|---|---|
| 01 | [Loader](01-loader.md) | `vesuvite-pe`, `vesuvite-loader` | PE32+ parsing, image mapping, import/IAT binding, detours, Zen 2 instruction emulation |
| 02 | [HLE & OS Shim](02-hle-os.md) | `vesuvite-hle`, `vesuvite-win32-linux` | Xbox GDK/XDK APIs (`d3d12x`, `xmem`, `dstorage`, `xpackage`), Linux Win32/CRT/SDL3 shim |
| 03 | [Game & Formats](03-game-formats.md) | `vesuvite-game`, `vesuvite-formats` | Build IDs, pattern hooks, tiled texture swizzle, BCPack, XMA2, Scaleform GFX |
| 04 | [GPU & UMA Layer](04-gpu-uma.md) | `vesuvite-gpu` | D3D12.X packet/list translation, `titlepages`, `shadow`/`placed` ReBAR arenas, `wcheap`, `streamed`, `copyback`, `heapfeed`, `cardmem`, sync |
| 05 | [Vulkan 1.4 Backend](05-gpu-vk.md) | `vesuvite-gpu-abi`, `vesuvite-gpu-vk` | `HostBackend` trait, Vulkan 1.4 device/queues, `memory/placed`, descriptors, GPL+LTO & pipeline binary cache, host timestamps, swapchain |
| 06 | [Shader Compiler](06-shader-compiler.md) | `vesuvite-shader`, `vesuvite-pipeline` | DXBC/GFX10 decode, CFG structuring, SPIR-V 1.6 lowering, wave32/wave64, BDA/VMM, ROV, offline cache |
| 07 | [App Shell & Telemetry](07-app-shell.md) | `apps/vesuvite`, `vesuvite-core`, `vesuvite-tracy` | CLI & boot orchestration, config/policy/i18n, F9/F10 overlay, Tracy & `.veprof` profiling |

## Living Docs & Benchmarks

- Every subsystem doc tracks real crate paths and symbols on disk; update the relevant doc when a subsystem's ownership or data flow changes.
- Performance measurements and milestone gates are tracked in [docs/benchmarks/ledger.md](../benchmarks/ledger.md).
