# 02 — HLE & OS Shim (`vesuvite-hle`, `vesuvite-win32-linux`)

Provides the Xbox Series GDK/XDK high-level emulation (HLE) surface and, on Linux, a native Win32/CRT/SDL3 compatibility layer so the x86-64 title runs without Wine or Proton.

## Crates & Key Modules

### `crates/vesuvite-hle` (Xbox Guest API Surface)
- `src/registry.rs`, `src/runtime.rs`, `src/host.rs`, `src/os.rs` — Central `dll!symbol` export registry queried by `vesuvite-loader::resolve`, plus host runtime wiring.
- `src/modules/d3d12x.rs`, `src/modules/xg.rs`, `src/modules/display.rs` — D3D12.X device/queue/command-list entry points (`D3D12CreateDevice`, `D3D12X` extensions), XG texture layout helpers, and display mode/HDR negotiation that bridge directly into `vesuvite-gpu`.
- `src/modules/xmem.rs`, `src/modules/placement.rs` — Console physical/virtual memory allocators (`XMemAlloc`, `VirtualAlloc` wrappers, 64 KiB page semantics) wired into `vesuvite-gpu` UMA tracking.
- `src/modules/dstorage.rs`, `src/modules/files.rs`, `src/modules/storage.rs`, `src/modules/xpackage.rs`, `src/modules/xgamesave.rs` — DirectStorage queue/decompression (CPU zlib + BCPack), package/DLC mounting, file I/O, and save-data persistence.
- `src/modules/audio.rs`, `src/modules/apu.rs`, `src/modules/dsp.rs`, `src/modules/media.rs`, `src/modules/bink.rs`, `src/modules/speech.rs` — XAudio2/WASAPI audio routing, hardware XMA2/Opus/DSP decode, and video playback hooks.
- `src/modules/gameinput.rs`, `src/mapmouse/`, `src/mousehook.rs`, `src/firstperson.rs`, `src/vehicle.rs` — `GameInput` controller/keyboard/mouse translation and camera/input enhancements.
- `src/modules/kernel.rs`, `src/modules/waits.rs`, `src/modules/xasync.rs`, `src/modules/lifecycle.rs`, `src/modules/xsystem.rs`, `src/modules/xuser.rs`, `src/modules/xgame.rs`, `src/modules/xgameruntime.rs`, `src/modules/xgameui.rs`, `src/modules/xstore.rs`, `src/modules/xnetworking.rs`, `src/modules/net.rs` — Threading, async task queues, user profile, licensing, and offline networking stubs.
- `src/settings/` — Persistent in-game and layer settings management (`file.rs`, `menu.rs`, `look.rs`, `share.rs`).

### `crates/vesuvite-win32-linux` (Native Linux Win32, CRT & SDL3 Shim)
- `src/kernel_mem/` (`vmem.rs`, `vma.rs`, `win_virtual.rs`, `heap.rs`, `mapping.rs`) — `VirtualAlloc`/`VirtualFree`/`VirtualProtect` over Linux `mmap`/`mprotect`, 64 KiB granule tracking, and deferred decommit hooks coordinated with `vesuvite-gpu::titlepages`.
- `src/kernel_thread/` (`lifecycle.rs`, `affinity.rs`, `threadpool.rs`, `topology.rs`, `env.rs`) & `src/kernel_sync/` (`objects.rs`, `sync_prims.rs`, `address.rs`) — Win32 threads, SRW locks, critical sections, events, semaphores, and `WaitOnAddress` over Linux futexes.
- `src/kernel_fs/` (`file_io.rs`, `file_ops.rs`, `paths.rs`, `console_pipe.rs`) — Case-insensitive Windows path translation and overlapped/synchronous file I/O.
- `src/kernel_misc/` (`debug_seh.rs`, `modules.rs`, `system.rs`, `locale.rs`, `platform.rs`) & `src/handles.rs` — Win32 handle table, module queries, and SEH support.
- `src/wsi_sdl3/` (`actor.rs`, `api.rs`, `events.rs`, `messages.rs`, `windows.rs`, `system.rs`) — SDL3 window creation, input/event pump, and Vulkan surface handoff to `vesuvite-gpu-vk`.
- `src/audio_media/` (`sdl.rs`, `wasapi.rs`, `xaudio2.rs`, `mmdevice.rs`, `mf.rs`, `pcm.rs`, `pacing.rs`, `spatial_client.rs`, `spatial_stream.rs`) — Audio output via SDL3 implementing WASAPI/XAudio2/Media Foundation COM interfaces.
- `src/crt_math.rs`, `src/crt_misc/`, `src/crt_runtime.rs`, `src/crt_stdio/`, `src/crt_string/`, `src/msvcp_io/`, `src/msvcp_misc.rs`, `src/msvcp_sync.rs`, `src/vcruntime/` (`fh3.rs`, `fh4.rs`, `rtti.rs`, `throw.rs`, `std_rt.rs`, `crt_mem.rs`) — Native UCRT, `msvcp140`, and `vcruntime140` C++ EH/RTTI implementations.
- `src/net_stub/` (`winsock.rs`, `services.rs`) — Offline Winsock/network stubs.

## Key Invariants

- **Decommit coordination:** `vesuvite-win32-linux::kernel_mem::vmem` invokes registered release/decommit hooks before unmapping title virtual ranges so `vesuvite-gpu` can safely retire placed ReBAR arenas or host imports behind `reclaim::HOST`.
- **Single HLE core:** Both Linux and Windows register the same `vesuvite-hle` modules; Linux resolves host Win32/CRT dependencies from `vesuvite-win32-linux` instead of host Windows DLLs.
