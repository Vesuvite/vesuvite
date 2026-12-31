# 05 — Vulkan 1.4 Backend (`vesuvite-gpu-abi`, `vesuvite-gpu-vk`)

Implements the Pure-Vulkan 1.4 execution layer behind the backend-agnostic `HostBackend` trait. Every command list, descriptor upload, pipeline link, ray-tracing build, timestamp query, and swapchain present executes here through `ash`.

## Crates & Key Modules

### `crates/vesuvite-gpu-abi` (Backend-Agnostic GPU Contract)
- `src/backend.rs` — Defines `pub trait HostBackend: Send + Sync + 'static`, `BackendError`, `BackendResult`, `PresentStatus`, and upscaler/frame-gen descriptors.
- `src/handles.rs` — Opaque generational handles (`BufferId`, `ImageId`, `HeapId`, `PipelineId`, `CmdListHandle`, `DescHeapHandle`, `FenceHandle`, `QueryPoolHandle`, `AccelStructHandle`, `SwapchainHandle`).
- `src/desc.rs`, `src/format.rs`, `src/view.rs`, `src/barrier.rs`, `src/pipeline.rs`, `src/rt.rs`, `src/layout.rs`, `src/hang.rs`, `src/latency.rs` — Shared resource descriptions, DXGI format enum, barrier structs, pipeline/pass descriptors, RT inputs, and GPU hang/latency diagnostic types.

### `crates/vesuvite-gpu-vk` (Vulkan 1.4 `VulkanBackend`)
- `src/vk_backend.rs` (`vk_backend/{init,cmds,resources}.rs`) — `VulkanBackend` struct wiring together `VkDevice`, `MemoryManager`, `ResourceStore`, `DescriptorManager`, `PipelineManager`, `RtManager`, `TimingManager`, `GpuProfiler`, `CmdManager`, `SwapchainManager`, and `UpscaleManager`.
- `src/instance.rs`, `src/device.rs` (`device/{creation,accessors,pipeline_binary,hang_dump,hang_fault,hang_bound,hang_submits}.rs`) — Vulkan 1.4 instance/device creation, queue selection (graphics/compute/transfer), timeline semaphores (`Submit2`), `VK_KHR_maintenance8`, `VK_KHR_pipeline_binary`, and `VK_EXT_device_fault` / breadcrumb hang dumps (`src/diag/`).
- `src/memory.rs` (`memory/{manager,mapped,tlsf,import,placed}.rs`) — TLSF sub-allocator over device-local/ReBAR/host-visible slabs, external host-memory import (`VK_EXT_external_memory_host`), the five blocks of mapped card memory taken at start and never released (`memory/mapped.rs`; a full block means RAM, with a warning and its own count), and **Placed ReBAR Arenas** (`memory/placed.rs`, `ARENA_GRANULE = 64 KiB`) using `VK_EXT_map_memory_placed` + `VK_KHR_map_memory2` (`VK_MEMORY_UNMAP_RESERVE_BIT_EXT` on unplace).
- `src/resource.rs` (`resource/{store,store_vk,view_cache,helpers}.rs`) — Buffer/image creation, DXGI-to-Vulkan format mapping, and cached `VkImageView`/`VkBufferView` tables.
- `src/descriptors.rs` (`descriptors/{setup,layouts,descbuf,ring,staging,upload,dirty,chunks,copies,writes,war,nulls,raw}.rs`) — Bindless descriptor buffer / classic descriptor set management, Set 0 windowed staging uploads (up to 16 MiB blocks, 512 KiB stripe-hold windows), and WAR hazard tracking.
- `src/pipeline.rs` (`pipeline/{api,compile,load,lto,binary_store,private_cache,smi,helpers}.rs`) — Graphics/compute/mesh pipeline creation using `VK_EXT_graphics_pipeline_library` (GPL) for fast unoptimized first-frame draws, asynchronous background LTO linking (`vesuvite-vk-lto-*`), and on-disk pipeline binary caching (`VK_KHR_pipeline_binary` + private cache).
- `src/cmd.rs` (`cmd/{lifecycle,state,cb_state,passes,rendering,draws,indirect,copies,queries,submit,helpers}.rs`) — Command pool/buffer lifecycle, dynamic rendering (`VK_KHR_dynamic_rendering`), synchronization2 barriers, indirect draw/mesh-task/dispatch execution, and `vkQueueSubmit2`.
- `src/timing.rs` (`TimingManager`), `src/prof.rs` (`GpuProfiler`) — GPU timestamp query pools and **host-side timestamp reads** (`C3-H`, `VK_EXT_host_query_reset` + host `vkGetQueryPoolResults` with `host_reads=0` refusals), eliminating per-list GPU readback copies during `VSV_CARD_TIMES=1` runs.
- `src/rt.rs` — `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` BLAS/TLAS builds and copies.
- `src/shaders.rs` (`shaders/{init,pipelines,draw,dispatch,depth_extract}.rs`) — Internal utility compute/graphics pipelines (retile, indirect clamp, depth extract, card compare/fetch).
- `src/swapchain.rs` (`swapchain/{manager,present_thread,helpers}.rs`), `src/upscale.rs` (`upscale/{manager,ngx}.rs`) — WSI swapchain management, dedicated present thread, and Vulkan NGX/DLSS upscaler integration.

## Key Invariants

- **Strict validation hygiene:** Headless VVL 1.4 syncval (submit + record time) must report `0` submit-time hazards and `0` 3D `layerCount` warnings; positive control (`VSV_DIAG_DROP_COPY_BARRIER=1`) verifies syncval stays active past `vkQueueBindSparse`.
- **Safe unmap-reserve:** `memory/placed.rs` unmaps placed arenas with `VK_MEMORY_UNMAP_RESERVE_BIT_EXT` so the title's virtual range stays `---p` reserved and cannot be stolen by concurrent `mmap`s.
- **Zero-copy ABI boundary:** `vesuvite-gpu-vk` never inspects guest memory structures directly; all semantics cross through `vesuvite-gpu-abi`.
