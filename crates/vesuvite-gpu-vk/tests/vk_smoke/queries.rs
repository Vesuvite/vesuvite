use super::*;

use vesuvite_gpu_abi::{ImageId, PipelineId, QueryPoolHandle};

const DIM: u32 = 16;
const FULL: u64 = (DIM * DIM) as u64;
const HASH_BASE: u64 = 0xA4C0_0000;

const VS_FULLSCREEN: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000B, 0x0000002B, 0x00000000, 0x00020011, 0x00000001, 0x0006000B,
    0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E, 0x00000000, 0x0003000E, 0x00000000, 0x00000001,
    0x0007000F, 0x00000000, 0x00000004, 0x6E69616D, 0x00000000, 0x0000000C, 0x0000001D, 0x00030003,
    0x00000002, 0x000001C2, 0x00040005, 0x00000004, 0x6E69616D, 0x00000000, 0x00030005, 0x00000009,
    0x00000070, 0x00060005, 0x0000000C, 0x565F6C67, 0x65747265, 0x646E4978, 0x00007865, 0x00060005,
    0x0000001B, 0x505F6C67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001B, 0x00000000,
    0x505F6C67, 0x7469736F, 0x006E6F69, 0x00070006, 0x0000001B, 0x00000001, 0x505F6C67, 0x746E696F,
    0x657A6953, 0x00000000, 0x00070006, 0x0000001B, 0x00000002, 0x435F6C67, 0x4470696C, 0x61747369,
    0x0065636E, 0x00070006, 0x0000001B, 0x00000003, 0x435F6C67, 0x446C6C75, 0x61747369, 0x0065636E,
    0x00030005, 0x0000001D, 0x00000000, 0x00040047, 0x0000000C, 0x0000000B, 0x0000002A, 0x00030047,
    0x0000001B, 0x00000002, 0x00050048, 0x0000001B, 0x00000000, 0x0000000B, 0x00000000, 0x00050048,
    0x0000001B, 0x00000001, 0x0000000B, 0x00000001, 0x00050048, 0x0000001B, 0x00000002, 0x0000000B,
    0x00000003, 0x00050048, 0x0000001B, 0x00000003, 0x0000000B, 0x00000004, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000A,
    0x00000020, 0x00000001, 0x00040020, 0x0000000B, 0x00000001, 0x0000000A, 0x0004003B, 0x0000000B,
    0x0000000C, 0x00000001, 0x0004002B, 0x0000000A, 0x0000000E, 0x00000001, 0x0004002B, 0x0000000A,
    0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040015, 0x00000018,
    0x00000020, 0x00000000, 0x0004002B, 0x00000018, 0x00000019, 0x00000001, 0x0004001C, 0x0000001A,
    0x00000006, 0x00000019, 0x0006001E, 0x0000001B, 0x00000017, 0x00000006, 0x0000001A, 0x0000001A,
    0x00040020, 0x0000001C, 0x00000003, 0x0000001B, 0x0004003B, 0x0000001C, 0x0000001D, 0x00000003,
    0x0004002B, 0x0000000A, 0x0000001E, 0x00000000, 0x0004002B, 0x00000006, 0x00000020, 0x40000000,
    0x0004002B, 0x00000006, 0x00000022, 0x3F800000, 0x0004002B, 0x00000006, 0x00000025, 0x3F000000,
    0x00040020, 0x00000029, 0x00000003, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200F8, 0x00000005, 0x0004003B, 0x00000008, 0x00000009, 0x00000007, 0x0004003D,
    0x0000000A, 0x0000000D, 0x0000000C, 0x000500C4, 0x0000000A, 0x0000000F, 0x0000000D, 0x0000000E,
    0x000500C7, 0x0000000A, 0x00000011, 0x0000000F, 0x00000010, 0x0004006F, 0x00000006, 0x00000012,
    0x00000011, 0x0004003D, 0x0000000A, 0x00000013, 0x0000000C, 0x000500C7, 0x0000000A, 0x00000014,
    0x00000013, 0x00000010, 0x0004006F, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007,
    0x00000016, 0x00000012, 0x00000015, 0x0003003E, 0x00000009, 0x00000016, 0x0004003D, 0x00000007,
    0x0000001F, 0x00000009, 0x0005008E, 0x00000007, 0x00000021, 0x0000001F, 0x00000020, 0x00050050,
    0x00000007, 0x00000023, 0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021,
    0x00000023, 0x00050051, 0x00000006, 0x00000026, 0x00000024, 0x00000000, 0x00050051, 0x00000006,
    0x00000027, 0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x00000028, 0x00000026, 0x00000027,
    0x00000025, 0x00000022, 0x00050041, 0x00000029, 0x0000002A, 0x0000001D, 0x0000001E, 0x0003003E,
    0x0000002A, 0x00000028, 0x000100FD, 0x00010038,
];

struct Target {
    image: ImageId,
    pso: PipelineId,
    bystander: BufferId,
}

fn target(backend: &VulkanBackend) -> Target {
    let bytes = words_to_bytes(VS_FULLSCREEN);
    validate_spirv_bytes(&bytes, "vs_fullscreen");
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let pso = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Vertex,
                Arc::from(bytes),
                HASH_BASE + 1,
                None,
            )),
            ms: None,
            ps: None,
            gs: None,
            stage0_schema: records::schema(),
            ps_schema: records::schema(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                depth_clip_enable: 1,
                ..RasterizerDesc::default()
            },
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: HASH_BASE + 2,
        })
        .expect("create_graphics_pipeline failed");
    let image = backend
        .create_image(
            MemoryPool::Textures,
            &ResourceDesc {
                dimension: DIM_TEXTURE2D,
                alignment: 0,
                width: u64::from(DIM),
                height: DIM,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DxgiFormat::R8G8B8A8_UNORM,
                sample_desc: SampleDesc::default(),
                layout: 0,
                flags: FLAG_ALLOW_RENDER_TARGET,
            },
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create render target failed");
    let bystander = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, 256, true, false)
        .expect("create bystander buffer failed");
    Target { image, pso, bystander }
}

impl Target {
    fn bind(&self, backend: &VulkanBackend, cmd: CmdListHandle, discard: bool) {
        if discard {
            backend.cmd_barrier(
                cmd,
                &[],
                &[TextureBarrier {
                    sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
                    access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
                    layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
                    image: self.image,
                    sub: [0, 1, 0, 1, 0, 1],
                    discard: true,
                }],
                &[],
            );
        }
        let rtv = RtvDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
        };
        backend.cmd_set_render_targets(cmd, &[(self.image, rtv)], None);
        backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
        records::bind_graphics(backend, cmd, self.pso, &records::graphics_words([0; 3], &[], &[]));
        backend.cmd_set_viewports(
            cmd,
            &[Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: DIM as f32,
                height: DIM as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        self.scissor(backend, cmd, DIM as i32);
    }

    fn scissor(&self, backend: &VulkanBackend, cmd: CmdListHandle, right: i32) {
        backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right, bottom: DIM as i32 }]);
    }

    /// A barrier the backend cannot record inside a render pass, so the open pass ends.
    fn split_pass(&self, backend: &VulkanBackend, cmd: CmdListHandle) {
        backend.cmd_barrier(
            cmd,
            &[],
            &[],
            &[BufferBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
                buffer: self.bystander,
                offset: 0,
                size: u64::MAX,
            }],
        );
    }

    fn draw(&self, backend: &VulkanBackend, cmd: CmdListHandle) {
        backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    }

    fn destroy(self, backend: &VulkanBackend) {
        backend.destroy_pipeline(self.pso);
        backend.destroy_image(self.image);
        backend.destroy_buffer(self.bystander);
    }
}

fn readback(backend: &VulkanBackend, words: usize) -> BufferId {
    let rb = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, (words * 8) as u64, false, false)
        .expect("create readback failed");
    let ptr = backend.buffer_mapped_ptr(rb).expect("readback must be mapped");
    unsafe { std::ptr::write_bytes(ptr, 0xAA, words * 8) };
    rb
}

fn read_counts(backend: &VulkanBackend, rb: BufferId, n: usize) -> Vec<u64> {
    let ptr = backend.buffer_mapped_ptr(rb).expect("readback must be mapped");
    unsafe { std::slice::from_raw_parts(ptr.cast::<u64>(), n) }.to_vec()
}

fn occlusion_pool(backend: &VulkanBackend, count: u32) -> QueryPoolHandle {
    backend
        .create_query_pool(QueryKind::Occlusion, count)
        .expect("create occlusion pool failed")
}

#[test]
fn vk_occlusion_split_by_passes_sums_segments_and_empty_resolves_to_zero() {
    let Some(backend) = records::shared() else { return };
    let t = target(backend);
    let pool = occlusion_pool(backend, 4);
    let rb = readback(backend, 4);
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    t.bind(backend, cmd, true);

    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 0);
    t.draw(backend, cmd);
    t.split_pass(backend, cmd);
    t.draw(backend, cmd);
    t.split_pass(backend, cmd);
    t.scissor(backend, cmd, DIM as i32 / 2);
    t.draw(backend, cmd);
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 0);

    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 1);
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 1);

    t.scissor(backend, cmd, DIM as i32);
    t.draw(backend, cmd);
    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 2);
    t.draw(backend, cmd);
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 2);

    backend.cmd_resolve_query_data(cmd, pool, QueryKind::Occlusion, 0, 4, rb, 0);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    assert_eq!(
        read_counts(backend, rb, 4),
        vec![FULL + FULL + FULL / 2, 0, FULL, 0],
        "split query sums its pass segments; empty and never-begun queries resolve to 0"
    );

    backend.destroy_cmd_list(cmd);
    backend.destroy_query_pool(pool);
    backend.destroy_buffer(rb);
    t.destroy(backend);
}

#[test]
fn vk_occlusion_slot_reused_inside_a_pass_on_the_next_recording() {
    let Some(backend) = records::shared() else { return };
    let t = target(backend);
    let pool = occlusion_pool(backend, 1);
    let rb = readback(backend, 2);
    let done = backend.create_fence(0).expect("create fence failed");
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    t.bind(backend, cmd, true);
    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 0);
    t.draw(backend, cmd);
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 0);
    backend.cmd_resolve_query_data(cmd, pool, QueryKind::Occlusion, 0, 1, rb, 0);
    backend.close_cmd_list(cmd).expect("close 1 failed");
    backend
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 1)])
        .expect("submit 1 failed");

    backend.open_cmd_list(cmd).expect("reopen failed");
    t.bind(backend, cmd, false);
    t.scissor(backend, cmd, DIM as i32 / 4);
    t.draw(backend, cmd);
    backend.cmd_begin_query(cmd, pool, QueryKind::Occlusion, 0);
    t.draw(backend, cmd);
    backend.cmd_end_query(cmd, pool, QueryKind::Occlusion, 0);
    backend.cmd_resolve_query_data(cmd, pool, QueryKind::Occlusion, 0, 1, rb, 8);
    backend.close_cmd_list(cmd).expect("close 2 failed");
    backend
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(done, 2)])
        .expect("submit 2 failed");
    assert!(
        backend.fence_wait_cpu(done, 2, FENCE_TIMEOUT_NS).expect("wait failed"),
        "query submits timed out"
    );

    assert_eq!(read_counts(backend, rb, 2), vec![FULL, FULL / 4]);

    backend.destroy_cmd_list(cmd);
    backend.destroy_fence(done);
    backend.destroy_query_pool(pool);
    backend.destroy_buffer(rb);
    t.destroy(backend);
}

#[test]
fn vk_in_flight_query_slot_is_reset_at_list_start_not_inside_the_pass() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        Arc::clone(&timing),
        prof,
    )
    .expect("CmdManager::new failed");

    let pool = timing
        .create_query_pool(QueryKind::Timestamp, 2)
        .expect("create_query_pool failed");
    let readback = resources
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 16, false, false)
        .expect("create readback failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    let blocker = device.create_fence(0).expect("create blocker failed");
    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    let other = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create other cmd list failed");
    cmd_mgr.cmd_write_timestamp(cmd, pool, 0);
    cmd_mgr.cmd_write_timestamp(cmd, pool, 1);
    cmd_mgr.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[(blocker, 1)], &[(fence, 1)])
        .expect("submit failed");

    cmd_mgr.open_cmd_list(cmd).expect("reopen while in flight failed");
    let (_, _, own_needs_reset) = timing
        .mark_and_needs_reset(pool, 0, cmd)
        .expect("mark own slot failed");
    let (_, _, other_needs_reset) = timing
        .mark_and_needs_reset(pool, 1, other)
        .expect("mark other slot failed");
    assert!(
        !own_needs_reset,
        "the list's in-flight slot was reset at its start, so beginning it inside a pass needs no reset"
    );
    assert!(
        other_needs_reset,
        "a list-start reset belongs to that list's recording only"
    );

    let blocker_sem = device.fence_semaphore(blocker).expect("blocker semaphore missing");
    let sig_info = ash::vk::SemaphoreSignalInfo::default().semaphore(blocker_sem).value(1);
    unsafe { device.raw.signal_semaphore(&sig_info) }.expect("signal blocker failed");
    assert!(
        device.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("wait failed"),
        "query submit timed out"
    );
    cmd_mgr.close_cmd_list(cmd).expect("close 2 failed");
    cmd_mgr.destroy_cmd_list(cmd);
    cmd_mgr.destroy_cmd_list(other);
    device.destroy_fence(blocker);
    device.destroy_fence(fence);
    timing.destroy_query_pool(pool);
    resources.destroy_buffer(readback);
}
