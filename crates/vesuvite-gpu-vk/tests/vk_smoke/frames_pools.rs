use super::*;
use super::child::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};
use vesuvite_gpu_vk::device::Submit2;
use std::sync::Mutex;

#[test]
fn vk_swapchain_acquire_semaphore_ordering_and_reuse() {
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
        timing,
        prof,
    )
    .expect("CmdManager::new failed");

    let sem_info = ash::vk::SemaphoreCreateInfo::default();
    let acquire_sems = [
        unsafe { device.raw.create_semaphore(&sem_info, None) }.expect("create acq sem 0"),
        unsafe { device.raw.create_semaphore(&sem_info, None) }.expect("create acq sem 1"),
    ];
    let acquire_timeline = device.create_fence(0).expect("create acquire_timeline");
    let frame_fence = device.create_fence(0).expect("create frame_fence");

    let bytes = 16u64;
    let uploads = [
        resources
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
            .expect("upload 0"),
        resources
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
            .expect("upload 1"),
    ];
    let stagings = [
        resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, bytes, false, false)
            .expect("staging 0"),
        resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, bytes, false, false)
            .expect("staging 1"),
    ];
    let readbacks = [
        resources
            .create_buffer(
                MemoryKind::ReadBack,
                MemoryPool::ReadBack,
                bytes,
                false,
                false,
            )
            .expect("readback 0"),
        resources
            .create_buffer(
                MemoryKind::ReadBack,
                MemoryPool::ReadBack,
                bytes,
                false,
                false,
            )
            .expect("readback 1"),
    ];
    let signal_cmds = [
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("signal_cmd 0"),
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("signal_cmd 1"),
    ];
    let render_cmds = [
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("render_cmd 0"),
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("render_cmd 1"),
    ];

    let mut slot_vals = [0u64; 2];
    let mut slot_expected = [0u32; 2];
    for frame in 0..6u32 {
        let slot = (frame as usize) % 2;
        if slot_vals[slot] > 0 {
            assert!(
                device
                    .fence_wait_cpu(acquire_timeline, slot_vals[slot], FENCE_TIMEOUT_NS)
                    .expect("wait acquire_timeline failed"),
                "acquire_timeline timed out before semaphore reuse"
            );
            let rb_ptr = resources
                .buffer_mapped_ptr(readbacks[slot])
                .expect("readback ptr");
            let mut got = [0u32; 4];
            unsafe {
                std::ptr::copy_nonoverlapping(rb_ptr, got.as_mut_ptr().cast::<u8>(), bytes as usize);
            }
            assert_eq!(got, [slot_expected[slot]; 4]);
        }

        let marker = 0xBEEF_0000 | frame;
        let pattern = [marker; 4];
        let up_ptr = resources.buffer_mapped_ptr(uploads[slot]).expect("upload ptr");
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), up_ptr, bytes as usize);
        }

        cmd_mgr
            .open_cmd_list(signal_cmds[slot])
            .expect("open signal_cmd");
        cmd_mgr.cmd_copy_buffer_region(signal_cmds[slot], stagings[slot], 0, uploads[slot], 0, bytes);
        cmd_mgr.cmd_barrier(
            signal_cmds[slot],
            &[],
            &[],
            &[BufferBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
                buffer: stagings[slot],
                offset: 0,
                size: bytes,
            }],
        );
        cmd_mgr
            .close_cmd_list(signal_cmds[slot])
            .expect("close signal_cmd");
        let raw_sig = cmd_mgr.raw_cmd_buf(signal_cmds[slot]).expect("raw sig buf");
        let batch = Submit2 {
            cmd_bufs: &[raw_sig],
            bin_signals: &[acquire_sems[slot]],
            ..Submit2::default()
        };
        device
            .submit_batch(device.reserve_batch(QueueKind::Graphics), &batch, None)
            .expect("submit signal_cmd");

        cmd_mgr
            .open_cmd_list(render_cmds[slot])
            .expect("open render_cmd");
        cmd_mgr.cmd_copy_buffer_region(render_cmds[slot], readbacks[slot], 0, stagings[slot], 0, bytes);
        cmd_mgr
            .close_cmd_list(render_cmds[slot])
            .expect("close render_cmd");
        let seq = u64::from(frame + 1);
        cmd_mgr
            .queue_submit_synced(
                QueueKind::Graphics,
                &[render_cmds[slot]],
                &[],
                &[(frame_fence, seq)],
                &[(acquire_sems[slot], ash::vk::PipelineStageFlags2::ALL_COMMANDS)],
                Some((acquire_timeline, seq)),
            )
            .expect("queue_submit_synced render_cmd");
        slot_vals[slot] = seq;
        slot_expected[slot] = marker;
    }

    for slot in 0..2usize {
        assert!(
            device
                .fence_wait_cpu(acquire_timeline, slot_vals[slot], FENCE_TIMEOUT_NS)
                .expect("final wait acquire_timeline failed"),
            "final acquire_timeline wait timed out"
        );
        let rb_ptr = resources
            .buffer_mapped_ptr(readbacks[slot])
            .expect("readback ptr");
        let mut got = [0u32; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(rb_ptr, got.as_mut_ptr().cast::<u8>(), bytes as usize);
        }
        assert_eq!(got, [slot_expected[slot]; 4]);
    }

    device.wait_idle();
    for slot in 0..2usize {
        cmd_mgr.destroy_cmd_list(signal_cmds[slot]);
        cmd_mgr.destroy_cmd_list(render_cmds[slot]);
        resources.destroy_buffer(readbacks[slot]);
        resources.destroy_buffer(stagings[slot]);
        resources.destroy_buffer(uploads[slot]);
        unsafe {
            device.raw.destroy_semaphore(acquire_sems[slot], None);
        }
    }
    device.destroy_fence(frame_fence);
    device.destroy_fence(acquire_timeline);
}

#[test]
fn vk_pool_bound_dispatch_scratch_reused_across_reopen() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let Some(records::Managers { device, resources, pipelines, cmd: cmd_mgr, .. }) = records::managers(device) else { return };

    let cs_pso = pipelines
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Compute,
                Arc::from(minimal_comp_spv()),
                0x7732_3263_0001,
                None,
            ),
            schema: records::schema(),
            cache_key: 0x7732_3263_0001,
        })
        .expect("create_compute_pipeline failed");
    let sig = pipelines
        .create_command_signature(IndirectKind::Dispatch, 12)
        .expect("create_command_signature failed");
    let arg_buf = resources
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 64, false, false)
        .expect("create arg_buf failed");
    let count_buf = resources
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 16, false, false)
        .expect("create count_buf failed");
    let args: [u32; 3] = [1, 1, 1];
    let count: [u32; 1] = [1];
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.as_ptr().cast::<u8>(),
            resources.buffer_mapped_ptr(arg_buf).expect("arg_buf ptr"),
            size_of_val(&args),
        );
        std::ptr::copy_nonoverlapping(
            count.as_ptr().cast::<u8>(),
            resources.buffer_mapped_ptr(count_buf).expect("count_buf ptr"),
            size_of_val(&count),
        );
    }

    let fence = device.create_fence(0).expect("create_fence failed");
    let blocker = device.create_fence(0).expect("create blocker fence failed");
    let blocker_sem = device
        .fence_semaphore(blocker)
        .expect("blocker semaphore missing");

    let push = records::compute_words([0; 2], &[]);
    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_bind_records(cmd, &records::compute_bind(cs_pso, &push)).expect("bind");
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    let (scratch_a, budget_a) = cmd_mgr
        .dispatch_scratch_buffers(cmd)
        .expect("cmd slot missing");
    let scratch_a = scratch_a.expect("dispatch_scratch must be allocated");
    let budget_a = budget_a.expect("dispatch_budget must be allocated");

    cmd_mgr.close_cmd_list(cmd).expect("close 1 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("submit 1 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait 1 failed"),
        "submit 1 timed out"
    );

    cmd_mgr.open_cmd_list(cmd).expect("reopen after wait failed");
    cmd_mgr.cmd_bind_records(cmd, &records::compute_bind(cs_pso, &push)).expect("bind");
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd),
        Some((Some(scratch_a), Some(budget_a))),
        "completed reopen must keep same dispatch scratch and budget buffers"
    );

    cmd_mgr.close_cmd_list(cmd).expect("close 2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[(blocker, 1)], &[(fence, 2)])
        .expect("submit 2 failed");

    cmd_mgr
        .open_cmd_list(cmd)
        .expect("in-flight reopen failed");
    let after_inflight_open = cmd_mgr.dispatch_scratch_buffers(cmd);
    cmd_mgr.cmd_bind_records(cmd, &records::compute_bind(cs_pso, &push)).expect("bind");
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    let after_inflight_clamp = cmd_mgr.dispatch_scratch_buffers(cmd);
    let scratch_a_alive = resources.get_buffer(scratch_a).is_some();
    let budget_a_alive = resources.get_buffer(budget_a).is_some();

    let sig_info = ash::vk::SemaphoreSignalInfo::default()
        .semaphore(blocker_sem)
        .value(1);
    unsafe { device.raw.signal_semaphore(&sig_info) }.expect("signal blocker failed");
    assert!(
        device
            .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
            .expect("wait 2 failed"),
        "submit 2 timed out"
    );

    assert_eq!(after_inflight_open, Some((None, None)));
    let (Some(scratch_b), Some(budget_b)) = after_inflight_clamp.expect("slot missing") else {
        panic!("expected new pool to allocate dispatch scratch and budget");
    };
    assert_ne!(scratch_b, scratch_a);
    assert_ne!(budget_b, budget_a);
    assert!(
        scratch_a_alive && budget_a_alive,
        "deferred pool must keep dispatch scratch and budget attached"
    );

    cmd_mgr.close_cmd_list(cmd).expect("close 3 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 3)])
        .expect("submit 3 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 3, FENCE_TIMEOUT_NS)
            .expect("wait 3 failed"),
        "submit 3 timed out"
    );

    let cmd2 = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create cmd2 failed");
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd2),
        Some((Some(scratch_a), Some(budget_a))),
        "recycled pool must return original dispatch scratch and budget buffers"
    );
    cmd_mgr.cmd_bind_records(cmd2, &records::compute_bind(cs_pso, &push)).expect("bind");
    cmd_mgr.cmd_execute_indirect(cmd2, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd2),
        Some((Some(scratch_a), Some(budget_a))),
        "reusing recycled pool must not re-create dispatch scratch or budget buffers"
    );
    cmd_mgr.close_cmd_list(cmd2).expect("close cmd2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd2], &[], &[(fence, 4)])
        .expect("submit 4 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 4, FENCE_TIMEOUT_NS)
            .expect("wait 4 failed"),
        "submit 4 timed out"
    );

    cmd_mgr.destroy_cmd_list(cmd2);
    cmd_mgr.destroy_cmd_list(cmd);
    device.destroy_fence(blocker);
    device.destroy_fence(fence);
    pipelines.destroy_command_signature(sig);
    pipelines.destroy_pipeline(cs_pso);
    resources.destroy_buffer(count_buf);
    resources.destroy_buffer(arg_buf);
}

#[test]
fn vk_host_query_reset_after_fence_and_inflight_fallback() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.host_query_reset() {
        return device_gate::skip("the device has no hostQueryReset");
    }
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
        .create_query_pool(QueryKind::Timestamp, 4)
        .expect("create_query_pool failed");
    let readback = resources
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 32, false, false)
        .expect("create readback failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    let blocker = device.create_fence(0).expect("create blocker failed");
    let blocker_sem = device
        .fence_semaphore(blocker)
        .expect("blocker semaphore missing");

    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_write_timestamp(cmd, pool, 0);
    cmd_mgr.cmd_write_timestamp(cmd, pool, 1);
    cmd_mgr.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close 1 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("submit 1 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait 1 failed"),
        "query submit 1 timed out"
    );

    let (_, _, needs_reset_0) = timing
        .mark_and_needs_reset(pool, 0, cmd)
        .expect("mark_and_needs_reset 0 failed");
    let (_, _, needs_reset_1) = timing
        .mark_and_needs_reset(pool, 1, cmd)
        .expect("mark_and_needs_reset 1 failed");
    assert!(
        !needs_reset_0 && !needs_reset_1,
        "retired resolved query range must host-reset without in-list reset"
    );

    cmd_mgr.open_cmd_list(cmd).expect("open 2 failed");
    cmd_mgr.cmd_write_timestamp(cmd, pool, 0);
    cmd_mgr.cmd_write_timestamp(cmd, pool, 1);
    cmd_mgr.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close 2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[(blocker, 1)], &[(fence, 2)])
        .expect("submit 2 failed");

    let (_, _, inflight_needs_reset) = timing
        .mark_and_needs_reset(pool, 0, cmd)
        .expect("in-flight mark_and_needs_reset failed");

    let sig_info = ash::vk::SemaphoreSignalInfo::default()
        .semaphore(blocker_sem)
        .value(1);
    unsafe { device.raw.signal_semaphore(&sig_info) }.expect("signal blocker failed");
    assert!(
        device
            .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
            .expect("wait 2 failed"),
        "query submit 2 timed out"
    );

    assert!(
        inflight_needs_reset,
        "in-flight query range must fall back to in-list vkCmdResetQueryPool"
    );

    let ptr = resources
        .buffer_mapped_ptr(readback)
        .expect("readback mapped ptr");
    let mut timestamps = [0u64; 2];
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, timestamps.as_mut_ptr().cast::<u8>(), 16);
    }
    assert!(
        timestamps[1] >= timestamps[0],
        "expected monotonic timestamps: {timestamps:?}"
    );

    cmd_mgr.destroy_cmd_list(cmd);
    device.destroy_fence(blocker);
    device.destroy_fence(fence);
    timing.destroy_query_pool(pool);
    resources.destroy_buffer(readback);
}

#[test]
fn vk_copy_buffer_regions_batched() {
    let backend = shared_backend();
    const TOTAL_BYTES: usize = 4096;

    let upload = backend
        .create_buffer(
            MemoryKind::Upload,
            MemoryPool::Upload,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create upload buffer failed");
    let dst = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create dst buffer failed");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create readback buffer failed");

    let mut src_data = vec![0u8; TOTAL_BYTES];
    for (i, b) in src_data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(0x5A)) & 0xFF) as u8 | 1;
    }
    let upload_ptr = backend
        .buffer_mapped_ptr(upload)
        .expect("upload buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0xCC, TOTAL_BYTES);
    }

    let regions = [
        CopyBufferRegion {
            dst_offset: 128,
            src_offset: 64,
            size: 96,
        },
        CopyBufferRegion {
            dst_offset: 512,
            src_offset: 512,
            size: 256,
        },
        CopyBufferRegion {
            dst_offset: 1024,
            src_offset: 0,
            size: 0,
        },
        CopyBufferRegion {
            dst_offset: 1536,
            src_offset: 1024,
            size: 192,
        },
        CopyBufferRegion {
            dst_offset: 2560,
            src_offset: 3072,
            size: 512,
        },
    ];

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_regions(cmd, dst, upload, &[]);
    backend.cmd_copy_buffer_regions(
        cmd,
        dst,
        upload,
        &[CopyBufferRegion {
            dst_offset: 0,
            src_offset: 0,
            size: 0,
        }],
    );
    backend.cmd_copy_buffer_regions(cmd, dst, upload, &regions);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: dst,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, dst, 0, TOTAL_BYTES as u64);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let mut expected = vec![0u8; TOTAL_BYTES];
    for r in &regions {
        if r.size == 0 {
            continue;
        }
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(got, expected.as_slice(), "inline batched regions mismatch");

    let dst_many = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create dst_many buffer failed");
    let mut many_regions = Vec::with_capacity(40);
    for i in 0..40u64 {
        many_regions.push(CopyBufferRegion {
            dst_offset: i * 96 + 16,
            src_offset: i * 96,
            size: 48,
        });
    }
    unsafe {
        std::ptr::write_bytes(readback_ptr, 0xCC, TOTAL_BYTES);
    }
    backend.open_cmd_list(cmd).expect("open_cmd_list failed");
    backend.cmd_copy_buffer_regions(cmd, dst_many, upload, &many_regions);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: dst_many,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, dst_many, 0, TOTAL_BYTES as u64);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let mut expected_many = vec![0u8; TOTAL_BYTES];
    for r in &many_regions {
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected_many[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got_many = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got_many,
        expected_many.as_slice(),
        "heap batched regions mismatch"
    );

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(dst_many);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(dst);
    backend.destroy_buffer(upload);
}

/// The GLSL `SET1_SAMPLER_CS` was built from (glslangValidator -V --target-env vulkan1.3).
#[allow(dead_code)]
const SET1_SAMPLER_CS_GLSL: &str = r#"#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) uniform texture2D tex[4];
layout(set=0,binding=2) buffer B { uint v[]; } b[4];
layout(set=1,binding=0) uniform sampler smp;
void main(){ if (gl_GlobalInvocationID.x == 99999u) { b[0].v[0] = floatBitsToUint(textureLod(sampler2D(tex[0], smp), vec2(0.0), 0.0).x);} }
"#;

const SET1_SAMPLER_CS: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000034, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00000018, 0x0000001f,
    0x00000025, 0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00030003,
    0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00080005, 0x00000009,
    0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00030005, 0x00000014,
    0x00000042, 0x00040006, 0x00000014, 0x00000000, 0x00000076, 0x00030005, 0x00000018, 0x00000062,
    0x00030005, 0x0000001f, 0x00786574, 0x00030005, 0x00000025, 0x00706d73, 0x00040047, 0x00000009,
    0x0000000b, 0x0000001c, 0x00040047, 0x00000013, 0x00000006, 0x00000004, 0x00030047, 0x00000014,
    0x00000002, 0x00050048, 0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000018,
    0x00000021, 0x00000002, 0x00040047, 0x00000018, 0x00000022, 0x00000000, 0x00040047, 0x0000001f,
    0x00000021, 0x00000000, 0x00040047, 0x0000001f, 0x00000022, 0x00000000, 0x00040047, 0x00000025,
    0x00000021, 0x00000000, 0x00040047, 0x00000025, 0x00000022, 0x00000001, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017,
    0x00000007, 0x00000006, 0x00000003, 0x00040020, 0x00000008, 0x00000001, 0x00000007, 0x0004003b,
    0x00000008, 0x00000009, 0x00000001, 0x0004002b, 0x00000006, 0x0000000a, 0x00000000, 0x00040020,
    0x0000000b, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x0000000e, 0x0001869f, 0x00020014,
    0x0000000f, 0x0003001d, 0x00000013, 0x00000006, 0x0003001e, 0x00000014, 0x00000013, 0x0004002b,
    0x00000006, 0x00000015, 0x00000004, 0x0004001c, 0x00000016, 0x00000014, 0x00000015, 0x00040020,
    0x00000017, 0x0000000c, 0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x0000000c, 0x00040015,
    0x00000019, 0x00000020, 0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00030016,
    0x0000001b, 0x00000020, 0x00090019, 0x0000001c, 0x0000001b, 0x00000001, 0x00000000, 0x00000000,
    0x00000000, 0x00000001, 0x00000000, 0x0004001c, 0x0000001d, 0x0000001c, 0x00000015, 0x00040020,
    0x0000001e, 0x00000000, 0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000000, 0x00040020,
    0x00000020, 0x00000000, 0x0000001c, 0x0002001a, 0x00000023, 0x00040020, 0x00000024, 0x00000000,
    0x00000023, 0x0004003b, 0x00000024, 0x00000025, 0x00000000, 0x0003001b, 0x00000027, 0x0000001c,
    0x00040017, 0x00000029, 0x0000001b, 0x00000002, 0x0004002b, 0x0000001b, 0x0000002a, 0x00000000,
    0x0005002c, 0x00000029, 0x0000002b, 0x0000002a, 0x0000002a, 0x00040017, 0x0000002c, 0x0000001b,
    0x00000004, 0x00040020, 0x00000030, 0x0000000c, 0x00000006, 0x0004002b, 0x00000006, 0x00000032,
    0x00000001, 0x0006002c, 0x00000007, 0x00000033, 0x00000032, 0x00000032, 0x00000032, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000b,
    0x0000000c, 0x00000009, 0x0000000a, 0x0004003d, 0x00000006, 0x0000000d, 0x0000000c, 0x000500aa,
    0x0000000f, 0x00000010, 0x0000000d, 0x0000000e, 0x000300f7, 0x00000012, 0x00000000, 0x000400fa,
    0x00000010, 0x00000011, 0x00000012, 0x000200f8, 0x00000011, 0x00050041, 0x00000020, 0x00000021,
    0x0000001f, 0x0000001a, 0x0004003d, 0x0000001c, 0x00000022, 0x00000021, 0x0004003d, 0x00000023,
    0x00000026, 0x00000025, 0x00050056, 0x00000027, 0x00000028, 0x00000022, 0x00000026, 0x00070058,
    0x0000002c, 0x0000002d, 0x00000028, 0x0000002b, 0x00000002, 0x0000002a, 0x00050051, 0x0000001b,
    0x0000002e, 0x0000002d, 0x00000000, 0x0004007c, 0x00000006, 0x0000002f, 0x0000002e, 0x00070041,
    0x00000030, 0x00000031, 0x00000018, 0x0000001a, 0x0000001a, 0x0000001a, 0x0003003e, 0x00000031,
    0x0000002f, 0x000200f9, 0x00000012, 0x000200f8, 0x00000012, 0x000100fd, 0x00010038,
];

const F19_CHILD: &str = "frames_pools::vk_plain_set1_sampler_child";
const F19_DESCBUF_CHILD: &str = "frames_pools::vk_descbuf_set1_sampler_child";
const VVL_08600: &str = "VUID-vkCmdDispatchIndirect-None-08600";
const VVL_07988: &str = "VUID-VkComputePipelineCreateInfo-layout-07988";

pub(super) struct ValidationTap(Mutex<Vec<String>>);

struct MessageOf(String);

impl tracing::field::Visit for MessageOf {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl tracing::Subscriber for &'static ValidationTap {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "vesuvite_gpu_vk::validation"
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut msg = MessageOf(String::new());
        event.record(&mut msg);
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(msg.0);
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

pub(super) fn tap_validation() -> &'static ValidationTap {
    static TAP: ValidationTap = ValidationTap(Mutex::new(Vec::new()));
    let _ = tracing::subscriber::set_global_default(&TAP);
    &TAP
}

pub(super) fn tap_count(tap: &ValidationTap, vuid: &str) -> usize {
    tap.0.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|m| m.contains(vuid)).count()
}

struct Managers {
    device: Arc<VkDevice>,
    descriptors: Arc<DescriptorManager>,
    pipelines: Arc<PipelineManager>,
    cmd_mgr: CmdManager,
}

fn classic_managers() -> Managers {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources)).expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors)).expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(Arc::clone(&device), Arc::clone(&resources), Arc::clone(&descriptors)));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        timing,
        prof,
    )
    .expect("CmdManager::new failed");
    Managers { device, descriptors, pipelines, cmd_mgr }
}

pub(super) fn static_sampler(register: u32) -> StaticSamplerDesc {
    StaticSamplerDesc {
        shader_register: register,
        register_space: 0,
        shader_visibility: 0,
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    }
}

// Records two indirect dispatches of the set 1 sampler shader (the second after a plain pipeline) and submits them.
fn dispatch_set1_sampler_cs(m: &records::Managers, samplers: Vec<StaticSamplerDesc>, hash: u64) {
    let bytes: Vec<u8> = SET1_SAMPLER_CS.iter().flat_map(|w| w.to_le_bytes()).collect();
    let pso = m
        .pipelines
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Compute,
                Arc::from(bytes.as_slice()),
                hash,
                None,
            ),
            schema: StageBindingSchema { static_samplers: samplers, ..records::schema() },
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed");
    let plain = m
        .pipelines
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Compute,
                Arc::from(minimal_comp_spv()),
                hash + 1,
                None,
            ),
            schema: records::schema(),
            cache_key: hash + 1,
        })
        .expect("create plain compute pipeline failed");
    let sig = m.pipelines.create_command_signature(IndirectKind::Dispatch, 12).expect("create_command_signature failed");
    let args = m
        .resources
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 64, false, false)
        .expect("create arg buffer failed");
    unsafe {
        let dispatch: [u32; 3] = [1, 1, 1];
        std::ptr::copy_nonoverlapping(
            dispatch.as_ptr().cast::<u8>(),
            m.resources.buffer_mapped_ptr(args).expect("arg ptr"),
            size_of_val(&dispatch),
        );
    }
    let fence = m.device.create_fence(0).expect("create_fence failed");
    let cmd = m.cmd.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list failed");
    let push = records::compute_words([0; 2], &[]);
    let bind = |pipeline| m.cmd.cmd_bind_records(cmd, &records::compute_bind(pipeline, &push)).expect("bind");
    for _ in 0..2 {
        bind(pso);
        m.cmd.cmd_execute_indirect(cmd, sig, 1, args, 0, None);
        bind(plain);
        bind(pso);
        m.cmd.cmd_execute_indirect(cmd, sig, 1, args, 0, None);
    }
    m.cmd.close_cmd_list(cmd).expect("close failed");
    m.cmd.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).expect("submit failed");
    assert!(m.device.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("wait failed"), "submit timed out");
    m.device.wait_idle();
    m.cmd.destroy_cmd_list(cmd);
    m.device.destroy_fence(fence);
    m.pipelines.destroy_command_signature(sig);
    m.pipelines.destroy_pipeline(pso);
    m.pipelines.destroy_pipeline(plain);
    m.resources.destroy_buffer(args);
}

/// The managers on a device with validation, or what the child says where there are none.
fn validated_managers() -> Result<records::Managers, ChildOutcome> {
    let device = VkDevice::new(VkInstance::new(&[]).expect("VkInstance::new failed"), &[]).expect("VkDevice::new failed");
    if !device.instance.validation_enabled {
        return Err(ChildOutcome::Skipped("VK_LAYER_KHRONOS_validation is not installed".into()));
    }
    records::managers(device).ok_or_else(|| ChildOutcome::Skipped("no final set 0".into()))
}

#[test]
fn vk_plain_set_indirect_dispatch_finds_the_set1_sampler_its_layout_carries() {
    // Its first half is what the validation layer says of a pipeline; of a shader object it says nothing there. Objects with a sampler: `compute_objects`.
    let envs = [("VSV_VK_DEBUG", "1"), ("VSV_VK_DESC_BUFFER", "0"), ("VSV_VK_FINAL_SET", "plain"), ("VSV_VK_COMPUTE_OBJECTS", "0")];
    run_set0_child(F19_CHILD, &envs, &["VSV_FRAME_LATENCY"]).ran();
}

#[test]
#[ignore]
// The module names set 1 binding 0; without samplers the layout's set 1 is empty and no bind fills it, so creation must raise 07988 and each dispatch 08600 (the e4a9f58e3acfcf7b replacement, F19).
fn vk_plain_set1_sampler_child() {
    if !set0_child_active(F19_CHILD) {
        return;
    }
    let tap = tap_validation();
    let m = match validated_managers() {
        Ok(m) => m,
        Err(why) => return set0_child_done(why),
    };
    assert!(!m.descriptors.uses_descriptor_buffer(), "the child asks for plain sets");
    dispatch_set1_sampler_cs(&m, Vec::new(), 0xF19_0001);
    assert!(tap_count(tap, VVL_08600) > 0, "validation is active but the control layout without the sampler raised no 08600");
    assert!(tap_count(tap, VVL_07988) > 0, "a layout without the sampler is also refused at pipeline creation");
    let before = tap_count(tap, "VUID-");
    dispatch_set1_sampler_cs(&m, vec![static_sampler(0)], 0xF19_0011);
    assert_eq!(tap_count(tap, "VUID-"), before, "a layout that carries the static sampler binds set 1 at every indirect dispatch");
    set0_child_done(ChildOutcome::Ran);
}

#[test]
fn vk_descbuf_indirect_dispatch_finds_the_set1_sampler_its_layout_carries() {
    let envs = [("VSV_VK_DEBUG", "1"), ("VSV_VK_DESC_BUFFER", "1"), ("VSV_VK_FINAL_SET", "buffer"), ("VSV_VK_COMPUTE_OBJECTS", "0")];
    run_set0_child(F19_DESCBUF_CHILD, &envs, &["VSV_FRAME_LATENCY"]).ran();
}

#[test]
#[ignore]
// As the plain child, with an embedded sampler: creation must raise 07988 as there; 08600 speaks of bound sets, which descriptor buffers have none of (F19).
fn vk_descbuf_set1_sampler_child() {
    if !set0_child_active(F19_DESCBUF_CHILD) {
        return;
    }
    let tap = tap_validation();
    let m = match validated_managers() {
        Ok(m) => m,
        Err(why) => return set0_child_done(why),
    };
    assert!(m.descriptors.uses_descriptor_buffer(), "a final set in a descriptor buffer");
    dispatch_set1_sampler_cs(&m, Vec::new(), 0xF19_0101);
    assert!(tap_count(tap, VVL_07988) > 0, "validation is active but the control layout without the sampler raised no 07988");
    let before_vuid = tap_count(tap, "VUID-");
    dispatch_set1_sampler_cs(&m, vec![static_sampler(0)], 0xF19_0111);
    assert_eq!(
        tap_count(tap, "VUID-"),
        before_vuid,
        "a descbuf layout that carries the embedded static sampler produces zero VVL errors across indirect dispatches"
    );
    set0_child_done(ChildOutcome::Ran);
}
