use super::*;

#[test]
fn vk_upload_card_rebar_alloc_write_copy() {
    let backend = shared_backend();
    const WORDS: usize = 256;
    let mut pattern = [0u32; WORDS];
    for (i, w) in pattern.iter_mut().enumerate() {
        *w = 0xA1B2_0000u32 ^ (i as u32).wrapping_mul(0x9E37_79B9);
    }
    let byte_len = size_of_val(&pattern) as u64;

    let upload_card = backend
        .create_buffer(
            MemoryKind::UploadCard,
            MemoryPool::Upload,
            byte_len,
            false,
            false,
        )
        .expect("create UploadCard buffer failed");
    assert_ne!(
        backend.buffer_gpu_address(upload_card),
        0,
        "UploadCard buffer must have non-zero GPU VA"
    );
    let card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, byte_len, false, false)
        .expect("create Card buffer failed");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            byte_len,
            false,
            false,
        )
        .expect("create ReadBack buffer failed");

    let upload_ptr = backend
        .buffer_mapped_ptr(upload_card)
        .expect("UploadCard buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("ReadBack buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), upload_ptr, byte_len as usize);
        std::ptr::write_bytes(readback_ptr, 0xEE, byte_len as usize);
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, card, 0, upload_card, 0, byte_len);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: byte_len,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, card, 0, byte_len);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let mut got = [0u32; WORDS];
    unsafe {
        std::ptr::copy_nonoverlapping(
            readback_ptr,
            got.as_mut_ptr().cast::<u8>(),
            byte_len as usize,
        );
    }
    assert_eq!(got, pattern, "UploadCard copy readback mismatch");

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    backend.destroy_buffer(upload_card);
}

#[test]
fn vk_transfer_queue_copy_and_graphics_timeline_sync() {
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
    let card = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create card buffer failed");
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
        *b = ((i.wrapping_mul(53).wrapping_add(17)) & 0xFF) as u8 | 1;
    }
    let upload_ptr = backend
        .buffer_mapped_ptr(upload)
        .expect("upload buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0xAA, TOTAL_BYTES);
    }

    let regions = [
        CopyBufferRegion {
            dst_offset: 64,
            src_offset: 0,
            size: 128,
        },
        CopyBufferRegion {
            dst_offset: 384,
            src_offset: 512,
            size: 256,
        },
        CopyBufferRegion {
            dst_offset: 1536,
            src_offset: 2048,
            size: 512,
        },
    ];

    let fence = backend.create_fence(0).expect("create_fence failed");
    let copy_cmd = backend
        .create_cmd_list(QueueKind::Copy, true)
        .expect("create Copy cmd_list failed");
    backend.cmd_copy_buffer_regions(copy_cmd, card, upload, &regions);
    backend.cmd_barrier(
        copy_cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend
        .close_cmd_list(copy_cmd)
        .expect("close Copy cmd_list failed");
    backend
        .queue_submit(QueueKind::Copy, &[copy_cmd], &[], &[(fence, 1)])
        .expect("Copy queue_submit failed");

    let gfx_cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create Graphics cmd_list failed");
    backend.cmd_copy_buffer_region(gfx_cmd, readback, 0, card, 0, TOTAL_BYTES as u64);
    backend
        .close_cmd_list(gfx_cmd)
        .expect("close Graphics cmd_list failed");
    backend
        .queue_submit(QueueKind::Graphics, &[gfx_cmd], &[(fence, 1)], &[(fence, 2)])
        .expect("Graphics queue_submit failed");

    let signaled = backend
        .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu 2 failed");
    assert!(signaled, "transfer->graphics timeline fence timed out");
    assert!(backend.fence_completed_value(fence) >= 2);

    let mut expected = vec![0u8; TOTAL_BYTES];
    for r in &regions {
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got,
        expected.as_slice(),
        "transfer queue copy -> graphics readback payload mismatch"
    );

    for (i, b) in src_data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(71).wrapping_add(9)) & 0xFF) as u8 | 1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0x55, TOTAL_BYTES);
    }
    let second_region = [CopyBufferRegion {
        dst_offset: 256,
        src_offset: 128,
        size: 1024,
    }];
    backend
        .open_cmd_list(copy_cmd)
        .expect("reopen Copy cmd_list failed");
    backend.cmd_copy_buffer_regions(copy_cmd, card, upload, &second_region);
    backend
        .close_cmd_list(copy_cmd)
        .expect("re-close Copy cmd_list failed");
    backend
        .queue_submit(QueueKind::Copy, &[copy_cmd], &[(fence, 2)], &[(fence, 3)])
        .expect("Copy queue_submit 2 failed");

    backend
        .open_cmd_list(gfx_cmd)
        .expect("reopen Graphics cmd_list failed");
    backend.cmd_copy_buffer_region(gfx_cmd, readback, 0, card, 0, TOTAL_BYTES as u64);
    backend
        .close_cmd_list(gfx_cmd)
        .expect("re-close Graphics cmd_list failed");
    backend
        .queue_submit(QueueKind::Graphics, &[gfx_cmd], &[(fence, 3)], &[(fence, 4)])
        .expect("Graphics queue_submit 2 failed");

    let signaled2 = backend
        .fence_wait_cpu(fence, 4, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu 4 failed");
    assert!(signaled2, "second transfer->graphics timeline fence timed out");
    assert!(backend.fence_completed_value(fence) >= 4);

    expected[256..1280].copy_from_slice(&src_data[128..1152]);
    let got2 = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got2,
        expected.as_slice(),
        "second transfer queue copy -> graphics readback mismatch"
    );

    backend.destroy_cmd_list(gfx_cmd);
    backend.destroy_cmd_list(copy_cmd);
    backend.destroy_fence(fence);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    backend.destroy_buffer(upload);
}
