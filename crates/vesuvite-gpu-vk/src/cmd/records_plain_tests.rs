//! The final set 0 in both of its forms: every test of the records interface again beside a plain set, and one program that reads all its arrays of buffers, held against the same numbers in each form. The form is chosen as the device is made, so each case is a process of its own.

use vesuvite_gpu_abi::graphics_heap::{CARD, HELD, ROOM};
use vesuvite_gpu_abi::{BufferUavDesc, ImageSrvDesc, Writers};

use super::*;

const SWITCH: &str = "VSV_VK_FINAL_SET";
const CASE: &str = "VSV_TEST_FINAL_SET_CASE";
const DONE: &str = "final set case done";

/// Runs the tests that `named` picks in a process whose final set is `form`, with or without the validation `layers`; what they printed.
fn beside(form: &str, objects: bool, layers: bool, named: &[&str]) -> String {
    let out = std::process::Command::new("timeout")
        .args(["-k", "5", "120"])
        .arg(std::env::current_exe().expect("current_exe"))
        .args(named)
        .args(["--nocapture", "--test-threads=1"])
        .env(SWITCH, form)
        .env(CASE, form)
        .env("VSV_VK_DEBUG", if layers { "1" } else { "0" })
        .env("VSV_VK_COMPUTE_OBJECTS", if objects { "1" } else { "0" })
        .output()
        .expect("the process");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{form}, objects {objects}, {named:?}: {}\n{said}", out.status);
    said
}

#[test]
fn the_tests_beside_hold_with_a_plain_set() {
    if require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)).is_none() || std::env::var_os(CASE).is_some() {
        return;
    }
    for objects in [false, true] {
        let said = beside("plain", objects, true, &["cmd::records::tests::", "--skip", "records::tests::plain::"]);
        let passed = said.lines().find_map(|line| line.strip_prefix("test result: ok. ")?.split(' ').next()?.parse::<u32>().ok()).expect("a result");
        assert!(passed >= 18, "{passed} tests ran: {said}");
    }
}

#[test]
fn both_forms_show_every_kind_of_buffer_and_null_where_it_was_freed() {
    if require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)).is_none() || std::env::var_os(CASE).is_some() {
        return;
    }
    for (form, objects) in [("plain", true), ("plain", false), ("buffer", false)] {
        assert!(beside(form, objects, true, &["--exact", "cmd::records::tests::plain::case_in_a_fresh_process", "--ignored"]).contains(DONE));
    }
}

const RAW: u32 = 400;
/// Slots of a pair.
const TYPED: u32 = 402;
const STORE: u32 = 404;
/// Where the title's memory holds the test's bytes: in the graphics heap, and one uniform window.
const AT: u64 = CARD.at + (3 << 20) + 0x40;
const WORDS_THERE: u32 = 4096;

const PAINTED: u32 = 0xA1B2_C3D4;

/// An image of 4 by 4 texels, each [`PAINTED`], for shaders to read.
fn a_picture(backend: &VulkanBackend) -> ImageId {
    let image = image_of(backend, 4, 4, DxgiFormat::R32_UINT, 0);
    let from = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 1024, false, false).expect("upload");
    // SAFETY: four rows of 256 bytes, mapped and new.
    unsafe { backend.buffer_mapped_ptr(from).expect("mapped").cast::<[u32; 256]>().write([PAINTED; 256]) };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    backend.cmd_copy_texture_region(cmd, &TextureCopyLocation::SubresourceIndex { image, subresource: 0 }, [0; 3], &mesh::footprint(from, DxgiFormat::R32_UINT, 4, 4, 256), None);
    let ready = mesh::barrier(image, [BarrierSync::COPY, BarrierSync::ALL_SHADING], [BarrierAccess::COPY_DEST, BarrierAccess::SHADER_RESOURCE], [BarrierLayout::COPY_DEST, BarrierLayout::SHADER_RESOURCE]);
    backend.cmd_barrier(cmd, &[], &[ready], &[]);
    backend.close_cmd_list(cmd).expect("close");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit");
    backend.wait_idle();
    image
}

fn there(i: u32) -> u32 {
    0x5EED_0000 | i
}

/// Two buffers over one memory, as the title's that share pages where the card has little room (`vesuvite-gpu/src/poolheap.rs`): `RAW`, `TYPED` and `STORE` show the long one,
/// whichever was made last. `read` runs the program for a row and a word of the views.
fn buffers_at_one_address(backend: &VulkanBackend, slots: vesuvite_gpu_abi::DescHeapHandle, plain: bool, read: &dyn Fn(u32, u32) -> [u32; 8]) {
    const KB: u64 = 1024;
    const SHORT: u64 = 64 * KB;
    const LONG: u64 = 256 * KB;
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::AliasPool, 4 * LONG, false).expect("a heap");
    let from = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, LONG, true, false).expect("upload");
    let word = |turn: u32, i: u32| 0xA11A_0000 + (turn << 20) + i;
    let fill = |turn: u32, to| {
        let at = backend.buffer_mapped_ptr(from).expect("mapped").cast::<u32>();
        // SAFETY: LONG mapped bytes that no list reads.
        (0..LONG as u32 / 4).for_each(|i| unsafe { at.add(i as usize).write_volatile(word(turn, i)) });
        vesuvite_core::wc::fence();
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        backend.cmd_copy_buffer_region(cmd, to, 0, from, 0, LONG);
        backend.close_cmd_list(cmd).expect("close");
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit");
        backend.wait_idle();
    };
    let make = |turn: u32, size| backend.create_placed_buffer(heap, u64::from(turn) * LONG, size, true).expect("placed");
    let count = crate::resource::address_counts;
    // The word of the long one behind the end of the short one.
    let behind = (SHORT / 4) as u32 + 7;
    // A view past the end of every buffer is null in a plain set; in a descriptor buffer it is an address, and the validation layers say that no buffer holds it.
    for turn in 0..if plain { 3 } else { 2 } {
        let (short, long) = match turn {
            0 => (make(turn, SHORT), Some(make(turn, LONG))),
            1 => {
                let long = make(turn, LONG);
                (make(turn, SHORT), Some(long))
            }
            _ => (make(turn, SHORT), None),
        };
        let at = backend.buffer_gpu_address(short);
        let show = || {
            assert_eq!(backend.write_final_buffer_later(RAW, at, LONG), ViewWrite::Written);
            backend.send_final_buffers(Writers::All);
        };
        let row = 20 + 3 * turn;
        let Some(long) = long else {
            let came = crate::descriptors::DescriptorManager::test_came_later;
            show();
            let null = read(row, behind);
            assert_eq!(null[..2], [0, 0], "no buffer holds it: null");
            // One that holds it comes: said once and no more, as lists that reach the slot may run.
            let before = came();
            let long = make(turn, LONG);
            assert_eq!(backend.buffer_gpu_address(long), at);
            assert_eq!(read(row, behind)[..2], [0, 0]);
            for _ in 0..2 {
                backend.send_final_buffers(Writers::All);
                assert_eq!(came() - before, 1);
            }
            // Written again, it shows; and then nothing waits for a buffer.
            fill(turn, long);
            show();
            assert_eq!(read(row + 1, behind)[..2], [word(turn, behind), (LONG / 4) as u32]);
            let other = make(turn, 2 * LONG);
            assert_eq!(backend.final_buffer_is(RAW, at, LONG), Some(true), "long stays valid beside a newer buffer at the same address");
            backend.send_final_buffers(Writers::All);
            assert_eq!(came() - before, 1);
            backend.destroy_buffer(other);
            backend.clear_final_slots(&[RAW]);
            [short, long].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
            continue;
        };
        assert_eq!(backend.buffer_gpu_address(long), at, "the driver gives both one address, or this test shows nothing");
        fill(turn, long);
        let before = count();
        show();
        assert_eq!(backend.final_buffer_is(RAW, at, LONG), Some(true), "turn {turn}: long range while both buffers live");
        let desc = BufferSrvDesc { format: DxgiFormat::R32_UINT, first_element: 0, num_elements: (LONG / 4) as u32, ..Default::default() };
        assert_eq!(backend.write_srv_buffer_checked(slots, TYPED, long, &desc), ViewWrite::Written);
        let desc = BufferUavDesc { format: DxgiFormat::R32_UINT, first_element: 0, num_elements: (LONG / 4) as u32, ..Default::default() };
        assert_eq!(backend.write_uav_buffer_checked(slots, STORE, long, &desc), ViewWrite::Written);
        let (said, words) = (word(turn, behind), (LONG / 4) as u32);
        assert_eq!(read(row, behind)[..6], [said, words, said, words, said, words]);
        assert_eq!(count()[1], before[1], "no view was cut");
        // The number of a buffer goes by nothing, so the short one may be found first in either turn or in none.
        eprintln!("{} views passed the short one", count()[0] - before[0]);
        backend.clear_final_slots(&[RAW, TYPED, STORE]);
        [short, long].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
    }
    backend.destroy_buffer(from);
    backend.destroy_heap(heap);
}

#[test]
#[ignore = "a case of both_forms_show_every_kind_of_buffer_and_null_where_it_was_freed"]
fn case_in_a_fresh_process() {
    let Ok(form) = std::env::var(CASE) else { return };
    let backend = VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the start");
    let heap = backend.graphics_heap().filter(|heap| heap.at_title_address()).expect("the heap at the title's address");
    let set = backend.create_final_set(FINAL_VIEW_SLOTS).expect("the final set");
    assert_eq!((backend.test_device().plain_final_set, set.nulls_freed), (form == "plain", form == "plain"));
    backend.check_records(0, FINAL_VIEW_SLOTS).expect("the records interface");
    // An object that reads typed buffers through a plain set is what the driver gets right.
    assert_eq!(backend.test_device().makes_title_objects(), std::env::var("VSV_VK_COMPUTE_OBJECTS").as_deref() == Ok("1"));

    let cpu = heap.cpu.expect("the CPU writes the heap").get() + (AT - CARD.at) as usize;
    // SAFETY: the mapping holds the whole heap, and no list runs yet.
    (0..WORDS_THERE).for_each(|i| unsafe { (cpu as *mut u32).add(i as usize).write_volatile(there(i)) });
    vesuvite_core::wc::fence();

    let rows = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Bind, 4096, true, false).expect("rows");
    assert_eq!(backend.write_final_buffer(ROWS_SLOT, backend.buffer_gpu_address(rows), 4096), ViewWrite::Written, "a buffer outside the title's windows");
    let pipeline = backend.create_compute_pipeline(&compute(RECORDS, include_bytes!("records_shaders/kinds.comp.spv"))).expect("pipeline");

    let first = (AT - CARD.at) / 4;
    let typed = |slot, from: u64, count| {
        let desc = BufferSrvDesc { format: DxgiFormat::R32_UINT, first_element: first + from, num_elements: count, ..Default::default() };
        assert_eq!(backend.write_srv_buffer_checked(set.heap, slot, heap.buffer, &desc), ViewWrite::Written);
    };
    let store = |slot, from: u64, count| {
        let desc = BufferUavDesc { format: DxgiFormat::R32_UINT, first_element: first + from, num_elements: count, ..Default::default() };
        assert_eq!(backend.write_uav_buffer_checked(set.heap, slot, heap.buffer, &desc), ViewWrite::Written);
    };
    let window = ((AT - ROOM.at) / (32 << 10)) as u32;
    let in_window = ((AT - ROOM.at) % (32 << 10) / 16) as u32;
    // Word `at` of each view; the typed store leaves `leaves` there.
    let run_with = |pipeline, row: u32, at: u32, leaves: u32| -> [u32; 8] {
        let mut words = [0; WORDS];
        words[5] = row;
        words[8..15].copy_from_slice(&[RAW, TYPED, STORE, window, at, in_window, leaves]);
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        backend.cmd_bind_records(cmd, &RecordsBind { compute: true, pipeline: Some(pipeline), push: &words, first: 0..64, pixel: 64..64 }).expect("bind");
        backend.cmd_dispatch(cmd, 1, 1, 1);
        assert_eq!(backend.cmd_fault(cmd), None);
        backend.close_cmd_list(cmd).expect("close");
        backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[]).expect("submit");
        backend.wait_idle();
        let said = backend.test_device().instance.take_debug_messages();
        assert!(said.is_empty(), "the validation layers say nothing: {said:#?}");
        // SAFETY: the card is done, and the buffer holds 128 rows.
        unsafe { backend.buffer_mapped_ptr(rows).expect("mapped").cast::<[u32; 8]>().add(row as usize).read_volatile() }
    };
    let run = |row, at, leaves| run_with(pipeline, row, at, leaves);
    let window_reads = there(1);

    // One through an outbox, two typed ones at places of their own.
    assert_eq!(backend.write_final_buffer_later(RAW, AT + 0x100, 400), ViewWrite::Written);
    assert_eq!(backend.send_final_buffers(Writers::All), 1);
    typed(TYPED, 256, 77);
    store(STORE, 512, 50);
    assert_eq!(run(0, 9, 0xAB), [there(64 + 9), 100, there(256 + 9), 77, there(512 + 9), 50, window_reads, 0x600D]);
    assert_eq!(run(1, 9, 0xAC)[4], 0xAB, "what the typed store left");
    assert_eq!(run(2, 99, 1), [there(64 + 99), 100, 0, 77, 0, 50, window_reads, 0x600D], "past the end of the typed ones");

    // Other views in the same slots, once no list runs: a pair is cleared before, a buffer's slot need not be.
    backend.clear_final_slots(&[TYPED, STORE]);
    assert_eq!(run(3, 0, 1), [there(64), 100, 0, 0, 0, 0, window_reads, 0x600D], "null where they were");
    typed(TYPED, 1024, 5);
    store(STORE, 2048, 6);
    assert_eq!(backend.write_final_buffer_later(RAW, AT + 0x3000, 64), ViewWrite::Written);
    assert_eq!(run(4, 3, 2)[0], there(64 + 3), "nothing shows before it is sent");
    assert_eq!(backend.send_final_buffers(Writers::Caller), 1);
    assert_eq!(run(5, 3, 3), [there(3072 + 3), 16, there(1024 + 3), 5, 2, 6, window_reads, 0x600D]);

    // A slot that changes its kind shows null in the array it left.
    typed(RAW, 8, 9);
    assert_eq!(backend.write_final_buffer(TYPED, AT + 0x100, 64), ViewWrite::Written);
    assert_eq!(run(6, 1, 4)[..4], [there(8 + 1), 9, 0, 0], "a typed view has a raw twin, a raw one no typed twin");
    backend.clear_final_slots(&[RAW, TYPED, STORE]);
    assert_eq!(run(7, 1, 5), [0, 0, 0, 0, 0, 0, window_reads, 0x600D]);
    assert_eq!(backend.final_buffer_is(RAW, AT, 64), Some(false));
    assert_eq!(backend.write_final_buffer(RAW, AT, 64), ViewWrite::Written);
    assert_eq!(backend.final_buffer_is(RAW, AT, 64), Some(true), "{form}: these bytes");
    assert_eq!(backend.final_buffer_is(RAW, AT, 48), Some(false), "{form}: 16 bytes less");
    assert_eq!(backend.final_buffer_is(RAW, AT + 16, 64), Some(false), "{form}: 16 bytes further on");
    assert_eq!(backend.final_buffer_is(TYPED, AT, 64), Some(false), "{form}: another slot");
    assert_eq!(backend.write_final_buffer_later(RAW, AT + 0x40, 128), ViewWrite::Written);
    assert_eq!(backend.final_buffer_is(RAW, AT + 0x40, 128), Some(false), "{form}: still in outbox");
    assert_eq!(backend.send_final_buffers(Writers::All), 1);
    assert_eq!(backend.final_buffer_is(RAW, AT + 0x40, 128), Some(true), "{form}: sent from outbox");
    assert_eq!(backend.test_stays(RAW), form == "plain", "{form}: staying after send");
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(backend.final_buffer_is(RAW, AT + 0x40, 128), Some(false), "{form}: after let go");
    assert_eq!(backend.test_stays(RAW), form == "plain", "{form}: stays after let go");
    assert_eq!(backend.write_final_buffer(RAW, AT, 64), ViewWrite::Written);
    backend.clear_final_slots(&[RAW]);
    assert_eq!(backend.final_buffer_is(RAW, AT, 64), Some(false), "{form}: after clear");
    // A descriptor buffer holds an address and not a buffer handle, so only a plain set sees a destroyed buffer.
    if form == "plain" {
        let ended = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 4096, true, false).expect("a buffer that ends");
        let ended_at = backend.buffer_gpu_address(ended);
        assert_eq!(backend.write_final_buffer(RAW, ended_at, 64), ViewWrite::Written);
        assert_eq!(backend.final_buffer_is(RAW, ended_at, 64), Some(true));
        backend.destroy_buffer(ended);
        assert_eq!(backend.final_buffer_is(RAW, ended_at, 64), Some(false), "a buffer that ended");
        backend.clear_final_slots(&[RAW]);
    }

    // The view pool in front of the heap is a buffer of its own.
    if heap.front.is_some() {
        assert_eq!(backend.write_final_buffer(RAW, HELD.end() - 256, 256), ViewWrite::Written);
        assert_eq!(run(8, 0, 6)[..2], [0, 64], "the end of the view pool, which is zero");
    }

    // Free slots: one of the heap may go on showing it, one of a buffer that can end is null.
    let left = |then: [u32; 2]| if form == "plain" { then } else { [0, 0] };
    let other = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 4096, true, false).expect("a buffer that ends");
    // SAFETY: 4096 mapped bytes that no list reads yet.
    unsafe { backend.buffer_mapped_ptr(other).expect("mapped").cast::<[u32; 16]>().write_volatile([0xDEAD; 16]) };
    let later = |at| assert_eq!(backend.write_final_buffer_later(RAW, at, 64), ViewWrite::Written);
    let in_other = backend.buffer_gpu_address(other);
    later(AT + 0x100);
    backend.send_final_buffers(Writers::All);
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(run(9, 2, 7)[..2], left([there(64 + 2), 16]), "the heap, let go");
    later(in_other);
    backend.send_final_buffers(Writers::All);
    assert_eq!(run(10, 2, 8)[..2], [0xDEAD, 16]);
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(run(11, 2, 9)[..2], [0, 0], "a buffer that can end, let go, in a slot that showed the heap");
    // Both in one sending: the last one counts.
    later(AT + 0x100);
    later(in_other);
    backend.send_final_buffers(Writers::All);
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(run(12, 2, 10)[..2], [0, 0]);
    // One written at once is not known to stay, so it is null too; and what is cleared is null whatever it showed.
    assert_eq!(backend.write_final_buffer(RAW, in_other, 64), ViewWrite::Written);
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(run(13, 2, 11)[..2], [0, 0]);
    later(AT + 0x100);
    backend.send_final_buffers(Writers::All);
    backend.clear_final_slots(&[RAW]);
    assert_eq!(run(14, 2, 12)[..2], [0, 0]);
    // A typed view over what stayed: nothing of the buffer is left in the slot's other array.
    later(AT + 0x100);
    backend.send_final_buffers(Writers::All);
    backend.let_final_buffers_go(&[RAW]);
    store(RAW, 8, 9);
    backend.clear_final_slots(&[RAW]);
    assert_eq!(run(15, 2, 13)[..2], [0, 0]);

    // An image over what stayed: it shows alone, the mark is gone, and let go it is null.
    let picture = a_picture(&backend);
    let looks = backend.create_compute_pipeline(&compute(RECORDS, include_bytes!("records_shaders/image.comp.spv"))).expect("pipeline");
    let look = |row| run_with(looks, row, 2, 0);
    later(AT + 0x100);
    backend.send_final_buffers(Writers::All);
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(look(17)[..3], if form == "plain" { [0, there(64 + 2), 16] } else { [0; 3] }, "the heap, let go");
    assert_eq!(backend.test_stays(RAW), form == "plain");
    let view = ImageSrvDesc { format: DxgiFormat::R32_UINT, dimension: 4, mip_levels: 1, array_size: 1, ..Default::default() };
    assert_eq!(backend.write_srv_image_checked(set.heap, RAW, picture, &view), ViewWrite::Written);
    assert_eq!(look(18), [PAINTED, 0, 0, 0, 0, 0, 0, 0x600D], "the image, and nothing of the buffer");
    assert!(!backend.test_stays(RAW), "the mark is the buffer's");
    backend.let_final_buffers_go(&[RAW]);
    assert_eq!(look(19), [0, 0, 0, 0, 0, 0, 0, 0x600D], "the image, let go");

    // Memory of buffers at one address: each way round, and a long one that comes when a view of it was written already.
    buffers_at_one_address(&backend, set.heap, form == "plain", &|row, at| run(row, at, 0));

    // What a slot still shows does not end: neither the heap's buffer nor its memory.
    later(AT + 0x100);
    backend.send_final_buffers(Writers::All);
    backend.let_final_buffers_go(&[RAW]);
    let refused = crate::resource::kept::KEPT_ENDED.get();
    backend.destroy_buffer(heap.buffer);
    backend.destroy_heap(heap.memory);
    assert_eq!(crate::resource::kept::KEPT_ENDED.get() - refused, 2, "both are said");
    backend.destroy_buffer(other);
    assert_eq!(run(16, 2, 14)[..2], left([there(64 + 2), 16]), "and it reads what it did");
    println!("{DONE} {form}");
}

#[test]
#[ignore = "timing; that profile leaves this crate unoptimized: CARGO_PROFILE_GPU_TEST_OPT_LEVEL=2 CARGO_PROFILE_GPU_TEST_DEBUG_ASSERTIONS=false"]
fn what_a_slot_costs_in_both_forms() {
    if std::env::var_os(CASE).is_none() {
        for form in ["buffer", "plain", "buffer", "plain"] {
            // The layers cost several times what a slot does.
            let said = beside(form, false, false, &["--exact", "cmd::records::tests::plain::what_a_slot_costs_in_both_forms", "--ignored"]);
            said.lines().filter(|line| line.contains("ns a slot")).for_each(|line| eprintln!("{line}"));
        }
        return;
    }
    const SLOTS: u32 = 16_384;
    let backend = VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the start");
    let heap = backend.graphics_heap().filter(|heap| heap.at_title_address()).expect("the heap at the title's address");
    let set = backend.create_final_set(FINAL_VIEW_SLOTS).expect("the final set");
    // In turn, and far apart: 24,571 is odd, so no slot comes twice.
    let far = |i: u32| 1024 + i.wrapping_mul(24_571) % (1 << 18);
    let near = |i: u32| 1024 + i;
    let show = |slot: u32| assert_eq!(backend.write_final_buffer_later(slot, AT + u64::from(slot % 4096) * 64, 256), ViewWrite::Written);
    let typed = |slot: u32| {
        let desc = BufferSrvDesc { format: DxgiFormat::R32_UINT, first_element: (AT - CARD.at) / 4 + u64::from(slot % 4096) * 64, num_elements: 64, ..Default::default() };
        assert_eq!(backend.write_srv_buffer_checked(set.heap, slot, heap.buffer, &desc), ViewWrite::Written);
    };
    let form = std::env::var(CASE).expect("a form");
    for (order, slot) in [("in turn", &near as &dyn Fn(u32) -> u32), ("far apart", &far)] {
        for (what, a_time) in [("buffers shown", 64), ("buffers cleared", 64), ("buffers shown", 64), ("buffers let go", 64), ("typed views shown", 1), ("typed views freed", 64), ("typed views freed one by one", 1)] {
            if what == "typed views freed one by one" {
                (0..SLOTS).for_each(|i| typed(slot(i)));
            }
            let start = std::time::Instant::now();
            for first in (0..SLOTS).step_by(a_time) {
                let slots: Vec<u32> = (first..first + a_time as u32).map(slot).collect();
                match what {
                    "buffers shown" => {
                        slots.iter().for_each(|&slot| show(slot));
                        backend.send_final_buffers(Writers::Caller);
                    }
                    "buffers let go" => backend.let_final_buffers_go(&slots),
                    "typed views shown" => typed(slots[0]),
                    _ => backend.clear_final_slots(&slots),
                }
            }
            println!("{form}: {what}, {a_time} at a time, {order}: {:.0} ns a slot", start.elapsed().as_nanos() as f64 / f64::from(SLOTS));
        }
    }
}
