use vesuvite_gpu_abi::{BufferId, MemoryKind, MemoryPool};

use super::*;
use crate::device_gate::require_device;
use crate::instance::VkInstance;

const FORM: &str = "VSV_VK_FINAL_SET";
const NAME: &str = "descriptors::final_set::plain::tests::slots_name_the_buffer_that_holds_their_memory";
const DONE: &str = "plain set: slots and buffers done";
const SHORT: u64 = 64 << 10;
const LONG: u64 = 256 << 10;

/// A plain set with few slots, on any device, and one heap for the buffers of a turn each.
struct Rig {
    set: PlainSet,
    layout: vk::DescriptorSetLayout,
    resources: Arc<ResourceStore>,
    device: Arc<VkDevice>,
    heap: vesuvite_gpu_abi::HeapId,
}

impl Rig {
    fn make(&self, turn: u64, size: u64) -> (BufferId, u64) {
        self.make_from(turn, 0, size)
    }

    fn make_from(&self, turn: u64, from: u64, size: u64) -> (BufferId, u64) {
        let id = self.resources.create_placed_buffer(self.heap, turn * 2 * LONG + from, size, true).expect("placed");
        (id, self.resources.get_buffer(id).expect("made").buffer.as_raw())
    }

    fn raw(at: u64, slot: u32) -> Set0Write {
        Set0Write { binding: BIND_STORAGE_BUFFER, elem: slot, src: storage_at(at, LONG, u64::MAX).expect("a view") }
    }

    /// Shows `of`, slot and address of whole long ones, through an outbox.
    fn send(&self, of: &[(u32, u64)]) {
        let batch = RefCell::new(Batch::default());
        {
            let mut take = self.set.from_outbox(&batch);
            for &(slot, at) in of {
                let mut bytes = [0; WAITING];
                wait(at, LONG, &mut bytes);
                take(slot, &bytes);
            }
        }
        self.set.flush(&batch);
    }

    /// The buffer a slot would name for a raw view of `LONG` bytes at `at`, and the byte in it.
    fn named(&self, at: u64) -> Option<(u64, u64)> {
        PlainSet::named(&self.resources.naming(), 0, at, LONG).map(|(buffer, offset)| (buffer.as_raw(), offset))
    }
}

fn faults() -> [u64; 3] {
    [NO_BUFFER.get(), CAME.get(), crate::resource::address_counts()[0]]
}

#[test]
fn slots_name_the_buffer_that_holds_their_memory() {
    if require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[]))).is_none() {
        return;
    }
    if std::env::var(FORM).as_deref() != Ok("plain") {
        // The form is chosen as the device is made, and the counts are the process's.
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe")).args(["--exact", NAME, "--nocapture"]).env(FORM, "plain").output().expect("the process");
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success() && said.contains(DONE), "{}: {said}", out.status);
        return;
    }
    let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
    assert!(device.plain_final_set, "this device takes no plain set");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let manager = DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources)).expect("a manager");
    let layout = build_layout(&device, 64).expect("a layout");
    let fallback = manager.get_or_create_sampler(&fallback_sampler_desc()).expect("a sampler");
    let set = PlainSet::new(&device, &resources, layout, 64, manager.final_null_writes(false, 64), fallback, None).expect("a set");
    let heap = memory.create_heap(MemoryKind::Card, MemoryPool::AliasPool, 16 * LONG, false).expect("a heap");
    let rig = Rig { set, layout, resources, device, heap };

    // Two at one address: the driver's numbers say which is looked at first, so the count goes by them. And a short one that begins inside a long one, which is looked
    // at first whatever they say.
    for (turn, long_first, inside) in [(0, true, 0), (1, false, 0), (0, true, SHORT), (1, false, SHORT)] {
        let long = || rig.make_from(turn, 0, 2 * LONG);
        let short = || rig.make_from(turn, inside, SHORT);
        let ((long, number), (short, other)) = if long_first {
            let long = long();
            (long, short())
        } else {
            let short = short();
            (long(), short)
        };
        let at = rig.resources.buffer_gpu_address(short);
        assert_eq!(at, rig.resources.buffer_gpu_address(long) + inside, "the driver gives one memory one address, or this test shows nothing");
        let first = u64::from(inside != 0 || other > number);
        let before = faults();
        assert_eq!(rig.named(at), Some((number, inside)));
        rig.set.show(3, &[Rig::raw(at, 3)]);
        rig.send(&[(4, at), (5, at)]);
        let typed = |binding| Set0Write { binding, elem: 6, src: Set0Src::Texel { view: vk::BufferView::null(), of: None, addr: at, range: LONG, format: vk::Format::R32_UINT } };
        rig.set.show(6, &[typed(BIND_UNIFORM_TEXEL), typed(BIND_STORAGE_TEXEL)]);
        assert_eq!([3, 4, 5, 6].map(|slot| rig.set.shown.load(slot)), [BUFFER, BUFFER, BUFFER, TYPED]);
        // One lookup each; the two arrays of typed views show one view.
        assert_eq!(faults(), [before[0], before[1], before[2] + 5 * first], "each passed the short one that came first, none is null");
        assert_eq!(rig.set.wanted.slots.load(Relaxed), 0);
        rig.set.clear(&[3, 4, 5, 6]);
        [short, long].into_iter().for_each(|id| rig.resources.destroy_buffer(id));
    }

    // No buffer holds it, and one comes: counted once, and nothing waits any more.
    let null = |turn, slot: u32, by: &dyn Fn(u64)| {
        let (short, _) = rig.make(turn, SHORT);
        let (at, before) = (rig.resources.buffer_gpu_address(short), faults());
        by(at);
        assert_eq!((faults()[0], rig.set.wanted.slots.load(Relaxed)), (before[0] + 1, 1), "slot {slot} is null, said and remembered");
        rig.set.count_those_that_came();
        (short, before[1])
    };
    let came = |long: BufferId, before: u64, more: u64| {
        for _ in 0..2 {
            rig.set.count_those_that_came();
            assert_eq!((CAME.get() - before, rig.set.wanted.slots.load(Relaxed)), (more, 0));
        }
        assert!(rig.resources.take_new().is_empty());
        rig.resources.destroy_buffer(long);
    };
    let (short, before) = null(2, 7, &|at| rig.set.show(7, &[Rig::raw(at, 7)]));
    assert!(rig.set.shown.load(7).is_empty());
    came(rig.make(2, LONG).0, before, 1);
    let (after, _) = rig.make(2, LONG);
    assert!(rig.resources.take_new().is_empty(), "no slot waits, so no range is kept");
    rig.resources.destroy_buffer(after);
    rig.resources.destroy_buffer(short);
    let (short, before) = null(3, 8, &|at| rig.send(&[(8, at)]));
    came(rig.make(3, LONG).0, before, 1);
    rig.resources.destroy_buffer(short);

    // A slot that shows something else, or is freed, waits no more. One that is there twice waits for its last view.
    let (whole, _) = rig.make(7, LONG);
    let good = rig.resources.buffer_gpu_address(whole);
    let (short, before) = null(4, 9, &|at| rig.set.show(9, &[Rig::raw(at, 9)]));
    rig.set.show(9, &[Rig::raw(good, 9)]);
    came(rig.make(4, LONG).0, before, 0);
    rig.resources.destroy_buffer(short);
    let (short, before) = null(5, 9, &|at| rig.send(&[(9, at)]));
    rig.set.clear(&[9]);
    came(rig.make(5, LONG).0, before, 0);
    let at = rig.resources.buffer_gpu_address(short);
    rig.send(&[(9, at), (9, good)]);
    assert_eq!(rig.set.wanted.slots.load(Relaxed), 0);
    rig.send(&[(9, good), (9, at)]);
    assert_eq!(rig.set.wanted.slots.load(Relaxed), 1);
    assert_eq!(rig.set.buffer_is(9, good, LONG), Some(false), "the last one is null");
    rig.send(&[(9, at), (9, good)]);
    assert_eq!((rig.set.buffer_is(9, good, LONG), rig.set.wanted.slots.load(Relaxed)), (Some(true), 0));
    let nulled = FREED.get();
    rig.set.clear(&[9, 9]);
    assert_eq!((FREED.get() - nulled, rig.set.buffer_is(9, good, LONG)), (1, Some(false)), "freed once");

    rig.device.wait_idle();
    // SAFETY: nothing was ever submitted.
    unsafe {
        rig.set.destroy();
        rig.device.raw.destroy_descriptor_set_layout(rig.layout, None);
    }
    println!("{DONE}");
}

#[test]
fn neighbouring_slots_go_in_one_write() {
    let cut = |slots: &[u32]| runs(slots).map(|run| (slots[run.start], run.len())).collect::<Vec<_>>();
    assert_eq!(cut(&[]), []);
    assert_eq!(cut(&[7]), [(7, 1)]);
    assert_eq!(cut(&[3, 4, 5, 9, 10, 8, 8]), [(3, 3), (9, 2), (8, 1), (8, 1)]);
    let row: Vec<u32> = (64..128).collect();
    assert_eq!(cut(&row), [(64, 64)]);
}

#[test]
fn an_address_and_its_bytes_come_out_of_an_outbox_as_they_went_in() {
    let outboxes = Outboxes::new(WAITING);
    let put = [(9, 0x1d_0000_1230, 0xFFFF_FFE0), (10, 0x2100_0000, 4)];
    let mut got = Vec::new();
    for (slot, addr, range) in put {
        assert!(outboxes.put(slot, |out| wait(addr, range, out), |_, _| unreachable!("it is not full"), || ()));
    }
    assert_eq!(outboxes.send_all(|slot, bytes| got.push((slot, waited(bytes).0, waited(bytes).1)), || ()), 2);
    assert_eq!(got, put);
}

#[test]
fn wrote_stores_and_clears_buffer_words() {
    let wrote = Wrote::new(8);
    assert_eq!(wrote.get(3), Named::NULL);
    let a = Named { buffer: vk::Buffer::from_raw(0x1111), offset: 0x2040, bytes: (1u64 << 33) + 64 };
    let b = Named { buffer: vk::Buffer::from_raw(0x2222), offset: 0x80, bytes: 256 };
    wrote.set(3, a);
    wrote.set(4, b);
    assert_eq!((wrote.get(3), wrote.get(4), wrote.get(5)), (a, b, Named::NULL));
    assert_eq!(Named::of(&NULL_BUFFER), Named::NULL);
    assert_eq!(Named::of(&vk::DescriptorBufferInfo { buffer: b.buffer, offset: b.offset, range: b.bytes }), b);
    wrote.clear(3);
    assert_eq!((wrote.get(3), wrote.get(4)), (Named::NULL, b));
}

/// [`super::record_show`] of a storage buffer, or of what has no words.
fn record_show(shown: &SlotMasks, wrote: &Wrote, slot: u32, named: Named, now: SlotMask) {
    super::record_show(shown, wrote, slot, Words::Buffer(named), now);
}

/// [`buffer_matches`] of a slot nobody is writing.
fn says(shown: &SlotMasks, wrote: &Wrote, slot: u32, addr: u64, range: u64, lives: impl FnOnce(vk::Buffer, u64, u64) -> bool) -> bool {
    buffer_matches(shown, wrote, slot, addr, range, lives).expect("nobody writes the slot")
}

#[test]
fn buffer_matches_checks_marks_words_and_liveness() {
    let (shown, wrote) = (SlotMasks::new(16), Wrote::new(16));
    let buf = vk::Buffer::from_raw(0xBEEF);
    let other = vk::Buffer::from_raw(0xCAFE);
    let base = 0x2100_0000u64;
    let alive = |b: vk::Buffer, at: u64, end: u64| b == buf && at == base && end <= 4096;

    record_show(&shown, &wrote, 3, Named { buffer: buf, offset: 0x40, bytes: 64 }, BUFFER);
    assert!(says(&shown, &wrote, 3, base + 0x40, 64, alive));
    // 16 bytes less, 16 bytes more, 16 bytes further on, another slot, another handle, dead buffer, underflow, overflow.
    assert!(!says(&shown, &wrote, 3, base + 0x40, 48, alive));
    assert!(!says(&shown, &wrote, 3, base + 0x40, 80, alive));
    assert!(!says(&shown, &wrote, 3, base + 0x50, 64, alive));
    assert!(!says(&shown, &wrote, 4, base + 0x40, 64, alive));
    assert!(!says(&shown, &wrote, 3, base + 0x40, 64, |b, at, end| b == other && at == base && end <= 4096));
    assert!(!says(&shown, &wrote, 3, base + 0x40, 64, |_, _, _| false));
    assert!(!says(&shown, &wrote, 3, 0x20, 64, |_, _, _| true));
    record_show(&shown, &wrote, 8, Named { buffer: buf, offset: u64::MAX - 16, bytes: 64 }, BUFFER);
    assert!(!says(&shown, &wrote, 8, u64::MAX, 64, |_, _, _| true));

    // Null buffer rejected even if the mark says BUFFER.
    record_show(&shown, &wrote, 5, Named::NULL, BUFFER);
    assert!(!says(&shown, &wrote, 5, base + 0x40, 64, |_, _, _| true));

    // Images, typed views, typed + raw twin, and ray structures are not storage buffers alone.
    for marks in [SlotMask::SAMPLED_IMAGE, SlotMask::STORAGE_IMAGE, TYPED, TYPED | BUFFER, SlotMask::TLAS] {
        record_show(&shown, &wrote, 6, Named { buffer: buf, offset: 0x40, bytes: 64 }, marks);
        assert!(!says(&shown, &wrote, 6, base + 0x40, 64, alive), "marks {marks:?}");
    }

    // Off-16 address through storage_at matches the aligned descriptor and rejects shifted ones.
    let Some(Set0Src::Buffer { addr, range, .. }) = storage_at(base + 0x44, 40, u64::MAX) else { panic!("a view") };
    record_show(&shown, &wrote, 7, Named { buffer: buf, offset: addr - base, bytes: range }, BUFFER);
    assert!(says(&shown, &wrote, 7, addr, range, alive));
    let Some(Set0Src::Buffer { addr: shifted, range: r2, .. }) = storage_at(base + 0x54, 40, u64::MAX) else { panic!("a view") };
    assert!(!says(&shown, &wrote, 7, shifted, r2, alive));
}

#[test]
fn aliased_buffers_both_match_their_own_slot() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let base = 0x2100_0000u64;
    for (first, second) in [(1u64, 2u64), (2u64, 1u64)] {
        let both = [(base, first, LONG), (base, second, SHORT), (base + 4096, 3, SHORT)];
        let lives = |b, at, end| crate::resource::lives_among(&both, b, at, end);
        record_show(&shown, &wrote, 3, Named { buffer: vk::Buffer::from_raw(first), offset: 0, bytes: SHORT }, BUFFER);
        record_show(&shown, &wrote, 4, Named { buffer: vk::Buffer::from_raw(first), offset: 4096, bytes: 256 }, BUFFER);
        record_show(&shown, &wrote, 5, Named { buffer: vk::Buffer::from_raw(second), offset: 0, bytes: SHORT }, BUFFER);
        assert!(says(&shown, &wrote, 3, base, SHORT, lives), "first={first} second={second}: same base");
        assert!(says(&shown, &wrote, 4, base + 4096, 256, lives), "first={first} second={second}: aliased inside");
        assert!(says(&shown, &wrote, 5, base, SHORT, lives), "first={first} second={second}: second at base");
        // Once the first buffer ends, its slots fail while the second stays alive.
        let only_second = [(base, second, SHORT)];
        let lives = |b, at, end| crate::resource::lives_among(&only_second, b, at, end);
        assert!(!says(&shown, &wrote, 3, base, SHORT, lives));
        assert!(says(&shown, &wrote, 5, base, SHORT, lives));
    }
}

#[test]
fn clear_resets_words_and_mark() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let buf = vk::Buffer::from_raw(0x4242);
    let stays = vk::Buffer::from_raw(0x9999);
    let sentinel = Named { buffer: vk::Buffer::from_raw(0x5EED), offset: 16, bytes: 32 };
    record_show(&shown, &wrote, 3, Named { buffer: buf, offset: 0x100, bytes: 128 }, BUFFER);
    record_flush(&shown, &wrote, stays, 4, &vk::DescriptorBufferInfo { buffer: stays, offset: 0x200, range: 64 });
    assert!(mark_let_go(&shown, 4));
    record_show(&shown, &wrote, 5, sentinel, SlotMask::SAMPLED_IMAGE);
    record_show(&shown, &wrote, 6, Named { buffer: buf, offset: 0, bytes: 64 }, TYPED | BUFFER);
    record_clear(&shown, &wrote, &[3, 4, 5, 6]);
    for slot in 3..7 {
        assert_eq!(wrote.get(slot), Named::NULL);
        assert_eq!(shown.load(slot as usize), SlotMask::EMPTY);
        assert!(!says(&shown, &wrote, slot, 0x100, 128, |_, _, _| true));
    }
}

#[test]
fn let_go_marks_staying_and_rejects_match() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let stays = vk::Buffer::from_raw(0x7777);
    let temp = vk::Buffer::from_raw(0x8888);
    let info = vk::DescriptorBufferInfo { buffer: stays, offset: 0x80, range: 64 };
    record_flush(&shown, &wrote, stays, 3, &info);
    assert_eq!(shown.load(3), STAYING);
    assert!(says(&shown, &wrote, 3, 0x80, 64, |b, base, end| b == stays && base == 0 && end <= 0xC0));

    assert!(mark_let_go(&shown, 3));
    assert_eq!(shown.load(3), STAYING | LET_GO);
    assert_eq!(wrote.get(3), Named::of(&info));
    assert!(!says(&shown, &wrote, 3, 0x80, 64, |_, _, _| true));
    assert!(mark_let_go(&shown, 3), "second let go stays idempotent");
    assert_eq!(shown.load(3), STAYING | LET_GO);

    record_flush(&shown, &wrote, stays, 4, &vk::DescriptorBufferInfo { buffer: temp, offset: 0, range: 64 });
    assert!(!mark_let_go(&shown, 4), "non-staying buffer must be cleared");
    record_show(&shown, &wrote, 5, Named::NULL, SlotMask::SAMPLED_IMAGE);
    assert!(!mark_let_go(&shown, 5));
}

/// The slots `of` as one sending writes them: taken from the outbox, then said behind the driver's write.
fn sent(shown: &SlotMasks, wrote: &Wrote, stays: vk::Buffer, of: &[(u32, vk::DescriptorBufferInfo)]) {
    of.iter().for_each(|&(slot, _)| _ = begin(shown, wrote, slot));
    record_batch(shown, wrote, stays, of.iter().map(|(slot, info)| (*slot, info)));
}

fn info(buffer: u64, offset: u64, range: u64) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo { buffer: vk::Buffer::from_raw(buffer), offset, range }
}

fn first() -> vk::DescriptorBufferInfo {
    info(0x1001, 0x40, 64)
}

fn second() -> vk::DescriptorBufferInfo {
    info(0x2002, 0x80, 128)
}

/// The buffers of [`first`] and [`second`] both begin at 0 and hold whatever is asked of them, as two over one memory do.
fn both(b: vk::Buffer, base: u64, _: u64) -> bool {
    base == 0 && (b == first().buffer || b == second().buffer)
}

#[test]
fn an_occupied_slot_shows_only_what_it_was_written_with_last() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let shows = |at, bytes| says(&shown, &wrote, 3, at, bytes, both);
    sent(&shown, &wrote, first().buffer, &[(3, first())]);
    assert_eq!((shown.load(3), shows(0x40, 64), shows(0x80, 128)), (STAYING, true, false));
    sent(&shown, &wrote, first().buffer, &[(3, second())]);
    assert_eq!((shown.load(3), shows(0x40, 64), shows(0x80, 128)), (BUFFER, false, true));
    sent(&shown, &wrote, first().buffer, &[(3, NULL_BUFFER)]);
    assert_eq!((shown.load(3), wrote.get(3), shows(0x80, 128)), (SlotMask::EMPTY, Named::NULL, false));
    // The same by `show`, and by `clear`.
    for (n, info) in [first(), second()].into_iter().enumerate() {
        assert!(wrote.open(3));
        record_show(&shown, &wrote, 3, Named::of(&info), BUFFER);
        assert_eq!([shows(0x40, 64), shows(0x80, 128)], [n == 0, n == 1]);
    }
    assert_eq!(begin(&shown, &wrote, 3), BUFFER);
    record_clear(&shown, &wrote, &[3]);
    assert!(!shows(0x80, 128));
}

#[test]
fn of_a_slot_twice_in_a_sending_only_the_last_is_ever_seen() {
    for (of, last) in [([(3, first()), (4, first()), (3, second())], second()), ([(3, second()), (4, first()), (3, first())], first()), ([(3, first()), (4, first()), (3, NULL_BUFFER)], NULL_BUFFER)] {
        let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
        record_show(&shown, &wrote, 3, Named::NULL, SlotMask::SAMPLED_IMAGE);
        let asked = |info: vk::DescriptorBufferInfo| buffer_matches(&shown, &wrote, 3, info.offset, info.range, both);
        assert_eq!(asked(first()), Some(false));
        assert_eq!(of.map(|(slot, _)| begin(&shown, &wrote, slot)), [SlotMask::SAMPLED_IMAGE, SlotMask::EMPTY, SlotMask::EMPTY], "the image's null goes along once");
        let looks = std::cell::Cell::new(0);
        // Before each entry is said, and once all are.
        record_batch(&shown, &wrote, first().buffer, of.iter().map(|(slot, info)| (*slot, info)).inspect(|_| {
            looks.set(looks.get() + 1);
            if looks.get() <= of.len() + 1 {
                assert_eq!([asked(first()), asked(second())], [None; 2], "look {}", looks.get());
            }
        }));
        assert_eq!(looks.get(), 2 * of.len());
        assert_eq!([asked(first()), asked(second())], [Some(last.buffer == first().buffer), Some(last.buffer == second().buffer)]);
        assert_eq!(wrote.get(3), Named::of(&last));
    }
}

#[test]
fn a_look_into_a_write_on_its_way_cannot_tell() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let asked = || [(0x40, 64), (0x40, 128), (0x80, 64), (0x80, 128)].map(|(at, bytes)| buffer_matches(&shown, &wrote, 3, at, bytes, both));
    sent(&shown, &wrote, vk::Buffer::null(), &[(3, first())]);
    assert_eq!(asked(), [Some(true), Some(false), Some(false), Some(false)]);
    // From the first to the second, word for word. With the first word stored (B, 0x40, 64) stands there, which nobody ever wrote, under the old mark.
    assert_eq!(begin(&shown, &wrote, 3), BUFFER);
    assert_eq!(asked(), [None; 4], "the driver may have the new one already");
    let Named { buffer, offset, bytes } = Named::of(&second());
    for (at, word) in [buffer.as_raw(), offset, bytes].into_iter().enumerate() {
        wrote.words(3)[at].store(word, Relaxed);
        assert_eq!(asked(), [None; 4], "word {at}");
    }
    shown.store(3, BUFFER);
    assert_eq!(asked(), [None; 4], "not closed yet");
    wrote.close(3);
    assert_eq!(asked(), [Some(false), Some(false), Some(false), Some(true)]);
}

#[test]
fn a_write_that_comes_and_goes_within_a_look_leaves_it_without_an_answer() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let send = |info| sent(&shown, &wrote, first().buffer, &[(3, info)]);
    let clear = || {
        begin(&shown, &wrote, 3);
        record_clear(&shown, &wrote, &[3]);
    };
    // The buffer it read ends right behind the rewrite: neither "right" nor "wrong", even if the slot has the same words again.
    let writes: [&dyn Fn(); 4] = [&|| send(second()), &|| send(first()), &clear, &|| [second(), first()].into_iter().for_each(send)];
    for write in writes {
        for lives in [true, false] {
            send(first());
            let said = buffer_matches(&shown, &wrote, 3, 0x40, 64, |_, _, _| {
                write();
                lives
            });
            assert_eq!(said, None);
        }
    }
    send(first());
    // Another slot's write is none of its own.
    let said = buffer_matches(&shown, &wrote, 3, 0x40, 64, |b, _, _| {
        sent(&shown, &wrote, first().buffer, &[(4, second())]);
        b == first().buffer
    });
    assert_eq!(said, Some(true));
}

#[test]
fn a_slot_named_twice_is_opened_once() {
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    record_show(&shown, &wrote, 3, Named::of(&first()), BUFFER);
    record_show(&shown, &wrote, 4, Named::NULL, SlotMask::SAMPLED_IMAGE);
    let slots = [3, 4, 5, 3, 4, 5];
    assert_eq!(slots.map(|slot| begin(&shown, &wrote, slot)), [BUFFER, SlotMask::SAMPLED_IMAGE, SlotMask::EMPTY, SlotMask::EMPTY, SlotMask::EMPTY, SlotMask::EMPTY]);
    record_clear(&shown, &wrote, &slots);
    for slot in 3..6 {
        assert_eq!(buffer_matches(&shown, &wrote, slot, 0x40, 64, both), Some(false), "slot {slot} is closed again");
        assert!(wrote.open(slot));
    }
}

#[test]
fn looks_beside_a_writer_find_one_writing_whole_or_nothing() {
    use std::sync::atomic::AtomicU64;

    const READERS: usize = 3;
    /// Of each reader, while the writer writes.
    const LOOKS: u64 = 20_000;
    /// Of the writer, while the readers look.
    const WRITES: u64 = 1_000;
    const MOST: std::time::Duration = std::time::Duration::from_secs(20);
    let (shown, wrote) = (SlotMasks::new(8), Wrote::new(8));
    let (start, reading, whole, writes) = (std::sync::Barrier::new(READERS + 1), AtomicUsize::new(READERS), AtomicU64::new(0), AtomicU64::new(0));
    let looks = std::thread::scope(|threads| {
        let readers = [(); READERS].map(|()| {
            threads.spawn(|| {
                start.wait();
                let (began, mut looks, mut wrong) = (std::time::Instant::now(), 0, None);
                while wrong.is_none() && (looks < LOOKS || whole.load(Relaxed) == 0 || writes.load(Relaxed) < WRITES) && began.elapsed() < MOST {
                    if let Some(found) = wrote.unchanged(3, || (shown.load(3), wrote.get(3))) {
                        let known = [(SlotMask::EMPTY, Named::NULL), (BUFFER, Named::of(&first())), (BUFFER, Named::of(&second()))];
                        wrong = (!known.contains(&found)).then_some(found);
                        // The slot before its first writing is whole too, and shows nothing.
                        whole.fetch_add(u64::from(found != known[0]), Relaxed);
                    }
                    looks += 1;
                }
                // Before a word is said, or the writer would go on for ever.
                reading.fetch_sub(1, Ordering::Release);
                (looks, wrong)
            })
        });
        threads.spawn(|| {
            start.wait();
            let mut n = 0u64;
            while reading.load(Ordering::Acquire) != 0 {
                sent(&shown, &wrote, vk::Buffer::null(), &[(3, if n.is_multiple_of(2) { first() } else { second() })]);
                n += 1;
                writes.store(n, Relaxed);
            }
        });
        readers.map(|reader| reader.join().expect("a reader"))
    });
    assert!(looks.iter().all(|(_, wrong)| wrong.is_none()), "a mix of two writings: {looks:?}");
    let (whole, writes) = (whole.load(Relaxed), writes.load(Relaxed));
    assert!(looks.iter().all(|&(n, _)| n >= LOOKS) && whole != 0 && writes >= WRITES, "within {MOST:?} the readers looked {looks:?} times, {LOOKS} asked of each; {whole} looks were whole at a written slot, 1 asked of all; {writes} writes, {WRITES} asked");
}
