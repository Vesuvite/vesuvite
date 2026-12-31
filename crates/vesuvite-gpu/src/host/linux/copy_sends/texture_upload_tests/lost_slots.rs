//! Records whose texture arrives while a drain runs, or after them, show it all the same, whatever comes between, and never one that is not filled; what is lost is counted and named.

use super::*;
use crate::descriptor::cardrec::{shared, test_rig::Rig};
use crate::descriptor::probe::{Shown, SlotSeen, slots, with_slots};
use crate::texevents::losses::{Loss, total};

/// The title's single-view slots of one heap: `count` of them, registered; the handle of slot 0.
pub(super) fn view_heap(count: u32) -> u64 {
    let records: &'static mut [[u32; 8]] = Box::leak(vec![[0; 8]; count as usize + 1].into_boxed_slice());
    let start = (records.as_ptr() as u64).next_multiple_of(32);
    let heap = Box::leak(crate::descriptor::test_view_heap_at(start, count));
    crate::descriptor::test_register(heap);
    start
}

/// [`view_heap`] with the process's records over it.
pub(super) fn recorded_heap(count: u32) -> u64 {
    Rig::over(view_heap(count), count, 1 << 14).installed().start
}

fn loaded(texture: usize) -> u64 {
    crate::mips::hand_out_loaded(&crate::mips::Loaded {
        texture,
        desc: SMALL.resource(),
        memory: SMALL.title_memory(),
        size: SMALL.title_bytes() as u64,
        row_prefix_len: 0,
    })
}

/// The number of every submission here: nothing was sent before it, so a copy ahead of it runs before every reader.
pub(super) const FIRST: u64 = 1;

/// The steps of `Host::texture_send`, and the submission's look at the records behind them, with `between` run after the handles' work was taken, as a loading thread may.
pub(super) fn send_with(host: &Host, between: impl FnOnce()) {
    host.mips_send(FIRST);
    between();
    if let Some(drained) = crate::texevents::take() {
        host.texture_drain(FIRST, drained);
    }
    if let Some(all) = shared::all() {
        all.point_2();
    }
    send_staged(host);
}

fn look_at(slot: u64) -> SlotSeen {
    with_slots(|look| look(slot)).expect("a slot of the heap")
}

pub(super) fn seen(slot: u64) -> &'static str {
    match look_at(slot).shown() {
        Shown::NoRecords => "no records",
        Shown::Null => "null",
        Shown::Image(_) => "texture",
        Shown::Other => "buffer",
    }
}

/// [`send_with`] nothing between, in the next frame.
pub(super) fn next_frame(host: &Host) {
    crate::frame::begin_for_test();
    send_with(host, || ());
}

/// One more drain, after which nothing is left in the drains' queue.
pub(super) fn settled(host: &Host) {
    send_with(host, || ());
    assert!(crate::texevents::take().is_none(), "nothing goes round for ever");
}

/// Writes the view of `handle` at slot `slot`, as the title's view writer does.
pub(super) fn write(slot: u64, handle: u64) {
    crate::descriptor::write_mip_view(slot, SMALL.view(handle, 0));
}

/// The image the slot at `slot` shows.
pub(super) fn image_of(slot: u64) -> Option<ImageId> {
    match look_at(slot).shown() {
        Shown::Image(image) => Some(image),
        _ => None,
    }
}

/// A mip handle for `tex` with its one read asked for, not landed; what lands it.
fn unread_handle(tex: Tex) -> (u64, impl FnOnce()) {
    use crate::mips;
    let size = tex.title_bytes() as u64;
    let range = mips::Range { kind: mips::Kind::Whole, texinfo: 0x1000, class: 0, desc: tex.resource(), first: 0, size, cpu_read: false, shifted: false, content: None };
    let handle = mips::hand_out(&range);
    let at = mips::read_into(handle, 0, size) as usize;
    mips::issued(handle);
    (handle, move || mips::landed(mips::destination(at, size as usize), true))
}

alone!(a_view_written_while_the_drain_sends_handles_is_made_by_the_next_one, |sim, host| {
    let start = recorded_heap(4);
    let slot = start + 32;
    // The usual order first: the handle and its view are both there when the drain begins, and the slot is made.
    let first_copies = || vesuvite_core::faults::snapshot_nonzero().iter().filter(|f| f.name == "records_tex_shown").map(|f| f.count).sum::<u64>();
    write(slot, loaded(0x2000));
    assert_eq!(first_copies(), 0);
    send_with(host, || ());
    assert_eq!((seen(slot), first_copies()), ("texture", 1));

    let late_slot = start + 64;
    let mut late = 0;
    send_with(host, || {
        late = loaded(0x3000);
        write(late_slot, late);
    });
    assert_eq!(seen(late_slot), "null", "its texture is not on the queue yet, so it is not shown unfilled");
    send_with(host, || ());
    assert_eq!(image_of(late_slot), Some(shown(SMALL, late, 0).1), "the drain that sent the texture brings it");
    settled(host);

    let picture = std::env::temp_dir().join(format!("vesuvite-texprobe-{}.png", std::process::id()));
    crate::texprobe::bound(0x77, 0x88, 0x99, start, &[1, 2, 3]);
    crate::texprobe::at_shot_with_no_wait(host, &picture);
    let list = picture.with_extension("textures.tsv");
    let table = std::fs::read_to_string(&list).expect("the probe's list");
    std::fs::remove_file(&list).expect("the list is removed");
    let line = |index: &str| table.lines().find(|l| l.split('\t').nth(1) == Some(index)).unwrap_or_else(|| panic!("slot {index} in\n{table}"));
    assert!(line("2").starts_with("not_read\t2\t0\t1\t0x77\t0x88\t1\tloaded 0x3000\tloaded\t"), "the backend here reads nothing back: {}", line("2"));
    assert!(line("3").starts_with("names_nothing\t3\t"), "{}", line("3"));
});

alone!(a_heap_released_behind_the_look_at_its_slots_is_read_no_more, |sim, host| {
    const PAGE: usize = 0x1000;
    let slot = recorded_heap(4);
    let texture = loaded(0x2000);
    write(slot, texture);
    send_with(host, || ());
    let start = crate::test_pages::map(0, PAGE, crate::test_pages::Access::Write);
    let heap = Box::into_raw(crate::descriptor::test_view_heap_at(start, 4));
    // SAFETY: the heap lives until it is dropped below, which takes it out; its first record is a copy of the shown one.
    unsafe {
        crate::descriptor::test_register(&*heap);
        (start as *mut [u32; 8]).write((slot as *const [u32; 8]).read());
    }
    let seen = slots(|handle, _| handle == start);
    // SAFETY: from `into_raw` above.
    unsafe { drop(Box::from_raw(heap)) };
    // From here on a read of the heap's records ends the test.
    crate::test_pages::protect(start, PAGE, crate::test_pages::Access::None);
    assert!(with_slots(|look| look(start)).is_none());
    let [seen] = seen.as_slice() else { panic!("{} slots", seen.len()) };
    assert_eq!((seen.null(), seen.shown()), (Some(false), Shown::Image(shown(SMALL, texture, 0).1)));
});

alone!(a_waiting_slot_outlives_drains_whose_lists_are_refused, |sim, host| {
    let slot = recorded_heap(4) + 32;
    let mut handle = 0;
    send_with(host, || {
        handle = loaded(0x2000);
        write(slot, handle);
    });
    for refusal in [&sim.refuse_helpers, &sim.fail_close, &sim.poisoned] {
        refusal.store(true, Ordering::Relaxed);
        send_with(host, || ());
        refusal.store(false, Ordering::Relaxed);
        assert_eq!(seen(slot), "null");
    }
    send_with(host, || ());
    assert_eq!(image_of(slot), Some(shown(SMALL, handle, 0).1));
    settled(host);
});

alone!(a_waiting_slot_written_again_shows_the_newer_view_alone, |sim, host| {
    let slot = recorded_heap(4) + 32;
    let (mut old, mut new) = (0, 0);
    send_with(host, || {
        old = loaded(0x2000);
        write(slot, old);
    });
    send_with(host, || {
        new = loaded(0x3000);
        write(slot, new);
    });
    let early = image_of(slot);
    send_with(host, || ());
    assert_ne!(early, Some(shown(SMALL, new, 0).1), "the newer one was not sent");
    assert_eq!(image_of(slot), Some(shown(SMALL, new, 0).1));
    assert_ne!(shown(SMALL, old, 0).1, shown(SMALL, new, 0).1);
    settled(host);
});

alone!(a_waiting_slot_whose_texture_is_released_first_is_null_and_waits_no_more, |sim, host| {
    let slot = recorded_heap(4) + 32;
    let mut handle = 0;
    send_with(host, || {
        handle = loaded(0x2000);
        write(slot, handle);
    });
    crate::mips::field_names(handle, true);
    crate::mips::field_names(handle, false);
    send_with(host, || ());
    assert_eq!(seen(slot), "null", "its record names a handle that is no more");
    settled(host);
    let next = loaded(0x3000);
    write(slot, next);
    send_with(host, || ());
    assert_eq!(image_of(slot), Some(shown(SMALL, next, 0).1), "the slot is any other view's afterwards");
});

alone!(a_waiting_slot_freed_and_given_to_another_view_shows_that_one, |sim, host| {
    let slot = recorded_heap(4) + 32;
    send_with(host, || write(slot, loaded(0x2000)));
    crate::descriptor::cardrec::write::freed(slot);
    send_with(host, || ());
    assert_ne!(seen(slot), "texture", "a freed slot gets no view");
    crate::descriptor::cardrec::write::given_back(slot);
    let mut other = 0;
    send_with(host, || {
        other = loaded(0x3000);
        write(slot, other);
    });
    send_with(host, || ());
    assert_eq!(image_of(slot), Some(shown(SMALL, other, 0).1));
    settled(host);
});

alone!(a_view_written_before_its_handle_has_a_texture_is_made_when_it_has_one, |sim, host| {
    let start = recorded_heap(4);
    let (own, copied) = (start + 32, start + 64);
    let (handle, land) = unread_handle(SMALL);
    write(own, handle);
    crate::descriptor::copy_simple(std::ptr::null(), 1, copied, own, 0);
    send_with(host, || ());
    assert_eq!((seen(own), seen(copied)), ("null", "null"));
    // It lands while a drain runs: that drain is too early for it as well.
    send_with(host, land);
    assert_eq!((seen(own), seen(copied)), ("null", "null"));
    send_with(host, || ());
    let image = shown(SMALL, handle, 0).1;
    assert_eq!((image_of(own), image_of(copied)), (Some(image), Some(image)));
    settled(host);

    let (gone, _land) = unread_handle(SMALL);
    write(own, gone);
    send_with(host, || ());
    assert_eq!(seen(own), "null", "the last one's texture is not this one's");
    crate::mips::release(gone);
    send_with(host, || ());
    assert_eq!(seen(own), "null");
});

alone!(refused_handle_work_goes_ahead_of_later_work_with_its_card_detile, |sim, host| {
    let handle = landed_handle(LARGE);
    let (hosted, _) = shown(LARGE, handle, 0);
    let before = total(Loss::WorkRetried);
    for refusal in [&sim.fail_close, &sim.refuse_helpers] {
        refusal.store(true, Ordering::Relaxed);
        host.mips_send(FIRST);
        refusal.store(false, Ordering::Relaxed);
        assert_eq!((hosted.ready(), hosted.test_sent()), (false, 0));
    }
    assert_eq!(total(Loss::WorkRetried), before + 4, "an upload and an exchange, twice");
    loaded(0x2000);
    sim.take_calls();
    host.mips_send(FIRST);
    let calls = sim.take_calls();
    let retiled = calls.iter().filter(|c| matches!(c, Call::Retile { .. })).count();
    let copies: Vec<_> = calls.iter().filter_map(|c| match c {
        Call::Copy { dst: TextureCopyLocation::SubresourceIndex { image, .. }, .. } => Some(*image),
        _ => None,
    }).collect();
    assert_eq!(retiled, LARGE.mips.len(), "the card detiles it again: the refused list's detile never ran");
    assert_eq!(copies[..LARGE.mips.len()], vec![shown(LARGE, handle, 0).1; LARGE.mips.len()], "and before the texture loaded since");
    assert_eq!(copies.len(), LARGE.mips.len() + SMALL.mips.len());
    assert_eq!((hosted.ready(), hosted.test_sent()), (true, FIRST));
});

alone!(a_null_slot_of_a_bound_material_is_counted_once_its_texture_is_there, |sim, host| {
    let start = recorded_heap(4);
    let (good, null, waits) = (start + 32, start + 64, start + 96);
    write(good, loaded(0x2000));
    write(null, loaded(0x3000));
    send_with(host, || ());
    write(waits, loaded(0x4000));
    // As a fault would leave it: the texture sent, and a record that names no slot of the final set.
    let slot_word = (null + 4 * vesuvite_gpu_abi::view_record::WORD_SLOT as u64) as *mut u32;
    assert_eq!(seen(null), "texture");
    // SAFETY: the test's own record.
    unsafe { slot_word.write_volatile(vesuvite_gpu_abi::view_record::NULL_SLOT) };
    let before = total(Loss::BoundNull);
    crate::slotguard::bound(start, &[1, 2, 3]);
    crate::host::test_finished(FIRST);
    crate::slotguard::test_settled(1);
    assert_eq!(total(Loss::BoundNull), before, "a drain at work may be about to make it: it is looked at again");
    crate::slotguard::test_settled(2);
    assert_eq!(total(Loss::BoundNull), before + 1, "the null slot, not the good one, nor the one whose texture is not sent yet");
});

alone!(a_bound_slot_whose_record_names_no_memory_is_counted_apart_once_it_stays_so, |sim, host| {
    let start = recorded_heap(4);
    let (stays, comes) = (start + 32, start + 64);
    // As the title makes a mip slot's texture before its first levels.
    write(stays, 0);
    write(comes, 0);
    let before = (total(Loss::BoundUnplaced), total(Loss::BoundNull));
    crate::slotguard::bound(start, &[1, 2]);
    crate::host::test_finished(FIRST);
    crate::slotguard::test_settled(1);
    write(comes, loaded(0x2000));
    send_with(host, || ());
    assert_eq!(seen(comes), "texture");
    for look in 2..=40 {
        crate::slotguard::test_settled(look);
        assert_eq!(total(Loss::BoundUnplaced), before.0, "look {look}: its levels may still come");
    }
    for look in 41..=43 {
        crate::slotguard::test_settled(look);
    }
    assert_eq!((total(Loss::BoundUnplaced), total(Loss::BoundNull)), (before.0 + 1, before.1), "the one that stayed so, once");
});

alone!(an_upload_the_card_always_refuses_is_given_up_and_holds_up_no_other, |sim, host| {
    let start = recorded_heap(8);
    let slot = |n: u64| start + 32 * n;
    let (first, bad) = (loaded(0x2000), landed_handle(SMALL));
    let last = loaded(0x3000);
    sim.refused_images.lock().unwrap().insert(shown(SMALL, bad, 0).1);
    for (n, handle) in [first, bad, last].into_iter().enumerate() {
        write(slot(n as u64), handle);
    }
    let before = (total(Loss::GivenUp), total(Loss::WorkRetried));
    let see = || [0, 1, 2].map(|n| seen(slot(n)));
    for _ in 0..5 {
        send_with(host, || ());
        assert_eq!(see(), ["texture", "null", "texture"], "the others go in the drain that finds the bad one");
    }
    let late = loaded(0x4000);
    write(slot(3), late);
    next_frame(host);
    assert_eq!((see(), seen(slot(3)), total(Loss::GivenUp)), (["texture", "null", "texture"], "texture", before.0), "a frame's many submissions count once");
    next_frame(host);
    assert_eq!((see(), total(Loss::GivenUp)), (["texture", "null", "texture"], before.0 + 1), "refused in three frames: a named fault, and its slot leaves the circle");
    assert_eq!(total(Loss::WorkRetried), before.1 + 6 * 2);
    settled(host);
    sim.take_calls();
    host.mips_send(FIRST);
    assert!(sim.take_calls().is_empty(), "nothing of it goes round");

    // The same content read again: the given-up texture is not found in the store.
    let again = landed_handle(SMALL);
    write(slot(4), again);
    send_with(host, || ());
    assert_eq!(image_of(slot(4)), Some(shown(SMALL, again, 0).1));
});

alone!(a_placed_upload_the_card_always_refuses_is_given_up_and_holds_up_no_other, |sim, host| {
    let start = recorded_heap(4);
    let views = [SMALL.view(SMALL.title_memory() as u64, 0), SMALL.view(SMALL.title_memory() as u64, 0)];
    for (n, view) in views.iter().enumerate() {
        crate::texevents::placed(view);
        crate::descriptor::write_mip_view(start + 32 * n as u64, view.clone());
    }
    let hosted = views.each_ref().map(|v| crate::texevents::lookup(v).expect("the placed texture").0);
    let until = Instant::now() + Duration::from_secs(20);
    while hosted.iter().any(|h| h.made().is_none()) || !crate::texevents::test_all_read() {
        assert!(Instant::now() < until, "the texture thread read no upload in time");
        std::thread::sleep(Duration::from_millis(1));
    }
    sim.refused_images.lock().unwrap().insert(*hosted[1].made().unwrap());
    let before = total(Loss::GivenUp);
    let see = || [0, 1].map(|n| seen(start + 32 * n));
    for _ in 0..2 {
        next_frame(host);
        assert_eq!((see(), total(Loss::GivenUp)), (["texture", "null"], before));
    }
    next_frame(host);
    assert_eq!((see(), total(Loss::GivenUp)), (["texture", "null"], before + 1));
    settled(host);
    assert!(crate::texevents::lookup(&views[1]).is_err(), "the registry has it no more");
    crate::texevents::placed(&views[1]);
    crate::descriptor::write_mip_view(start + 32, views[1].clone());
    let fresh = crate::texevents::lookup(&views[1]).expect("a new event brings a new texture").0;
    let until = Instant::now() + Duration::from_secs(20);
    while seen(start + 32) != "texture" {
        assert!(Instant::now() < until);
        send_with(host, || ());
    }
    assert_eq!(image_of(start + 32), fresh.made().copied());
});

/// A texture whose upload memory is a buffer of its own.
const HUGE: Tex = Tex { mips: &[(0, [256, 256, 64])], retiled: true };

alone!(an_upload_neither_the_card_nor_the_cpu_detiles_is_given_up_and_holds_up_no_other, |sim, host| {
    let start = recorded_heap(4);
    let bad = landed_handle(HUGE);
    crate::descriptor::write_mip_view(start, HUGE.view(bad, 0));
    write(start + 32, loaded(0x2000));
    let before = total(Loss::GivenUp);
    sim.refuse_retile.store(true, Ordering::Relaxed);
    sim.refuse_uploads.store(true, Ordering::Relaxed);
    send_with(host, || ());
    assert_eq!((seen(start), seen(start + 32)), ("null", "texture"), "the other goes in the very list that leaves it out");
    next_frame(host);
    assert_eq!((seen(start), total(Loss::GivenUp)), ("null", before));
    next_frame(host);
    assert_eq!((seen(start), total(Loss::GivenUp)), ("null", before + 1));
    settled(host);
});

alone!(a_texture_filled_from_a_given_up_one_is_given_up_too, |sim, host| {
    let start = recorded_heap(4);
    let handle = landed_handle(SMALL);
    sim.refused_images.lock().unwrap().insert(shown(SMALL, handle, 0).1);
    write(start, handle);
    send_with(host, || ());
    // Its next level set keeps levels of the texture the card refuses.
    crate::mips::set_levels(handle, 1);
    crate::mips::issued(handle);
    let before = total(Loss::GivenUp);
    for _ in 0..4 {
        next_frame(host);
    }
    assert_eq!(total(Loss::GivenUp), before + 2, "the refused one, and the one to be filled from it");
    assert_eq!(seen(start), "null");
    settled(host);
});

/// A 2D texture of the title's, whose levels are read apart.
pub(super) fn flat() -> Range2d {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9]) = (3, 256, 256, 9 << 16 | 1, DxgiFormat::R8G8B8A8_UNORM.0, 1);
    let shape = crate::texevents::handle_shape(&crate::resource::placed_desc_key(&desc), 0).expect("a console layout");
    Range2d { desc, size: shape.layout().size, largest_at: shape.layout().mips[0].offset }
}

pub(super) struct Range2d {
    desc: [u32; 14],
    pub(super) size: u64,
    /// Where level 0 starts: the others lie before it.
    pub(super) largest_at: u64,
}

impl Range2d {
    /// A handle for the levels from `first` on, nothing read.
    pub(super) fn handle(&self, first: u32) -> u64 {
        use crate::mips;
        assert!(self.largest_at > 0);
        mips::hand_out(&mips::Range {
            kind: mips::Kind::InPlace,
            texinfo: 0x1000,
            class: 0,
            desc: self.desc,
            first,
            size: self.size,
            cpu_read: false,
            shifted: false,
            content: None,
        })
    }

    pub(super) fn view(&self, handle: u64, first: u32) -> View {
        let mut words = [0u32; 16];
        (words[0], words[1], words[4], words[5]) = (DxgiFormat::R8G8B8A8_UNORM.0, 4, first, 9 - first);
        (words[10], words[11]) = (handle as u32, (handle >> 32) as u32);
        View::Placed(false, self.desc, words)
    }

    pub(super) fn image(&self, handle: u64) -> ImageId {
        *crate::texevents::lookup(&self.view(handle, 0)).expect("the handle shows a texture").0.made().expect("its image was made")
    }
}

/// Asks for the read `[from, to)` of `handle`'s open change; what lands it.
pub(super) fn read_part(handle: u64, from: u64, to: u64) -> impl FnOnce() {
    use crate::mips;
    let at = mips::read_into(handle, from, to - from) as usize;
    move || mips::landed(mips::destination(at, (to - from) as usize), true)
}

/// The images copies went into, and those copied from, in the lists of `calls` that were submitted, in order.
pub(super) fn copied(calls: &[Call]) -> Vec<(Option<ImageId>, ImageId)> {
    let sent: Vec<CmdListHandle> = calls.iter().filter_map(|c| if let Call::Submit(_, lists) = c { Some(lists.clone()) } else { None }).flatten().collect();
    let mut out: Vec<_> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Copy { cmd, dst: TextureCopyLocation::SubresourceIndex { image, .. }, src, .. } if sent.contains(cmd) => Some(match src {
                TextureCopyLocation::SubresourceIndex { image: from, .. } => (Some(*from), *image),
                TextureCopyLocation::PlacedFootprint { .. } => (None, *image),
            }),
            _ => None,
        })
        .collect();
    out.dedup();
    out
}

alone!(a_texture_that_grows_out_of_a_given_up_one_is_never_shown_half_filled, |sim, host| {
    let slot = recorded_heap(4);
    let tex = flat();
    let handle = tex.handle(1);
    let small = read_part(handle, 0, tex.largest_at);
    crate::mips::issued(handle);
    small();
    let source = tex.image(handle);
    sim.refused_images.lock().unwrap().insert(source);
    crate::descriptor::write_mip_view(slot, tex.view(handle, 1));
    // It grows by its largest level, which is read, and keeps the others of the texture the card refuses.
    crate::mips::set_levels(handle, 0);
    let large = read_part(handle, tex.largest_at, tex.size);
    crate::mips::issued(handle);
    large();
    let before = total(Loss::GivenUp);
    sim.take_calls();
    for _ in 0..6 {
        next_frame(host);
        send_with(host, || ());
    }
    assert_eq!(copied(&sim.take_calls()), [], "neither the refused texture nor any part of the grown one goes");
    assert_eq!((total(Loss::GivenUp), seen(slot)), (before + 2, "null"));
    settled(host);
});

alone!(a_texture_is_not_filled_from_one_whose_second_part_is_still_to_be_sent, |sim, host| {
    let slot = recorded_heap(4);
    let tex = flat();
    let handle = tex.handle(0);
    let (small, large) = (read_part(handle, 0, tex.largest_at), read_part(handle, tex.largest_at, tex.size));
    crate::mips::issued(handle);
    small();
    send_with(host, || ());
    large();
    let source = tex.image(handle);
    sim.refused_images.lock().unwrap().insert(source);
    crate::descriptor::write_mip_view(slot, tex.view(handle, 0));
    crate::mips::set_levels(handle, 1);
    crate::mips::issued(handle);
    sim.take_calls();
    next_frame(host);
    assert_eq!(copied(&sim.take_calls()), [], "its first part is there, its second was refused: nothing is filled from it");
    sim.refused_images.lock().unwrap().clear();
    next_frame(host);
    next_frame(host);
    let calls = copied(&sim.take_calls());
    let kept = tex.image(handle);
    assert_eq!(calls, [(None, source), (Some(source), kept)], "the second part first, then the copy out of it");
    assert_eq!(image_of(slot), Some(kept));
    settled(host);
});

alone!(the_slot_of_a_given_up_texture_shows_the_handles_next_one, |sim, host| {
    let slot = recorded_heap(4);
    let bad = landed_handle(SMALL);
    let image = shown(SMALL, bad, 0).1;
    sim.refused_images.lock().unwrap().insert(image);
    write(slot, bad);
    let before = total(Loss::GivenUp);
    for _ in 0..4 {
        next_frame(host);
        assert_eq!(seen(slot), "null", "never the texture that was not filled");
    }
    assert_eq!(total(Loss::GivenUp), before + 1);
    // The next one comes: another handle has read the same content from level 1 on, and this one drops to it. The same record.
    let size = SMALL.title_bytes() as u64;
    let other = crate::mips::hand_out(&crate::mips::Range {
        kind: crate::mips::Kind::InPlace,
        texinfo: 0x1000,
        class: 0,
        desc: SMALL.resource(),
        first: 1,
        size,
        cpu_read: false,
        shifted: false,
        content: Some(crate::mips::Content { path: 0x5EED, index: 1 }),
    });
    let land = read_part(other, 0, size);
    crate::mips::issued(other);
    land();
    crate::mips::set_levels(bad, 1);
    assert!(!crate::mips::wants_reads(bad));
    crate::mips::issued(bad);
    send_with(host, || ());
    send_with(host, || ());
    let next = shown(SMALL, bad, 0).1;
    assert_ne!(next, image);
    assert_eq!(image_of(slot), Some(next));
    settled(host);
});

alone!(a_placed_texture_whose_bytes_never_come_is_given_up, |sim, host| {
    let slot = recorded_heap(4);
    let memory = Box::leak(vec![0x5Au8; SMALL.title_bytes() + 0x2000].into_boxed_slice()).as_ptr() as usize;
    let at = memory.next_multiple_of(0x1000);
    crate::titlepages::registry().discard(&[(at, at + SMALL.title_bytes().next_multiple_of(0x1000))], |_, _| true);
    let view = SMALL.view(at as u64, 0);
    let before = total(Loss::GivenUp);
    crate::texevents::placed(&view);
    crate::descriptor::write_mip_view(slot, view);
    let until = Instant::now() + Duration::from_secs(20);
    while total(Loss::GivenUp) == before {
        assert!(Instant::now() < until, "the read never ended");
        send_with(host, || ());
    }
    send_with(host, || ());
    assert_eq!((total(Loss::ReadFailed), seen(slot)), (1, "null"));
    settled(host);
});

alone!(a_buffer_view_written_over_a_waiting_slot_stands, |sim, host| {
    let slot = recorded_heap(4);
    let at = 0x5_5E00_0000u64;
    // The slot waits for the texture of a copied view, whose upload is still told after the next write.
    let texture = loaded(0x2000);
    write(slot + 32, texture);
    crate::descriptor::copy_simple(std::ptr::null(), 1, slot, slot + 32, 0);
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7]) = (1, 256, 1, 1 << 16 | 1);
    let mut words = [0u32; 16];
    // A raw view of 64 words.
    (words[0], words[1], words[6], words[8]) = (39, 1, 64, 1);
    (words[10], words[11]) = (at as u32, (at >> 32) as u32);
    assert!(crate::descriptor::test_write(slot, View::Placed(false, resource, words)));
    assert_eq!(seen(slot), "buffer");
    send_with(host, || ());
    assert_eq!((seen(slot), seen(slot + 32)), ("buffer", "texture"), "the drain leaves the buffer view as it is");
    settled(host);
});

alone!(a_copied_view_of_a_texture_not_sent_shows_it_only_once_it_is, |sim, host| {
    let start = recorded_heap(4);
    let (own, table) = (start, start + 32);
    let old = loaded(0x2000);
    write(table, old);
    send_with(host, || ());
    let new = loaded(0x3000);
    write(own, new);
    crate::descriptor::copy_simple(std::ptr::null(), 1, table, own, 0);
    let old = shown(SMALL, old, 0).1;
    assert!([None, Some(old)].contains(&image_of(table)), "no list reads the new image unfilled");
    send_with(host, || ());
    assert_eq!(image_of(table), Some(shown(SMALL, new, 0).1));
    assert_eq!(image_of(own), image_of(table));
    settled(host);
});

alone!(views_written_by_many_threads_while_drains_run_all_end_up_shown, |sim, host| {
    const THREADS: u64 = 4;
    const EACH: u64 = 400;
    let start = recorded_heap((THREADS * EACH) as u32);
    let running = AtomicU32::new(THREADS as u32);
    let handles = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let (running, handles) = (&running, &handles);
            scope.spawn(move || {
                for n in t * EACH..(t + 1) * EACH {
                    let slot = start + 32 * n;
                    // Every third slot is written twice, the first view's texture released at once.
                    if n % 3 == 0 {
                        let first = loaded(0x10_0000 + n as usize);
                        write(slot, first);
                        crate::mips::field_names(first, false);
                    }
                    let handle = loaded(0x20_0000 + n as usize);
                    write(slot, handle);
                    handles.lock().unwrap().push((slot, handle));
                }
                running.fetch_sub(1, Ordering::Relaxed);
            });
        }
        while running.load(Ordering::Relaxed) > 0 {
            send_with(host, || ());
        }
    });
    send_with(host, || ());
    settled(host);
    let handles = handles.into_inner().unwrap();
    let lost = handles.iter().filter(|&&(slot, handle)| image_of(slot) != Some(shown(SMALL, handle, 0).1)).count();
    assert_eq!((handles.len() as u64, lost), (THREADS * EACH, 0));
});

const ZERO: &str = "lost_slots::a_texture_whose_title_bytes_are_all_zero_is_counted_and_a_good_one_is_not";

#[test]
fn a_texture_whose_title_bytes_are_all_zero_is_counted_and_a_good_one_is_not() {
    let Some((..)) = isolated(ZERO) else { return };
    let before = total(Loss::SourceZero);
    let good = loaded(0x2000);
    assert_eq!(total(Loss::SourceZero), before);
    let memory = Box::leak(vec![0u8; SMALL.title_bytes()].into_boxed_slice()).as_ptr() as usize;
    let zero = crate::mips::hand_out_loaded(&crate::mips::Loaded {
        texture: 0x4000,
        desc: SMALL.resource(),
        memory,
        size: SMALL.title_bytes() as u64,
        row_prefix_len: 0,
    });
    assert_eq!(total(Loss::SourceZero), before + 1);
    let zero_of = |handle| shown_book(handle).0;
    assert_eq!((zero_of(good), zero_of(zero)), (Some(false), Some(true)));
    assert_eq!(shown_book(zero).1, "loaded 0x4000, 16x8x4 levels 3 format 28");
}

fn shown_book(handle: u64) -> (Option<bool>, String) {
    let (hosted, _) = crate::texevents::lookup(&SMALL.view(handle, 0)).expect("the handle shows a texture");
    (hosted.book().source_zero(), hosted.said())
}

#[test]
#[ignore = "a measurement: run alone, by name, with --nocapture"]
fn cost_of_view_writes_sent_textures_and_the_null_check() {
    let Some((_, host)) = isolated("lost_slots::cost_of_view_writes_sent_textures_and_the_null_check") else { return };
    const SLOTS: u32 = 10_000;
    let start = recorded_heap(SLOTS);
    let handles: Vec<u64> = (0..SLOTS as usize).map(|n| loaded(0x10_0000 + n)).collect();
    let per = |began: Instant| began.elapsed().as_nanos() as f64 / f64::from(SLOTS);
    let began = Instant::now();
    for (n, &handle) in handles.iter().enumerate() {
        write(start + 32 * n as u64, handle);
    }
    eprintln!("a view write: {:.0} ns", per(began));
    let began = Instant::now();
    send_with(host, || ());
    eprintln!("a texture sent and shown by its record: {:.0} ns", per(began));
    assert_eq!(seen(start + 32), "texture");
    crate::host::test_finished(FIRST);
    let numbers: Vec<u32> = (0..SLOTS).collect();
    let began = Instant::now();
    crate::slotguard::bound(start, &numbers);
    eprintln!("the null check, a slot told at a first bind: {:.1} ns", per(began));
    let began = Instant::now();
    for _ in 0..SLOTS.div_ceil(512) {
        crate::slotguard::test_settled(1);
    }
    eprintln!("the null check, a slot looked at: {:.0} ns", per(began));
}
