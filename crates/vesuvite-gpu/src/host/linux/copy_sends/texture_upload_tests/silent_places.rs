//! What a player would see and no counter tells: a texture black for a frame, one shown after it was let go, a finer level that never comes.

use super::lost_slots::*;
use super::*;

alone!(a_finer_level_shows_in_the_drain_that_sends_it_and_the_coarse_one_until_then, |sim, host| {
    let start = recorded_heap(4);
    let (own, table) = (start, start + 32);
    let tex = flat();
    let handle = tex.handle(1);
    let small = read_part(handle, 0, tex.largest_at);
    crate::mips::issued(handle);
    small();
    let write = |first: u32| {
        crate::descriptor::write_mip_view(own, tex.view(handle, first));
        crate::descriptor::copy_simple(std::ptr::null(), 1, table, own, 0);
    };
    write(1);
    send_with(host, || ());
    let coarse = tex.image(handle);
    let see = || [own, table].map(image_of);
    assert_eq!(see(), [Some(coarse); 2]);

    crate::mips::set_levels(handle, 0);
    let large = read_part(handle, tex.largest_at, tex.size);
    crate::mips::issued(handle);
    next_frame(host);
    assert_eq!(see(), [Some(coarse); 2], "asked for, not read");
    large();
    write(0);
    assert_eq!(see(), [Some(coarse); 2], "read, not sent: neither black nor unfilled");
    sim.refuse_helpers.store(true, Ordering::Relaxed);
    next_frame(host);
    sim.refuse_helpers.store(false, Ordering::Relaxed);
    assert_eq!(see(), [Some(coarse); 2], "nor in a drain whose list is refused");
    next_frame(host);
    let fine = tex.image(handle);
    assert_ne!(fine, coarse, "the drain that sent it made it the handle's");
    assert_eq!(see(), [Some(fine); 2]);
    settled(host);
});

/// Drains until the slot at `slot` shows an image that is not `old`.
fn shows_another(host: &Host, slot: u64, old: Option<ImageId>) -> ImageId {
    let until = Instant::now() + Duration::from_secs(20);
    loop {
        next_frame(host);
        match image_of(slot) {
            Some(image) if Some(image) != old => return image,
            _ => assert!(Instant::now() < until, "the slot shows {}", seen(slot)),
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

alone!(memory_let_go_takes_its_texture_off_the_slot_and_its_upload_off_the_queue, |sim, host| {
    let rig = &super::linked::records(sim);
    let slot = rig.handle(0);
    let at = SMALL.title_memory() as u64;
    let view = SMALL.view(at, 0);
    let place = || {
        crate::texevents::placed(&view);
        crate::descriptor::write_mip_view(slot, view.clone());
    };
    place();
    let old = shows_another(host, slot, None);
    // Its next bytes are read and wait for a drain as the memory goes.
    place();
    let until = Instant::now() + Duration::from_secs(20);
    while !crate::texevents::test_all_read() {
        assert!(Instant::now() < until, "the texture thread read no upload in time");
        std::thread::sleep(Duration::from_millis(1));
    }
    crate::texevents::unmapped(at as usize, SMALL.title_bytes());
    sim.take_calls();
    let frames = || for _ in 0..4 {
        next_frame(host);
        rig.settle_of_the_host();
    };
    let all_done = || crate::frame::Reached::now().covers(&crate::frame::ticket());
    frames();
    assert!(!all_done());
    assert_eq!(image_of(slot), Some(old), "the card may still read it: work sent before is not through");
    sim.finishes.store(true, Ordering::Relaxed);
    let until = Instant::now() + Duration::from_secs(20);
    while !all_done() {
        assert!(Instant::now() < until, "the work sent before never ended");
        host.reap_in_flight();
        std::thread::sleep(Duration::from_millis(1));
    }
    frames();
    assert_eq!(copied(&sim.take_calls()), [], "no bytes of memory that went reach the card");
    assert_eq!(seen(slot), "null", "nor does the slot go on showing them once it is");
    settled(host);
    place();
    assert_ne!(shows_another(host, slot, Some(old)), old, "what is placed there next is shown");
    settled(host);
});
