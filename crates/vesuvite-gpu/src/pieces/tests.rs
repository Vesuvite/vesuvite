use super::*;

static SERIAL: Mutex<()> = Mutex::new(());

/// A fresh table with the range open and no backend, so no upload memory can be made.
fn fresh() -> std::sync::MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert!(crate::backend::backend().is_none(), "these tests need no installed backend");
    RANGE[0].store(0x1_0000_0000, Relaxed);
    RANGE[1].store(4 * LARGE, Relaxed);
    *state() = Some(State::default());
    OWED_LEN.store(0, Ordering::Release);
    HAS_COPIES.store(false, Ordering::Release);
    guard
}

fn live_piece(system: usize, len: usize) -> (u64, u64) {
    let mut g = state();
    let s = g.as_mut().unwrap();
    s.enter(0x77, 0, 0, system, len, 0, Kind::Other, (len as u64).next_multiple_of(UNIT))
}

/// A live piece at slot 0 whose buffer is entered, so its copies can be queued.
fn piece_with_buffer(system: usize, len: usize) -> (u64, u64) {
    state().as_mut().unwrap().buffers.insert(0, Buffer { resource: BufferId::from_parts(0x7e57, 0), place: crate::hostmem::Place::Card, units: 0, free: None, held: None });
    live_piece(system, len)
}

/// Upload memory of a test's own, told apart in the queued copies by `tag`.
fn cut_for_test(tag: u32, len: usize) -> Cut {
    let bytes: &'static mut [u8] = Box::leak(vec![0u8; len].into_boxed_slice());
    (crate::host::OwnedBuffer::new(BufferId::from_parts(0x7e58, tag)), 0, bytes.as_mut_ptr())
}

fn queued_tags() -> Vec<u32> {
    state().as_ref().unwrap().copies.iter().map(|c| c.from.id().generation()).collect()
}

fn owe(fill: Owed) {
    assert!(state().as_mut().unwrap().owe(fill));
}

fn table() -> (usize, usize, u64, usize) {
    let g = state();
    let s = g.as_ref().unwrap();
    (s.pieces.len(), s.by_object.len(), s.bytes, s.owed.len())
}

#[test]
fn a_fill_with_no_upload_memory_is_owed_and_ends_with_its_piece() {
    let _g = fresh();
    let (address, id) = live_piece(0x4000_0000, 1024);
    let before = table();
    filled(0x4000_0000, 512);
    assert_eq!(table(), (before.0, before.1, before.2, 1));
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 1);
    filled(0x4000_0200, 512);
    let owed = state().as_ref().unwrap().owed.clone();
    assert_eq!(owed, vec![Owed { address, id, system: 0x4000_0000, len: 1024, at: 0 }]);
    retry_owed();
    assert_eq!(table(), (before.0, before.1, before.2, 1));
    state().as_mut().unwrap().release(address);
    assert_eq!(table().3, 0);
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 0);
    retry_owed();
    assert_eq!(table().2, before.2);
}

#[test]
fn an_owed_fill_of_a_gone_piece_is_not_kept() {
    let _g = fresh();
    let (address, id) = live_piece(0x4000_0000, 256);
    state().as_mut().unwrap().release(address);
    assert!(!state().as_mut().unwrap().owe(Owed { address, id, system: 0x4000_0000, len: 256, at: 0 }));
    assert_eq!(table().3, 0);
}

#[test]
fn a_making_with_no_upload_memory_leaves_the_table_as_it_was() {
    let _g = fresh();
    let before = table();
    assert_eq!(make_in_arena(0x99, 0, 0x4000_0000, 4096, 0), None);
    assert_eq!(table(), before);
    assert_eq!(make_in_arena(0x99, 0, 0x4000_0000, 4096, 0), None);
    assert_eq!(table(), before);
    let g = state();
    assert!(g.as_ref().unwrap().by_system.is_empty());
}

#[test]
fn a_newer_fill_of_a_piece_cannot_queue_while_an_older_owed_read_is_being_queued() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 1024);
    let fill = Owed { address, id, system: 0x4000_0000, len: 512, at: 0 };
    owe(fill);
    let (tx, rx) = std::sync::mpsc::channel();
    let mut newer = None;
    let queued = publish(fill, cut_for_test(1, 512), true, |_| {
        newer = Some(std::thread::spawn(move || {
            let queued = publish(fill, cut_for_test(2, 512), false, |_| Readout::Read);
            let _ = tx.send(());
            queued
        }));
        let raced = rx.recv_timeout(std::time::Duration::from_millis(200)).is_ok();
        assert!(!raced, "a newer fill was queued between an older fill's read and its queuing");
        Readout::Read
    });
    assert!(queued);
    assert!(newer.unwrap().join().unwrap());
    assert_eq!(queued_tags(), vec![1, 2], "the newer fill's bytes must be queued last");
}

#[test]
fn an_owed_fill_stays_owed_while_another_retrier_is_cutting_for_it() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 1024);
    let fill = Owed { address, id, system: 0x4000_0000, len: 512, at: 0 };
    owe(fill);
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 1);
    retry_owed_by(
        |len| {
            assert_eq!(OWED_LEN.load(Ordering::Acquire), 1, "a claimed fill must stay visible to the submission thread");
            retry_owed_by(|len| Ok(cut_for_test(1, len as usize)), |_, _| Readout::Read);
            assert_eq!(queued_tags(), vec![1]);
            Ok(cut_for_test(2, len as usize))
        },
        |_, _| Readout::Read,
    );
    assert_eq!(queued_tags(), vec![1], "the fill queued by the other retrier is not queued twice");
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 0);
    assert!(state().as_ref().unwrap().owed.is_empty());
}

#[test]
fn an_owed_fill_leaves_the_owed_list_only_as_its_copy_is_queued() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 1024);
    let fill = Owed { address, id, system: 0x4000_0000, len: 512, at: 0 };
    owe(fill);
    let queued = publish(fill, cut_for_test(1, 512), true, |_| {
        assert_eq!(OWED_LEN.load(Ordering::Acquire), 1);
        assert_eq!(state().as_ref().unwrap().owed, vec![fill]);
        assert!(queued_tags().is_empty());
        Readout::Read
    });
    assert!(queued);
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 0);
    assert_eq!(queued_tags(), vec![1]);
}

#[test]
fn a_large_owed_fill_with_no_upload_memory_does_not_starve_smaller_ones() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 0x20000);
    let large = Owed { address, id, system: 0x4000_0000, len: 0x8000, at: 0 };
    let small = Owed { address, id, system: 0x4000_9000, len: 0x100, at: 0x9000 };
    let as_large = Owed { address, id, system: 0x4000_a000, len: 0x8000, at: 0xa000 };
    owe(large);
    owe(small);
    owe(as_large);
    let mut tried = Vec::new();
    retry_owed_by(
        |len| {
            tried.push(len);
            if len > 0x1000 { Err(NoUpload::StillShort) } else { Ok(cut_for_test(1, len as usize)) }
        },
        |_, _| Readout::Read,
    );
    assert_eq!(tried, vec![0x8000, 0x100], "the small fill is tried after the large one fails; one as large is not");
    assert_eq!(queued_tags(), vec![1]);
    assert_eq!(state().as_ref().unwrap().owed, vec![large, as_large]);
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 2);
}

#[test]
fn a_failed_fill_skips_only_longer_fills_of_its_own_kind_of_upload_memory() {
    let _g = fresh();
    const MIB: usize = 1 << 20;
    let slab_max = OWN_UPLOAD as usize;
    assert!(!own_upload(slab_max as u64) && own_upload(slab_max as u64 + 1));
    let (address, id) = piece_with_buffer(0x4000_0000, 80 * MIB);
    let fill = |from: usize, len: usize| Owed { address, id, system: 0x4000_0000 + from, len, at: from as u64 };
    let slab_fails = fill(0, 4 * MIB);
    let own_after_slab = fill(5 * MIB, slab_max + MIB);
    let longer_slab = fill(15 * MIB, slab_max);
    let own_fails = fill(24 * MIB, 16 * MIB);
    let longer_own = fill(41 * MIB, 20 * MIB);
    let shorter_own = fill(62 * MIB, 10 * MIB);
    let small_slab = fill(73 * MIB, 0x100);
    for f in [slab_fails, own_after_slab, longer_slab, own_fails, longer_own, shorter_own, small_slab] {
        owe(f);
    }
    let mut tried = Vec::new();
    retry_owed_by(
        |len| {
            tried.push(len as usize);
            let short = if own_upload(len) { len > 12 << 20 } else { len > 1 << 20 };
            if short { Err(NoUpload::StillShort) } else { Ok(cut_for_test(tried.len() as u32, len as usize)) }
        },
        |_, _| Readout::Read,
    );
    assert_eq!(
        tried,
        vec![4 * MIB, slab_max + MIB, 16 * MIB, 10 * MIB, 0x100],
        "a failed slab fill must not skip an own-buffer fill, nor a failed own-buffer fill a slab one"
    );
    assert_eq!(queued_tags(), vec![2, 4, 5]);
    assert_eq!(state().as_ref().unwrap().owed, vec![slab_fails, longer_slab, own_fails, longer_own]);
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 4);
}

fn unreadable_pieces_faults() -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|e| (e.subsystem, e.name) == ("gpu.upload", "unreadable_pieces")).map_or(0, |e| e.count)
}

#[test]
fn unreadable_fill_is_dropped_not_queued() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x10, 512);
    let fill = Owed { address, id, system: 0x10, len: 512, at: 0 };
    state().as_mut().unwrap().bytes = 512;
    let faults = unreadable_pieces_faults();
    assert!(!publish(fill, cut_for_test(1, 512), false, |into| read_fill(&fill, into)));
    assert!(queued_tags().is_empty(), "stale upload bytes must never be queued");
    assert_eq!(table().2, 0, "the cut upload bytes are released");
    assert_eq!(unreadable_pieces_faults(), faults + 1);
    assert!(!publish(fill, cut_for_test(2, 512), false, |_| Readout::NotCommitted));
    assert!(queued_tags().is_empty());
}

#[test]
fn a_settled_owed_fill_publishes_its_copy_before_the_owed_count_drops() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 1024);
    let fill = Owed { address, id, system: 0x4000_0000, len: 512, at: 0 };
    owe(fill);
    assert!(!HAS_COPIES.load(Ordering::Acquire));
    assert!(publish(fill, cut_for_test(1, 512), true, |_| Readout::Read));
    assert_eq!(OWED_LEN.load(Ordering::Acquire), 0);
    assert!(HAS_COPIES.load(Ordering::Acquire));
    assert_eq!(take().len(), 1);
    assert!(!HAS_COPIES.load(Ordering::Acquire));
}

#[test]
fn a_submission_that_sees_nothing_owed_sees_every_settled_copy() {
    let _g = fresh();
    let (address, id) = piece_with_buffer(0x4000_0000, 1024);
    let fill = Owed { address, id, system: 0x4000_0000, len: 256, at: 0 };
    let data = Box::leak(vec![0u8; 256].into_boxed_slice()).as_mut_ptr() as usize;
    const ROUNDS: u64 = 20_000;
    let owing = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            let mut queued = 0u64;
            for _ in 0..ROUNDS {
                if !state().as_mut().unwrap().owe(fill) {
                    break;
                }
                owing.fetch_add(1, Ordering::Release);
                let cut = (crate::host::OwnedBuffer::new(BufferId::from_parts(0x7e58, 1)), 0, data as *mut u8);
                queued += u64::from(publish(fill, cut, true, |_| Readout::Read));
            }
            done.store(true, Ordering::Release);
            queued
        });
        let mut taken = 0u64;
        loop {
            let finished = done.load(Ordering::Acquire);
            let owed_before = owing.load(Ordering::Acquire);
            let skips_retry = OWED_LEN.load(Ordering::Acquire) == 0;
            let skips_take = !HAS_COPIES.load(Ordering::Acquire);
            if skips_retry && skips_take {
                assert!(taken >= owed_before, "a submission saw nothing owed and no copies with {} settled fill(s) untaken", owed_before - taken);
            }
            taken += take().len() as u64;
            if finished {
                break;
            }
        }
        assert_eq!(writer.join().unwrap(), ROUNDS);
        assert_eq!(taken + take().len() as u64, ROUNDS);
    });
}

#[test]
fn pieces_that_go_with_their_memory_are_counted_apart_while_lists_hold_packets() {
    const NAME: &str = "pieces::tests::pieces_that_go_with_their_memory_are_counted_apart_while_lists_hold_packets";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PIECES_HELD", NAME, |_| ()) {
        return;
    }
    let _g = fresh();
    let counted = crate::list::test_counted(|| {
        live_piece(0x4000_0000, 1024);
        state().as_mut().unwrap().enter(0x78, 0, 1024, 0x4000_0400, 1024, 0, Kind::Other, 1024);
        released(0x5000_0000, 0x1_0000);
        released(0x4000_0000, 0x1_0000);
        assert_eq!(table().0, 0);
    });
    assert_eq!(counted, [vec![("pieces", [1, 0, 0])], vec![("pieces", [1, 1, 2])]]);
}

/// Sixteen threads that find the upload buffer full, and go on to fill others: one new buffer at a time, cuts apart, and none made for nothing.
#[test]
fn sixteen_threads_share_the_next_upload_buffer() {
    use std::sync::atomic::Ordering::SeqCst;
    let made = AtomicUsize::new(0);
    // Never written, so it is no memory.
    let memory = Mutex::new(Vec::<Vec<u8>>::new());
    let new = |bytes: u64| {
        std::thread::sleep(Duration::from_millis(3));
        let mut block = Vec::<u8>::with_capacity(bytes as usize);
        let data = block.as_mut_ptr();
        memory.lock().unwrap().push(block);
        (HostBuffer::new(BufferId::from_parts(0x5200 + made.fetch_add(1, SeqCst) as u32, 1)), data)
    };
    let make = |lacks| match lacks {
        Lacks::Own(bytes) => {
            let (buffer, data) = new(bytes);
            Ok::<_, NoUpload>(Made::Own(buffer, data))
        }
        Lacks::Block => {
            let (buffer, data) = new(UPLOAD);
            Ok(Made::Upload(Upload { buffer, data, used: 0 }))
        }
    };
    let (buffer, data) = new(UPLOAD);
    let (lock, blocks) = (Mutex::new(Some(State { upload: Some(Upload { buffer, data, used: UPLOAD }), ..State::default() })), Blocks::new("test"));
    let start = std::sync::Barrier::new(16);
    let cuts: Vec<(u64, Cut)> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..16u64)
            .map(|t| {
                let (start, blocks, lock, make) = (&start, &blocks, &lock, &make);
                scope.spawn(move || {
                    start.wait();
                    let first = blocks.cut(lock, 100, make).unwrap();
                    start.wait();
                    assert!(blocks.line().starts_with("made=1 unused=0"), "{}", blocks.line());
                    start.wait();
                    let lens = (0..20u64).map(|i| ((t * 977 + i * 131_071 * 13) % (OWN_UPLOAD + (1 << 20))).max(1));
                    std::iter::once((100, first)).chain(lens.map(|len| (len, blocks.cut(lock, len, make).unwrap()))).map(|(len, cut)| (len, (cut.0, cut.1, cut.2 as usize))).collect::<Vec<_>>()
                })
            })
            .collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).map(|(len, (buffer, at, data))| (len, (buffer, at, data as *mut u8))).collect()
    });
    let mut parts: Vec<(u64, u64, u64)> = cuts.iter().filter(|(len, _)| !own_upload(*len)).map(|(len, (buffer, at, _))| (buffer.id().raw(), *at, at + len)).collect();
    assert!(parts.iter().all(|p| p.1.is_multiple_of(16) && p.2 <= UPLOAD));
    parts.sort_unstable();
    assert!(parts.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "two cuts share bytes");
    let line = blocks.line();
    assert!(line.contains(" unused=0 ") && line.contains(" overdue=0 "), "{line}");
}
