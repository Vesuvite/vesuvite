use super::*;
use std::time::{Duration, Instant};

/// Runs `f` with the allocator's lock held, as its releases do.
pub(crate) fn under_the_lock(f: impl FnOnce()) {
    let _held = state();
    f();
}

#[test]
fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
    const MIB: u64 = 1 << 20;
    assert_eq!(auto_stream_budget(2000 * MIB, 8 << 30), 2000 * MIB);
    assert_eq!(auto_stream_budget(2000 * MIB, 16 << 30), 2000 * MIB);
    // Whatever others hold of it now: that is the steering's.
    assert_eq!(auto_stream_budget(0, 8 << 30), ((8 << 30) / 3) & !0xFFFF);
    assert_eq!(auto_stream_budget(0, 10 << 30), 0);
    assert_eq!(auto_stream_budget(0, 16 << 30), 0);
    assert_eq!(auto_stream_budget(0, 0), 0, "nobody says how large it is");
}

fn refused(budget: u64, budget_bytes: u64, room: u64, room_bytes: u64) -> Refused {
    Refused { budget, budget_bytes, room, room_bytes }
}

#[test]
fn settling_resting_entries_reuses_capacity_while_reads_remain_in_flight() {
    let mut resting = Vec::with_capacity(8);
    resting.extend([(1u32, 0usize, 1u32), (2, 0, 1), (3, 0, 1), (4, 0, 1)]);
    let capacity = resting.capacity();
    let mut released = [0u32; 2];
    let mut released_count = 0;

    settle_resting(
        &mut resting,
        |page, _| page % 2 == 0,
        |page, _, _| {
            released[released_count] = page;
            released_count += 1;
        },
    );

    released.sort_unstable();
    assert_eq!(released, [1, 3]);
    assert_eq!(resting.len(), 2);
    assert!(resting.iter().all(|(page, _, _)| page % 2 == 0));
    assert_eq!(resting.capacity(), capacity);

    for _ in 0..32 {
        settle_resting(
            &mut resting,
            |_, _| true,
            |_, _, _| panic!("in-flight entries must remain"),
        );
        assert_eq!(resting.capacity(), capacity);
    }
}

#[test]
fn refusals_quiet_until_a_hand_out_is_refused() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert_eq!(r.note(t0, Refused::default()), None);
    assert_eq!(r.note(t0 + Duration::from_secs(600), Refused::default()), None);
}

#[test]
fn first_refusal_said_at_once_then_at_most_once_a_period() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert_eq!(
        r.note(t0, refused(3, 3 << 20, 1, 64 << 10)),
        Some((refused(3, 3 << 20, 1, 64 << 10), None))
    );
    // Within the period: counted and summed, not said.
    assert_eq!(
        r.note(t0 + Duration::from_secs(1), refused(5, 5 << 20, 0, 0)),
        None
    );
    assert_eq!(
        r.note(
            t0 + REFUSALS_EVERY - Duration::from_millis(1),
            refused(2, 8 << 10, 4, 4 << 20)
        ),
        None
    );
    // At the period: the sums since the last line, per reason, and the time since it.
    assert_eq!(
        r.note(t0 + REFUSALS_EVERY, Refused::default()),
        Some((refused(7, (5 << 20) + (8 << 10), 4, 4 << 20), Some(REFUSALS_EVERY)))
    );
    // Counts and bytes start again from zero.
    assert_eq!(r.note(t0 + 3 * REFUSALS_EVERY, Refused::default()), None);
    assert_eq!(
        r.note(t0 + 3 * REFUSALS_EVERY, refused(0, 0, 2, 128 << 10)),
        Some((refused(0, 0, 2, 128 << 10), Some(2 * REFUSALS_EVERY)))
    );
}

#[test]
fn refusals_line_says_the_bytes_refused_per_reason() {
    let line = refusals_line(
        refused(12, 48 << 20, 3, 1_258_291),
        Some(REFUSALS_EVERY),
        1998 << 20,
        2000 << 20,
        budget_from(BUDGET_AUTO),
    );
    assert_eq!(
        line,
        "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB \
             for room in the arena in the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, \
             automatic for this card's memory); while refused, the title may show lower-detail or \
             missing streamed models and textures"
    );
    let first = refusals_line(
        refused(1, 64 << 10, 0, 0),
        None,
        0,
        0,
        budget_from(BUDGET_TITLES),
    );
    assert!(first.contains(
        "1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the \
             arena since the start (in use 0.0 MB of a 0.0 MB budget, the title's own)"
    ));
    assert_eq!(budget_from(BUDGET_ASKED), "asked for at launch");
}

#[test]
fn the_lock_is_taken_only_with_refusals_new_or_held() {
    assert!(!must_note(Refused::default(), false));
    assert!(must_note(Refused::default(), true));
    assert!(must_note(refused(0, 0, 1, 0), false));
    // Bytes swapped in the report after their count still go in.
    assert!(must_note(refused(0, 64 << 10, 0, 0), false));
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert!(!r.held());
    assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
    assert!(!r.held());
    assert_eq!(r.note(t0, refused(0, 0, 1, 1)), None);
    assert!(r.held());
    assert!(r.note(t0 + REFUSALS_EVERY, Refused::default()).is_some());
    assert!(!r.held());
}

#[test]
fn refusal_sums_saturate() {
    let mut r = Refusals::new();
    let t0 = Instant::now();
    assert!(r.note(t0, refused(1, 1, 0, 0)).is_some());
    assert_eq!(r.note(t0, refused(1, u64::MAX, 0, 0)), None);
    assert_eq!(
        r.note(t0 + REFUSALS_EVERY, Refused::default()),
        Some((refused(1, u64::MAX, 0, 0), Some(REFUSALS_EVERY)))
    );
}

#[cfg(target_os = "linux")]
mod released_memory {
    use super::*;
    use crate::resource::{placed_bytes, placed_desc_key, texture_at};

    extern "win64" fn no_lock(_: usize) {}

    /// The title's counters in a leaked array: nothing used, a budget of 1 GiB.
    fn title_over() -> Locked {
        title_at(Box::leak(Box::new([0, 1 << 30, 0, 0]))).0
    }

    /// The title over `counters`: used, budget, starved, peak; and the state, the load, the pointer to its pressure manager and the count there.
    fn title_at(counters: &'static mut [u64; 4]) -> (Locked, &'static [AtomicU64; 4]) {
        let at = counters.as_mut_ptr() as usize;
        let more: &'static [AtomicU64; 4] = Box::leak(Box::new([const { AtomicU64::new(0) }; 4]));
        let of = |i: usize| std::ptr::from_ref(&more[i]) as usize;
        more[2].store(of(0) as u64, Relaxed);
        let lock = no_lock as extern "win64" fn(usize) as usize;
        let title = Title {
            lock: 0, lock_fn: lock, unlock_fn: lock, used: at, budget: at + 8, starved: at + 16, peak: at + 24,
            pressure: of(2), nothing_left_at: 24, ends_state: of(0), ends_load: of(1), categories: 0,
        };
        (Locked(Box::leak(Box::new(title))), more)
    }

    /// The title as it plays its frames over a budget the layer lowered to 1,194 MB with 1,285 in use, as in the crash of 24 Dec 2026: what it loads is needed whole and nothing can be freed.
    #[test]
    fn a_title_that_would_end_the_game_for_memory_gets_its_own_budget_back() {
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PAGER", "pager::tests::released_memory::a_title_that_would_end_the_game_for_memory_gets_its_own_budget_back", |_| ()) {
            return;
        }
        const MIB: u64 = 1 << 20;
        let (t, title) = title_at(Box::leak(Box::new([1285 * MIB, 1194 * MIB, 0, 0])));
        let [state, load, _, frames] = title;
        let _ = TITLE.set(*t.0);
        TITLES_OWN.store(2730 * MIB, Relaxed);
        let set_budget = |to: u64| unsafe { (t.0.budget as *mut u64).write_volatile(to) };
        // One turn of the title: its look at the pressure, then `loads`, each of which says how much it could not have. Whether the title still runs.
        let turn = |loads: &mut dyn FnMut() -> bool| {
            pressure_update();
            let starved = unsafe { (t.0.starved as *const u8).read_volatile() } != 0;
            unsafe { (t.0.starved as *mut u8).write_volatile(0) };
            if starved && frames.load(Relaxed) >= 3 && (state.load(Relaxed) > 1 || load.load(Relaxed) & 1 != 0) {
                return false;
            }
            if starved { frames.fetch_add(1, Relaxed) } else { frames.swap(0, Relaxed) };
            if !loads() {
                t.starve();
            }
            // The steering, which has to hold still meanwhile.
            set_budget(least_budget(t.budget()).unwrap().max(1194 * MIB));
            true
        };
        // A texture job goes by the budget itself, as the title's own code does, and never asks this allocator.
        let left = std::cell::Cell::new(300 * MIB);
        let mut texture_job = || {
            let room = t.budget().saturating_sub(t.used());
            let takes = left.get().min(40 * MIB);
            if takes > room {
                return false;
            }
            t.set_used(t.used() + takes);
            left.set(left.get() - takes);
            true
        };
        for (byte, ends) in [(state, 2), (load, 1)] {
            (state.store(0, Relaxed), load.store(0, Relaxed));
            (t.set_used(1285 * MIB), set_budget(1194 * MIB), left.set(300 * MIB));
            // In play it is refused, and may be for good; the title counts there too.
            for _ in 0..20 {
                assert!(turn(&mut texture_job));
            }
            assert_eq!((t.used(), t.budget()), (1285 * MIB, 1194 * MIB), "a refusal stays one");
            assert!(frames.load(Relaxed) > 3, "the count stands over the title's limit when the pause or the load begins");
            byte.store(ends, Relaxed);
            for i in 0..60 {
                assert!(turn(&mut texture_job), "the title ended the game at turn {i}");
            }
            assert_eq!((t.used(), t.budget()), (1585 * MIB, 1585 * MIB), "all of it is there, and the budget follows the use again");
        }
        // The same for what does ask it.
        assert_eq!(least_budget(2730 * MIB), Some(1585 * MIB));
        frames.store(1, Relaxed);
        assert_eq!(least_budget(2730 * MIB), Some(2730 * MIB), "the steering takes nothing back meanwhile");
        assert!(!t.has_room(1145 * MIB + PAGE as u64), "never past what the title set");
        assert!(t.has_room(1145 * MIB) && t.budget() == 2730 * MIB);
        (set_budget(1585 * MIB), frames.store(0, Relaxed));
        assert!(!t.has_room(MIB), "it freed something since");
    }

    fn texture_words() -> [u32; 14] {
        let mut words = [0u32; 14];
        words[0] = 3;
        words[2] = 0x1_0000;
        words[4] = 64;
        words[6] = 64;
        words[7] = 1 | 1 << 16;
        words[8] = 28;
        words[9] = 1;
        words
    }

    /// An arena of two pages over a mapping of the test's own, nothing committed.
    fn arena() -> State {
        // SAFETY: an anonymous mapping, kept for the test's life.
        let at = unsafe {
            libc::mmap(std::ptr::null_mut(), 2 * PAGE, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(at, libc::MAP_FAILED);
        State::new(at as usize, 2)
    }

    #[test]
    fn a_released_block_and_an_emptied_small_page_evict_placed_textures() {
        let key = placed_desc_key(&texture_words());
        let bytes = placed_bytes(&key).expect("a texture has a size");
        assert!(bytes <= PAGE as u64);
        let t = title_over();
        let mut st = arena();

        let block = st.block(PAGE as u64, Kind::Cpu).expect("a block");
        let inside = block as u64 + PAGE as u64 - bytes;
        let made = texture_at(inside, &key).expect("placed in the block").this();
        assert_eq!(texture_at(inside, &key).map(|p| p.this()), Some(made), "kept while the block is handed out");
        assert!(st.unblock(block, PAGE as u64, Kind::Cpu, "test").is_some());
        assert_eq!(crate::title_memory_released(block as u64, PAGE as u64), 0, "the block's release ended the texture in it");

        let slots = st.slots(&t, 2, false).expect("slots");
        let made = texture_at(slots as u64, &key).expect("placed in the slots").this();
        assert_eq!(texture_at(slots as u64, &key).map(|p| p.this()), Some(made), "kept while the slots are handed out");
        st.unslot(&t, slots, 2, "test");
        assert_eq!(crate::title_memory_released(slots as u64, PAGE as u64), 0, "the emptied small page's slots ended the texture in them");
    }

    #[test]
    fn what_a_release_ends_is_counted_apart_while_lists_hold_packets() {
        const NAME: &str = "pager::tests::released_memory::what_a_release_ends_is_counted_apart_while_lists_hold_packets";
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_PAGER_HELD", NAME, |_| ()) {
            return;
        }
        let key = placed_desc_key(&texture_words());
        let t = title_over();
        let mut st = arena();
        let counted = crate::list::test_counted(|| {
            let empty = st.block(PAGE as u64, Kind::Cpu).expect("a block");
            assert!(st.unblock(empty, PAGE as u64, Kind::Cpu, "test").is_some());
            let block = st.block(PAGE as u64, Kind::Cpu).expect("a block");
            assert!(texture_at(block as u64, &key).is_some());
            assert!(st.unblock(block, PAGE as u64, Kind::Cpu, "test").is_some());
            let slots = st.slots(&t, 2, false).expect("slots");
            assert!(texture_at(slots as u64, &key).is_some());
            st.unslot(&t, slots, 2, "test");
        });
        assert_eq!(counted, [vec![("placed", [2, 0, 0])], vec![("placed", [2, 2, 2])]], "only those with something in them");
    }
}
