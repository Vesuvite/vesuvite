//! Samples on the simulated card, with each class planted: what the title, the feed or the layer does between a bind and the look.

use vesuvite_gpu_abi::graphics_heap::{FED, GraphicsHeap};
use vesuvite_gpu_abi::view_record::{WORD_SLOT, null};
use vesuvite_gpu_abi::HeapId;

use super::super::live_tests::{Bench, PERSISTENT, TABLE, in_memory, pipeline, structured, want};
use super::*;

const FRONT: BufferId = BufferId::from_parts(9, 1);
const BYTES: usize = 256;

/// A bench whose first pipeline is probed at every bind, and a view of 256 bytes of a title buffer that the card has too.
struct Probed {
    b: Bench,
    probe: &'static Probe,
    p: HostPipeline,
    title: u64,
    copy: Arc<Shadow>,
    record: Words,
}

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_PROBE", &format!("draw::linux::records::probe::tests::{name}"), |_| ())
}

impl Probed {
    fn new() -> Self {
        let mut b = Bench::new();
        let front = GraphicsHeap { memory: HeapId::from_parts(7, 1), buffer: BufferId::from_parts(8, 1), card: FED.at, held: true, front: Some(FRONT), cpu: None };
        *b.backend.graphics_heap.lock().unwrap() = Some(front);
        let setup = Setup { programs: vec!["records_1".into()], every: 0, frame: 1000 };
        let probe: &'static Probe = Box::leak(Box::new(Probe::new(setup, Ring::make().expect("memory"))));
        assert!(PROBE.set(Some(probe)).is_ok());
        watch::on();
        let title = b.buffer(4096, 0x3c);
        let copy = crate::shadow::find(title, 4096).expect("a copy");
        let mut record = b.record(&structured(title, 0, BYTES as u32 / 4));
        let card = copy.gpu(title);
        (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, (card % 16) as u32 * (1 << 20) | 7);
        let p = pipeline(1, vec![want(TABLE, 0, What::Slot)], None);
        let made = Self { b, probe, p, title, copy, record };
        made.uploaded(0x3c);
        made
    }

    /// The card's copy of the view has `fill` in every byte.
    fn uploaded(&self, fill: u8) {
        self.b.backend.on_card(self.copy.buffer, self.copy.offset(self.title) as usize, &[fill; BYTES]);
    }

    fn title_writes(&self, fill: u8) {
        // SAFETY: the test's own title buffer, which stays.
        unsafe { std::ptr::write_bytes(self.title as *mut u8, fill, BYTES) };
    }

    fn bind(&mut self) -> HostList {
        let list = self.b.list();
        let record = self.record;
        self.b.set(TABLE, &[record]);
        // Compute, which the bench binds: the probe asks for the program alone.
        self.b.bind(&list, &self.p);
        list
    }

    /// The list runs and ends, and the probe looks.
    fn run(&self, list: HostList) -> Vec<usize> {
        let copied = self.b.backend.run_copies(list.unnamed());
        drop(list);
        self.probe.settle();
        copied
    }

    fn sampled(&mut self) -> Vec<usize> {
        let list = self.bind();
        self.run(list)
    }

    /// The classes judged so far, but for `same`.
    fn others(&self) -> Vec<(Class, u64)> {
        Class::ALL.into_iter().filter(|&class| class != Class::Same).map(|class| (class, self.probe.counts.of(class))).filter(|one| one.1 != 0).collect()
    }
}

macro_rules! probed {
    ($name:ident, |$t:ident| $body:block) => {
        #[test]
        fn $name() {
            if alone(stringify!($name)) {
                let $t = &mut Probed::new();
                $body
            }
        }
    };
}

probed!(bytes_as_the_bind_saw_them_are_the_same_whatever_the_title_does_later, |t| {
    let list = t.bind();
    let copied = t.b.backend.run_copies(list.unnamed());
    t.title_writes(0x11);
    drop(list);
    t.probe.settle();
    assert_eq!((copied, t.probe.counts.of(Class::Same), t.others()), (vec![BYTES], 1, vec![]));
    assert!(locked(&t.probe.open).is_empty());
});

probed!(newer_bytes_the_title_wrote_after_the_bind_are_told_from_wrong_ones, |t| {
    let list = t.bind();
    t.title_writes(0x11);
    t.uploaded(0x11);
    t.run(list);
    assert_eq!(t.others(), [(Class::TitleWrote, 1)]);
});

probed!(bytes_that_come_after_the_draw_are_late_and_those_that_never_come_are_not, |t| {
    t.uploaded(0);
    t.sampled();
    assert_eq!((t.others(), locked(&t.probe.again).len()), (vec![], 1), "not judged at the first look");
    t.uploaded(0x3c);
    assert_eq!(t.sampled(), [BYTES, BYTES], "the next sample copies the place once more");
    assert_eq!((t.others(), t.probe.counts.of(Class::Same)), (vec![(Class::Late, 1)], 1));

    t.uploaded(0x77);
    t.sampled();
    t.uploaded(0x78);
    t.sampled();
    assert_eq!(t.others(), [(Class::Late, 1), (Class::Never, 1)]);
    assert_eq!(locked(&t.probe.again).len(), 1, "of the last sample");
});

probed!(an_entry_the_card_has_another_record_in_is_rewritten, |t| {
    t.p = pipeline(1, vec![], Some(PERSISTENT));
    in_memory(&mut t.p, 2);
    let record = t.record;
    let table = t.b.table(&[record, null(0)]);
    let version = crate::descriptor::cardrec::versions::for_a_bind(vec![record, null(0)]).expect("room");
    let at = version.card();
    t.b.state.set_table(true, PERSISTENT.into(), table, crate::descriptor::cardrec::TableNote::Version(version));
    let entries = |of: [Words; 2]| of.map(|record| bytes_of(&record)).concat();
    let list = t.b.list();
    t.b.bind(&list, &t.p);
    let (buffer, offset) = crate::fixed::graphics_card_at(at.into()).expect("the room's");
    t.b.backend.on_card(buffer, offset as usize, &entries([record, record]));
    let copied = t.run(list);
    assert_eq!(copied, [32, 32, BYTES]);
    assert_eq!((t.others(), t.probe.counts.of(Class::Same)), (vec![(Class::RecordRewritten, 1)], 2), "the second entry is null for the bind");
});

probed!(a_copy_in_another_place_by_now_is_said_as_that, |t| {
    let list = t.bind();
    t.uploaded(0x55);
    crate::shadow::unregister(t.title as usize, t.title);
    crate::shadow::register(1, t.title, 4096);
    let next = crate::shadow::find(t.title, 4096).expect("another copy");
    assert_ne!(next.gpu(t.title), t.copy.gpu(t.title));
    t.run(list);
    assert_eq!(t.others(), [(Class::CopyReplaced, 1)]);
});

probed!(what_the_card_writes_itself_is_not_held_against_title_memory, |t| {
    let list = t.b.list();
    t.copy.gpu_writes(&list, t.title, 16);
    drop(list);
    t.uploaded(0x99);
    t.sampled();
    assert_eq!(t.others(), [(Class::CardsOwn, 1)]);
});

probed!(memory_the_cpu_cannot_read_is_counted_and_nobody_faults, |t| {
    let page = crate::test_pages::map(0, 4096, crate::test_pages::Access::Write);
    crate::shadow::register(2, page, 4096);
    t.copy = crate::shadow::find(page, 4096).expect("a copy");
    t.title = page;
    let mut record = t.b.record(&structured(page, 0, BYTES as u32 / 4));
    let card = t.copy.gpu(page);
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, (card % 16) as u32 * (1 << 20) | 7);
    t.record = record;
    crate::test_pages::protect(page, 4096, crate::test_pages::Access::None);
    t.sampled();
    assert_eq!(t.others(), [(Class::NoCpuBytes, 1)]);
});

probed!(a_slot_that_shows_other_memory_than_its_record_is_found_at_the_bind, |t| {
    *t.b.backend.final_says.lock().unwrap() = Some(true);
    t.sampled();
    assert_eq!(t.others(), []);
    *t.b.backend.final_says.lock().unwrap() = Some(false);
    t.sampled();
    assert_eq!((t.others(), t.probe.counts.of(Class::Same)), (vec![(Class::WrongDescriptor, 1)], 2), "its record's memory is right");
});

probed!(a_push_word_that_is_not_its_records_is_found, |t| {
    let list = t.bind();
    let mut bound = t.b.state.records.bound[1].take().expect("a bind");
    let plan = t.p.layout.plan();
    let at = usize::from(plan.first.as_ref().unwrap().words[0].at);
    bound.walked.push[at] ^= 1;
    let backend = crate::backend::backend().unwrap();
    t.b.state.probe_with(t.probe, backend, list.unnamed(), &list, &t.p, plan, true, &bound);
    t.run(list);
    assert_eq!(t.others(), [(Class::PushDiffers, 1)]);
});

probed!(a_slot_word_with_another_start_than_its_address_is_found_and_the_right_one_is_not, |t| {
    // From the view's second word on: 4 bytes into its descriptor.
    let mut record = t.b.record(&structured(t.title, 1, 32));
    let card = t.copy.gpu(t.title + 4);
    assert_eq!(card % 16, 4);
    (record[0], record[1], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 4 << START_SHIFT | 7);
    t.record = record;
    t.sampled();
    assert_eq!((t.others(), t.probe.counts.of(Class::Same)), (vec![], 1));
    t.record[WORD_SLOT] = 7;
    t.sampled();
    assert_eq!((t.others(), t.probe.counts.of(Class::Same)), (vec![(Class::WrongStart, 1)], 2));
});

probed!(a_draw_with_a_view_off_16_bytes_is_chosen_whatever_its_program_is, |t| {
    t.p = pipeline(2, vec![want(TABLE, 0, What::Slot)], None);
    let samples = |t: &mut Probed| (0..64).filter(|_| !t.sampled().is_empty()).count();
    assert_eq!(samples(t), 0, "neither a chosen program nor a mesh");
    t.record[WORD_SLOT] = 4 << START_SHIFT | 7;
    let taken = samples(t);
    assert!((4..=32).contains(&taken), "about one in 4: {taken} of 64");
});

probed!(an_address_with_no_buffer_behind_it_is_never_read, |t| {
    t.record[1] += 1;
    assert_eq!(t.sampled(), [0usize; 0]);
    assert_eq!((t.probe.counts.skips(), t.others()), (1, vec![]));
    assert_eq!(std::iter::from_fn(|| t.probe.ring.take()).count(), ring::BYTES / (CELL * CELLS), "its room is free again");
});

probed!(a_copy_ends_where_the_view_or_its_buffer_does, |t| {
    let mut near = t.record;
    // 48 bytes of a view, then one whose record says more than the copy has behind it.
    near[WORD_SIZE] = 48;
    t.record = near;
    assert_eq!(t.sampled(), [48]);
    let last = t.title + 4096 - 64;
    let mut record = t.b.record(&structured(last, 0, 16));
    let card = t.copy.gpu(last);
    (record[0], record[1], record[WORD_SIZE], record[WORD_SLOT]) = (card as u32, (card >> 32) as u32, 4096, 7);
    t.record = record;
    assert_eq!(t.sampled(), [64]);
});

probed!(a_list_that_never_runs_and_a_full_ring_cost_a_sample_and_nothing_else, |t| {
    t.uploaded(0);
    t.sampled();
    let list = t.bind();
    drop(list);
    t.probe.settle();
    assert_eq!((t.probe.counts.drops(), t.others(), locked(&t.probe.again).len()), ([0, 1], vec![], 1), "the second look waits for a list that runs");
    let rooms: Vec<u32> = std::iter::from_fn(|| t.probe.ring.take()).collect();
    assert_eq!(rooms.len(), ring::BYTES / (CELL * CELLS));
    assert_eq!(t.sampled(), [0usize; 0]);
    assert_eq!(t.probe.counts.drops(), [1, 1]);
    rooms.into_iter().for_each(|room| t.probe.ring.give(room));
    assert_eq!(t.sampled().len(), 2);
});

#[test]
fn the_switch_says_what_it_does_not_understand() {
    let setup = |value| Setup::parse(value).map(|setup| setup.map(|s| (s.programs.len(), s.every, s.frame)));
    assert_eq!([setup(""), setup("0")], [Ok(None), Ok(None)]);
    assert_eq!(setup("1"), Ok(Some((6, 16, 50))));
    assert_eq!(setup("1/4@20"), Ok(Some((6, 4, 20))));
    assert_eq!(setup("c89489afd89ee7f0,0bd4d80a/0"), Ok(Some((2, 0, 50))));
    for bad in ["yes", "1/x", "1@", "c89489afd89ee7f0,", "c894"] {
        assert!(setup(bad).unwrap_err().contains(bad), "{bad}");
    }
}

#[test]
fn the_samples_of_a_frame_are_few_and_spread_over_it() {
    let (setup, pace) = (Setup { programs: vec![], every: 16, frame: 50 }, Pace::default());
    let mut taken: Vec<Vec<(u32, bool)>> = Vec::new();
    for frame in 1..=20 {
        // 400 draws of the first programs, 2,000 of the rest, mixed.
        taken.push((0..2400).filter_map(|n| pace.takes(frame, n % 6 != 0, &setup, random()).then_some((n, n % 6 != 0))).collect());
    }
    for (frame, taken) in taken.iter().enumerate().skip(1) {
        assert!((20..=50).contains(&taken.len()), "frame {frame}: {}", taken.len());
    }
    let all: Vec<(u32, bool)> = taken[1..].concat();
    let part = |of: &dyn Fn(&(u32, bool)) -> bool| all.iter().filter(|one| of(one)).count() as f64 / all.len() as f64;
    assert!((0.3..0.7).contains(&part(&|one| one.1)), "both kinds");
    assert!((0.35..0.65).contains(&part(&|one| one.0 < 1200)), "both halves of a frame");
}

#[test]
fn each_look_has_one_class() {
    let look = |table, card: &'static [u8], bind: Option<&'static [u8]>, now: Option<&'static [u8]>, cards_own, replaced| judge::first(&Look { table, card, bind, now, cards_own, replaced });
    let (a, b, c): (&[u8], &[u8], &[u8]) = (&[1; 8], &[2; 8], &[3; 8]);
    assert_eq!(look(false, a, Some(a), Some(b), true, true), Judged::Is(Class::Same), "right bytes are right wherever they are by now");
    assert_eq!(look(true, a, Some(b), None, false, false), Judged::Is(Class::RecordRewritten));
    assert_eq!(look(false, a, Some(b), Some(b), true, true), Judged::Is(Class::CopyReplaced));
    assert_eq!(look(false, a, Some(b), Some(b), true, false), Judged::Is(Class::CardsOwn));
    assert_eq!(look(false, a, None, Some(b), false, false), Judged::Is(Class::NoCpuBytes));
    assert_eq!(look(false, a, Some(b), Some(a), false, false), Judged::Is(Class::TitleWrote));
    assert_eq!(look(false, a, Some(b), Some(c), false, false), Judged::Again);
    assert_eq!([judge::second(b, Some(b), Some(c)), judge::second(c, Some(b), Some(c)), judge::second(a, Some(b), Some(c))], [Class::Late, Class::Late, Class::Never]);
    assert_eq!(judge::first_difference(&[1, 0, 0, 0, 5, 0, 0, 1], &[1, 0, 0, 0, 6, 0, 0, 1]), Some((1, 0x0100_0005, 0x0100_0006)));
    assert_eq!(judge::first_difference(a, a), None);
}
