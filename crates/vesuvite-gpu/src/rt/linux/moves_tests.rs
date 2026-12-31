//! Which of the title's builds, copies and frees change what a list's packets find, and that lists run ahead of those alone.

use super::*;
use crate::test_child::WaitingList;

#[path = "check_tests.rs"]
mod check;

const AT: u64 = 0x6_7100_0000;

fn structure(top: bool, gpu: u64, cap: u64, range: Option<(u64, u64)>) -> Arc<Structure> {
    let backing = OwnedBuffer::new(BufferId::from_parts(gpu as u32, 1));
    Arc::new(Structure {
        owned: Arc::new(AccelOwned { handle: AccelStructHandle::from_parts(gpu as u32, 1), backing, _lease: None, memory: Default::default() }),
        gpu,
        top,
        flags: 0,
        size: cap,
        cap,
        range: range.map(|(at, len)| Arc::new(Range { at, len })),
        post: None,
        compacted: AtomicU64::new(0),
        holds: Vec::new(),
        blas_sigs: None,
        made_from: None,
        recipe: None,
        life: Default::default(),
    })
}

fn stand(at: u64, s: &Arc<Structure>) {
    MAP.lock().unwrap().insert(at, s.clone());
}

fn build(dest: u64, top: bool, count: u32) -> BatchEntry {
    BatchEntry::Build { dest, h: Header { top, flags: 0, count, descs: 0 }, source: 0, posts: Vec::new() }
}

/// A compacted size as the card has written it.
pub(crate) struct PostedSize(Arc<PostBuild>);

impl PostedSize {
    pub(crate) fn new(size: u64) -> Self {
        Self(Arc::new(PostBuild { buf: BufferId::from_parts(0xFFFE, 1), data: Box::leak(Box::new(size)) }))
    }

    /// The title's build of a bottom level that may be compacted and asks for its size at `at`, as [`record_batched`] places it and takes the card's answer; its size is this one.
    pub(crate) fn build(&self, at: u64) {
        let dest = AT + 0x20_0000;
        let raw = [BatchEntry::Build { dest, h: Header { top: false, flags: ALLOW_COMPACTION, count: 1, descs: 0 }, source: 0, posts: vec![at] }];
        let planned = Plan::builds(&raw, false, false, |_| None).go_ahead();
        let made = structure(false, 0x700, 4096, None);
        let job = PendingBuild {
            dest,
            top: false,
            count: 1,
            flags: ALLOW_COMPACTION,
            handle: made.owned.handle,
            src_handle: None,
            inputs: AccelStructInputs::BottomLevel { geometries: Vec::new() },
            scratch_va: 0,
            post: Some((self.0.clone(), 0)),
            posts: vec![at],
            structure: made,
        };
        let mut accepted = vesuvite_gpu_abi::Accepted::none(1);
        accepted.accept(0);
        apply_run_outcomes(&[job], &accepted, &[], &mut batch::Ended::default(), &mut Vec::new(), |_| ());
        planned.recorded();
    }

    /// Where the card wrote it.
    pub(crate) fn address(&self) -> usize {
        self.0.data as usize
    }

    /// How many others hold it.
    pub(crate) fn holders(&self) -> usize {
        Arc::strong_count(&self.0) - 1
    }
}

/// The answers that `plan` changes, by reason: the first address of each.
fn why(plan: &Plan) -> Vec<(&'static str, u64)> {
    REASONS.iter().zip(plan.why).filter_map(|(&reason, at)| at.map(|at| (reason, at))).collect()
}

/// Whether a batch changes an answer, when a top level of `n` instances takes 256 bytes and 64 more for each.
fn moves(raw: &[BatchEntry]) -> bool {
    Plan::builds(raw, false, true, |h| Some(256 + 64 * u64::from(h.count))).moves()
}

#[test]
fn a_batch_moves_what_packets_find_when_a_top_level_appears_moves_or_goes() {
    let (top, bottom, empty) = (AT, AT + 0x1000, AT + 0x2000);
    stand(top, &structure(true, 0x100, 1024, Some((0x40, 32))));
    stand(bottom, &structure(false, 0x200, 1024, None));

    assert!(!moves(&[build(top, true, 8)]), "in place, its instances' positions too");
    assert!(moves(&[build(top, true, 9)]), "the bytes fit, its positions' range does not");
    assert!(moves(&[build(top, true, 0)]), "it keeps no positions");
    assert!(moves(&[build(top, true, 100)]), "too large for where it stands");
    assert!(moves(&[build(empty, true, 1)]), "one appears");
    assert!(moves(&[build(top, false, 1)]), "a bottom level takes its place");
    assert!(moves(&[BatchEntry::Refuse { dest: top, reason: Reason::HeaderRefused, top: true }]), "it goes");
    assert!(Plan::builds(&[build(top, true, 8)], false, true, |_| None).moves(), "a build the host refuses ends it");
    assert!(Plan::builds(&[build(top, true, 8)], true, true, |_| Some(256)).moves(), "a rehydrate takes a home");
    assert!(!moves(&[build(bottom, false, 1), build(empty, false, 1), build(top, true, 8)]), "packets look up no bottom level");
    assert!(moves(&[build(bottom, true, 1)]));

    let size = PostedSize::new(1);
    POST_MAP.insert(&[AT as usize + 0x3000], &(size.0.clone(), 0));
    let posting = |at| BatchEntry::Build { dest: bottom, h: Header { top: false, flags: ALLOW_COMPACTION, count: 1, descs: 0 }, source: 0, posts: vec![at] };
    assert!(!moves(&[posting(AT + 0x3000), posting(AT + 0x3008)]), "each packet finds the compacted size of its call");
    let all = [posting(AT + 0x3000), build(empty, true, 1), build(top, true, 100), build(empty + 0x100, true, 1)];
    assert_eq!(why(&Plan::builds(&all, false, true, |h| Some(256 + 64 * u64::from(h.count)))), [("top_appears", empty), ("top_moves", top)]);
    assert_eq!(why(&Plan::builds(&[build(top, false, 1)], false, true, |_| Some(256))), [("top_goes", top)]);
    assert_eq!([top_in(AT, 0x4000), top_in(AT + 0x1000, 0x3000)], [Some(top), None], "neither a bottom level nor a size is asked for as the memory's");
    POST_MAP.remove(AT as usize + 0x3000..AT as usize + 0x3001);

    for at in [top, bottom] {
        MAP.lock().unwrap().remove(&at);
    }
}

#[test]
fn a_copy_moves_what_packets_find_unless_a_top_level_fits_where_one_stands() {
    let small = structure(true, 0x300, 512, Some((0x80, 16)));
    let (standing, tight) = (structure(true, 0x310, 1024, Some((0x90, 64))), structure(true, 0x320, 1024, Some((0xA0, 8))));
    let bottom = structure(false, 0x330, 1024, None);
    let dest = AT + 0x10_0000;
    let moves = |source: Option<&Structure>, standing: Option<&Arc<Structure>>, need| Plan::copy(dest, source, standing, need, true).moves();
    assert!(!moves(Some(&small), Some(&standing), 512));
    assert!(moves(Some(&small), Some(&standing), 2048));
    assert!(moves(Some(&small), Some(&tight), 512), "its positions take a new range");
    assert!(moves(Some(&small), None, 512));
    assert!(moves(Some(&small), Some(&bottom), 512));
    assert!(moves(None, Some(&standing), 0), "a copy of nothing ends what stands there");
    assert!(!moves(None, Some(&bottom), 0) && !moves(Some(&bottom), None, 512) && !moves(Some(&bottom), Some(&bottom), 512));
    assert!(moves(Some(&bottom), Some(&standing), 512));
}

/// With another thread's list holding packets, in a process of its own: no other test's list may run here.
#[test]
fn lists_with_packets_run_ahead_of_a_build_that_moves_and_of_no_other() {
    const NAME: &str = "rt::linux::moves::tests::lists_with_packets_run_ahead_of_a_build_that_moves_and_of_no_other";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RAY_MOVES", NAME, |_| ()) {
        return;
    }
    let need = |h: &Header| Some(256 + 64 * u64::from(h.count));
    let standing = structure(true, 0x100, 1024, None);
    stand(AT, &standing);
    stand(AT + 0x1000, &structure(false, 0x200, 1024, None));
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let go = |raw: &[BatchEntry]| Plan::builds(raw, false, false, need).go_ahead();

    let planned = go(&[build(AT, true, 8), build(AT + 0x2000, false, 1)]);
    assert!(list.waits(), "a build in place runs no list");
    planned.recorded();
    assert_eq!(take_moves(), Moves { in_place: 1, ..Moves::default() });

    // The pager's release waits for nobody; the title's own free does.
    released(AT as usize + 0x1000, 0x100);
    assert_eq!(take_moves(), Moves { bottoms: 1, ..Moves::default() });
    released(AT as usize, 0x100);
    assert!(list.waits());
    assert_eq!(take_moves(), Moves { released: 1, released_while_held: 1, ..Moves::default() });
    before_free(AT, 0x100);
    assert!(list.waits(), "nothing is there any more");

    go(&[build(AT, true, 8)]).recorded();
    assert!(!list.waits(), "a top level appears");
    stand(AT, &standing);
    list.records();
    before_free(AT, 0x100);
    assert!(!list.waits());
    let counted = take_moves();
    assert_eq!(counted, Moves { moved: 2, why: [0, 1, 0, 0, 1], ..Moves::default() });
    assert_eq!(counted.why_text(|n| n as f64 / 2.0), "sizes_full=0.00,top_appears=0.50,top_moves=0.00,top_goes=0.00,frees_top=0.50");

    let planned = go(&[build(AT, true, 8)]);
    drop(gone(AT));
    planned.recorded();
    assert_eq!(take_moves(), Moves { in_place: 1, unforeseen: 1, ..Moves::default() });
}

/// As above, alone in its process.
#[test]
fn builds_that_ask_for_sizes_run_waiting_lists_only_when_too_many_are_kept() {
    const NAME: &str = "rt::linux::moves::tests::builds_that_ask_for_sizes_run_waiting_lists_only_when_too_many_are_kept";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RAY_SIZES", NAME, |_| ()) {
        return;
    }
    let list = WaitingList::new();
    let size = PostedSize::new(1);
    let mut builds = 0;
    loop {
        size.build(AT);
        builds += 1;
        if !list.waits() {
            break;
        }
        if builds == 2 {
            before_free(AT, 0x100);
            released(AT as usize, 0x100);
            assert!(list.waits(), "a free of the memory it is read at waits for nobody");
        }
        assert!(builds < 10_000, "an open list the title leaves alone keeps every size");
    }
    let counted = take_moves();
    assert_eq!((counted.moved, counted.why, counted.released), (1, [1, 0, 0, 0, 0], 0));
    let Counts { changes, while_held, kept, most, .. } = counted.sizes;
    assert_eq!((changes, while_held, kept), (builds + 1, builds, 0));
    assert_eq!(most, while_held);
    assert_eq!(size.holders(), 1, "only where it stands");
}
