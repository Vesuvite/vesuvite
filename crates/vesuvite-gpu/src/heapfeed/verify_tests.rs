use super::*;
use crate::watch::PAGE;

type Answer = Option<(u64, Vec<(usize, u64)>)>;

fn answer(now: u64, pages: &[(usize, u64)]) -> impl FnMut(usize, usize) -> Answer + '_ {
    move |from, to| Some((now, pages.iter().copied().filter(|&(p, _)| p >= from / PAGE && p < to.div_ceil(PAGE)).collect()))
}

fn verify(pages: usize) -> Verify {
    let mut v = Verify::new();
    v.baseline(0, pages * PAGE, answer(10, &[(1, 4), (2, 9)]));
    v
}

#[test]
fn the_baseline_counts_nothing_written_before_it() {
    let mut v = verify(8);
    assert_eq!(v.watched_bytes(), (8 * PAGE) as u64);
    assert_eq!(v.scan(1, answer(10, &[(1, 4), (2, 9)])), [0, 0, 0, 0]);
    assert!(v.missed(1 + MISS_FLIPS).is_empty());
}

#[test]
fn a_written_page_an_announcement_covered_is_no_miss() {
    let mut v = verify(8);
    v.announced(3 * PAGE + 16, 3 * PAGE + 32);
    assert_eq!(v.scan(1, answer(11, &[(3, 11)])), [1, 1, 0, 0]);
    assert!(v.missed(1 + MISS_FLIPS).is_empty());
}

#[test]
fn a_written_page_no_announcement_covers_is_a_miss_after_miss_flips_and_never_uploaded() {
    let mut v = verify(8);
    assert_eq!(v.scan(1, answer(11, &[(5, 11)])), [1, 0, 1, 0]);
    assert!(v.missed(MISS_FLIPS).is_empty());
    assert_eq!(v.missed(1 + MISS_FLIPS), [5]);
    assert!(v.pending.is_empty());
}

#[test]
fn an_announcement_after_the_scan_settles_the_pending_page() {
    let mut v = verify(8);
    v.scan(1, answer(11, &[(5, 11), (6, 11)]));
    assert_eq!(v.announced(5 * PAGE, 5 * PAGE + 8), 1);
    assert_eq!(v.missed(1 + MISS_FLIPS), [6]);
}

#[test]
fn announcements_count_for_one_scan_only() {
    let mut v = verify(8);
    v.announced(4 * PAGE, 5 * PAGE);
    assert_eq!(v.scan(1, answer(11, &[(4, 11)])), [1, 1, 0, 0]);
    assert_eq!(v.scan(2, answer(12, &[(4, 12)])), [1, 0, 1, 0]);
}

#[test]
fn a_page_is_counted_once_even_when_another_asking_noted_it_later() {
    let mut v = verify(8);
    v.announced(2 * PAGE, 3 * PAGE);
    assert_eq!(v.scan(1, answer(11, &[(2, 15)])), [1, 1, 0, 0]);
    assert_eq!(v.scan(2, answer(12, &[(2, 15)])), [0, 0, 0, 0]);
}

#[test]
fn a_run_the_watch_stops_answering_is_counted_unanswered() {
    let mut v = verify(4);
    assert_eq!(v.scan(1, |_, _| None), [0, 0, 0, (4 * PAGE) as u64]);
}

#[test]
fn watched_runs_halve_a_range_across_a_border_down_to_what_answers() {
    let border = 4 * PAGE;
    let mut asks = 0;
    let mut ask = |a: usize, b: usize| {
        asks += 1;
        (a >= border || b <= border).then_some(7)
    };
    let mut out = Vec::new();
    watched_runs(0, 8 * PAGE, &mut ask, &mut out);
    assert_eq!(out, [(0, border, 7), (border, 8 * PAGE, 7)]);
    assert_eq!(asks, 3);
    let mut none = Vec::new();
    watched_runs(0, 2 * PAGE, &mut |_, _| None, &mut none);
    assert!(none.is_empty());
}

#[test]
fn written_after_keeps_only_askings_past_the_mark() {
    let pages = [(1, 3), (2, 5), (3, 6)];
    assert_eq!(written_after(&pages, 5).collect::<Vec<_>>(), [3]);
}

#[test]
fn verify_on_defaults_off_and_skips_reconciliation_scan() {
    assert!(!verify_enabled(false, false));
    assert!(verify_enabled(true, false));
    assert!(verify_enabled(false, true));
    assert!(verify_enabled(true, true));
    if verify_on() {
        return;
    }
    let scans_before = VERIFIED[verified::SCANS].load(Ordering::Relaxed);
    let ranges_before = RECONCILED_RANGES.load(Ordering::Relaxed);
    let bytes_before = RECONCILED_BYTES.load(Ordering::Relaxed);
    {
        let mut f = checks();
        f.verify.baseline(0, 4 * PAGE, answer(10, &[]));
        f.verify.announced(0, 64);
    }
    verify_flip(1);
    {
        let mut f = checks();
        assert!(!f.verify.announced.is_empty(), "disabled verify_flip must not scan or drain announcements");
        assert!(!f.verify.announced_bytes.is_empty());
        f.verify = Verify::new();
    }
    assert_eq!(VERIFIED[verified::SCANS].load(Ordering::Relaxed), scans_before);
    assert_eq!(RECONCILED_RANGES.load(Ordering::Relaxed), ranges_before);
    assert_eq!(RECONCILED_BYTES.load(Ordering::Relaxed), bytes_before);
}

#[test]
fn f33_uncovered_64k_pages_and_partial_page_tail_reconcile_to_zero_diffs() {
    assert!(verify_enabled(true, false) && verify_enabled(false, true));
    let heap_len = 8 * PAGE;
    let mut title = vec![0u8; heap_len];
    let mut model = vec![0u8; heap_len];
    let heap_start = 0usize;
    let heap_end = heap_len;
    let transient = (6 * PAGE, 7 * PAGE);
    let cards_own = (7 * PAGE, 8 * PAGE);
    let skip = merge_ranges(vec![transient, cards_own]);
    let mut v = Verify::new();
    v.baseline(heap_start, heap_end, answer(10, &[]));
    title[0..0x30].fill(0x11);
    model[0..0x30].copy_from_slice(&title[0..0x30]);
    v.announced(0, 0x30);
    for off in (0x30..PAGE).step_by(0x30) {
        title[off] = ((off / 0x30) & 0xff) as u8;
    }
    title[PAGE..4 * PAGE].fill(0x5c);
    title[4 * PAGE..5 * PAGE].fill(0x7a);
    model[4 * PAGE..5 * PAGE].copy_from_slice(&title[4 * PAGE..5 * PAGE]);
    v.announced(4 * PAGE, 5 * PAGE);
    title[transient.0..transient.1].fill(0xaa);
    title[cards_own.0..cards_own.1].fill(0xbb);
    let dirty = [(0, 11), (1, 11), (2, 11), (3, 11), (4, 11), (6, 11), (7, 11)];
    let (_, gaps) = v.scan_with_gaps(1, answer(11, &dirty), heap_start, heap_end, &skip);
    assert_eq!(gaps, vec![(0x30, 4 * PAGE)], "partial tail and 3 uncovered pages coalesce; full page 4 and skip ranges omitted");
    for (a, b) in gaps {
        model[a..b].copy_from_slice(&title[a..b]);
        v.settle_pages(a / PAGE, b.div_ceil(PAGE));
    }
    v.announced(transient.0, transient.1);
    let mut diffs = 0usize;
    for (a, b) in outside(heap_start, heap_end, &skip) {
        diffs += title[a..b].iter().zip(&model[a..b]).filter(|(x, y)| x != y).count();
    }
    assert_eq!(diffs, 0, "0 byte diffs after flip reconciliation");
    let missed: Vec<usize> = v.missed(1 + MISS_FLIPS).into_iter().filter(|&p| p * PAGE < cards_own.0).collect();
    assert!(missed.is_empty(), "0 uncovered non-own pages");
}

#[test]
fn f33_reconcile_settle_does_not_mask_next_flip_writes() {
    let mut v = Verify::new();
    v.baseline(0, 4 * PAGE, answer(10, &[]));
    let (_, gaps1) = v.scan_with_gaps(1, answer(11, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps1, vec![(2 * PAGE, 3 * PAGE)]);
    assert_eq!(v.settle_pages(2, 3), 1);
    let (_, gaps2) = v.scan_with_gaps(2, answer(12, &[(2, 12)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps2, vec![(2 * PAGE, 3 * PAGE)], "new unannounced write on next flip is still caught");
}

#[test]
fn failed_gap_upload_is_retained_for_retry_after_watch_mark_advances() {
    let mut v = Verify::new();
    v.baseline(0, 4 * PAGE, answer(10, &[]));
    let (counts1, gaps1) = v.scan_with_gaps(1, answer(11, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(counts1, [1, 0, 1, 0]);
    assert_eq!(gaps1, vec![(2 * PAGE, 3 * PAGE)]);
    assert_eq!(v.finish_reconcile(&[], &gaps1), 0);
    assert_eq!(v.pending.get(&2), Some(&1));
    assert_eq!(v.retry_gaps, vec![(2 * PAGE, 3 * PAGE)]);
    let (counts2, gaps2) = v.scan_with_gaps(2, answer(12, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(counts2, [0, 0, 0, 0]);
    assert_eq!(gaps2, vec![(2 * PAGE, 3 * PAGE)]);
    assert_eq!(v.pending.get(&2), Some(&1));
    assert_eq!(v.finish_reconcile(&gaps2, &[]), 1);
    assert!(v.retry_gaps.is_empty());
    assert!(v.pending.is_empty());
    assert!(v.missed(1 + MISS_FLIPS).is_empty());
    let (_, gaps3) = v.scan_with_gaps(3, answer(13, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert!(gaps3.is_empty());
}

#[test]
fn page_with_multiple_uncovered_intervals_settles_only_after_all_succeed() {
    let mut v = Verify::new();
    v.baseline(0, 4 * PAGE, answer(10, &[]));
    v.announced(PAGE + 0x100, PAGE + 0x200);
    let g1 = (PAGE, PAGE + 0x100);
    let g2 = (PAGE + 0x200, 2 * PAGE);
    let (_, gaps1) = v.scan_with_gaps(1, answer(11, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps1, vec![g1, g2]);
    assert_eq!(v.finish_reconcile(&[g1], &[g2]), 0);
    assert_eq!(v.pending.get(&1), Some(&1));
    assert_eq!(v.retry_gaps, vec![g2]);
    let (_, gaps2) = v.scan_with_gaps(2, answer(12, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps2, vec![g2]);
    assert_eq!(v.finish_reconcile(&[g2], &[]), 1);
    assert!(!v.pending.contains_key(&1));
    assert!(v.retry_gaps.is_empty());
    assert!(v.missed(1 + MISS_FLIPS).is_empty());
}

#[test]
fn later_announcement_trims_retry_gaps_and_settles_only_when_page_fully_covered() {
    let mut v = Verify::new();
    v.baseline(0, 4 * PAGE, answer(10, &[]));
    let (_, gaps1) = v.scan_with_gaps(1, answer(11, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps1, vec![(PAGE, 2 * PAGE)]);
    assert_eq!(v.finish_reconcile(&[], &gaps1), 0);
    assert!(v.pending.contains_key(&1));
    assert_eq!(v.announced(PAGE, PAGE + 0x400), 0);
    assert!(v.pending.contains_key(&1));
    assert_eq!(v.retry_gaps, vec![(PAGE + 0x400, 2 * PAGE)]);
    assert_eq!(v.announced(PAGE + 0x800, PAGE + 0xc00), 0);
    assert!(v.pending.contains_key(&1));
    assert_eq!(v.retry_gaps, vec![(PAGE + 0x400, PAGE + 0x800), (PAGE + 0xc00, 2 * PAGE)]);
    assert_eq!(v.announced(PAGE + 0x400, PAGE + 0x800), 0);
    assert!(v.pending.contains_key(&1));
    assert_eq!(v.retry_gaps, vec![(PAGE + 0xc00, 2 * PAGE)]);
    assert_eq!(v.announced(PAGE + 0xc00, 2 * PAGE), 1);
    assert!(v.retry_gaps.is_empty());
    assert!(!v.pending.contains_key(&1));
    let (_, gaps2) = v.scan_with_gaps(2, answer(12, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert!(gaps2.is_empty());
}

#[test]
fn temporarily_skipped_retry_gap_is_preserved_for_next_flip() {
    let mut v = Verify::new();
    v.baseline(0, 4 * PAGE, answer(10, &[]));
    let gap = (2 * PAGE, 3 * PAGE);
    let (_, gaps1) = v.scan_with_gaps(1, answer(11, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps1, vec![gap]);
    assert_eq!(v.finish_reconcile(&[], &[gap]), 0);
    assert_eq!(v.retry_gaps, vec![gap]);
    assert_eq!(v.pending.get(&2), Some(&1));

    let (_, gaps2) = v.scan_with_gaps(2, answer(12, &[(2, 11)]), 0, 4 * PAGE, &[gap]);
    assert!(gaps2.is_empty());
    assert_eq!(v.retry_gaps, vec![gap]);
    assert_eq!(v.pending.get(&2), Some(&1));
    assert_eq!(v.finish_reconcile(&[], &[]), 0);
    assert_eq!(v.retry_gaps, vec![gap]);
    assert_eq!(v.pending.get(&2), Some(&1));

    let (_, gaps3) = v.scan_with_gaps(3, answer(13, &[(2, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(gaps3, vec![gap]);
    assert!(v.retry_gaps.is_empty());
    assert_eq!(v.finish_reconcile(&[gap], &[]), 1);
    assert!(v.retry_gaps.is_empty());
    assert!(v.pending.is_empty());

    let mut partial = Verify::new();
    partial.baseline(0, 4 * PAGE, answer(10, &[]));
    let full = (PAGE, 2 * PAGE);
    let first_half = (PAGE, PAGE + 0x800);
    let second_half = (PAGE + 0x800, 2 * PAGE);
    let (_, pg1) = partial.scan_with_gaps(1, answer(11, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(pg1, vec![full]);
    assert_eq!(partial.finish_reconcile(&[], &[full]), 0);
    let (_, pg2) = partial.scan_with_gaps(2, answer(12, &[(1, 11)]), 0, 4 * PAGE, &[second_half]);
    assert_eq!(pg2, vec![first_half]);
    assert_eq!(partial.retry_gaps, vec![second_half]);
    assert_eq!(partial.finish_reconcile(&[first_half], &[]), 0);
    assert_eq!(partial.pending.get(&1), Some(&1));
    assert_eq!(partial.retry_gaps, vec![second_half]);
    let (_, pg3) = partial.scan_with_gaps(3, answer(13, &[(1, 11)]), 0, 4 * PAGE, &[]);
    assert_eq!(pg3, vec![second_half]);
    assert_eq!(partial.finish_reconcile(&[second_half], &[]), 1);
    assert!(partial.retry_gaps.is_empty());
    assert!(partial.pending.is_empty());
}

#[test]
fn held_answers_only_within_and_once_set() {
    let fed: OnceLock<Arc<u32>> = OnceLock::new();
    assert!(held(true, &fed).is_none());
    assert!(held(false, &fed).is_none());
    let one = Arc::new(1);
    fed.set(one.clone()).unwrap();
    assert!(held(true, &fed).is_some_and(|got| Arc::ptr_eq(&got, &one)));
    assert!(held(false, &fed).is_none());
}
