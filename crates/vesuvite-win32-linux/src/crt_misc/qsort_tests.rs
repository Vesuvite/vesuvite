use super::*;

/// (key, name): the comparison sees the key alone.
type Row = [u32; 2];

fn rows(keys: impl IntoIterator<Item = u32>) -> Vec<Row> {
    keys.into_iter().zip(0..).map(|(key, name)| [key, name]).collect()
}

fn names(rows: &[Row]) -> Vec<u32> {
    rows.iter().map(|r| r[1]).collect()
}

unsafe extern "win64" fn by_key(a: *const c_void, b: *const c_void) -> i32 {
    // SAFETY: the tests sort `Row`s.
    let (a, b) = unsafe { (*a.cast::<Row>(), *b.cast::<Row>()) };
    a[0].cmp(&b[0]) as i32
}

fn qsort(rows: &mut [Row]) {
    // SAFETY: a table of `Row`s with its own length and width.
    unsafe { win_qsort(rows.as_mut_ptr().cast(), rows.len(), size_of::<Row>(), Some(by_key)) }
}

/// A small generator, so that a failing table can be made again.
fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

#[test]
fn sorts_every_length_and_keeps_every_row() {
    let mut seed = 0x9e37_79b9_7f4a_7c15;
    for len in (0..200).chain([1000, 4096]) {
        for spread in [1, 2, 7, 1 << 30] {
            let before = rows((0..len).map(|_| (noise(&mut seed) % spread) as u32));
            let mut after = before.clone();
            qsort(&mut after);
            assert!(after.is_sorted_by_key(|r| r[0]), "len {len} spread {spread}");
            after.sort_unstable_by_key(|r| r[1]);
            assert_eq!(after, before, "len {len} spread {spread}");
        }
    }
}

/// By hand: the largest of equals is the first one looked at, so each round swaps the first with the last of what is left.
#[test]
fn equal_rows_come_out_in_the_order_of_the_c_library() {
    let mut four = rows([5; 4]);
    qsort(&mut four);
    assert_eq!(names(&four), [1, 2, 3, 0]);
    let mut mixed = rows([2, 1, 2, 1]);
    qsort(&mut mixed);
    assert_eq!(names(&mixed), [1, 3, 2, 0]);
    // Nine equal rows go through the split: nothing is above the pivot, everything beside it is equal, and nothing is left to sort.
    let mut nine = rows([5; 9]);
    qsort(&mut nine);
    assert_eq!(names(&nine), (0..9).collect::<Vec<_>>());
}

/// The comparisons that stopped a run on 24.12.2026: Rust's own sorts end the program on them.
#[test]
fn a_comparison_that_contradicts_itself_ends_with_every_row_in_place_once() {
    let mut seed = 0x2545_f491_4f6c_dd1d;
    for len in (2..80).chain([350, 2000]) {
        for kind in 0..5 {
            let before = rows(0..len);
            let mut after = before.clone();
            let (first, last) = (after.as_ptr() as usize, after.as_ptr() as usize + (after.len() - 1) * size_of::<Row>());
            let mut calls = 0usize;
            // SAFETY: a table of `Row`s with its own length and width.
            unsafe {
                sort(after.as_mut_ptr().cast(), after.len(), size_of::<Row>(), |a, b| {
                    calls += 1;
                    for p in [a as usize, b as usize] {
                        assert!((first..=last).contains(&p) && (p - first).is_multiple_of(size_of::<Row>()), "len {len} kind {kind}: outside of the table");
                    }
                    match kind {
                        0 => 1,
                        1 => -1,
                        2 => 0,
                        3 => noise(&mut seed) as i32 % 2,
                        _ => (noise(&mut seed) % 2) as i32 * 2 - 1,
                    }
                });
            }
            assert!(calls <= after.len() * after.len() * 2 + 16, "len {len} kind {kind}: {calls} calls");
            after.sort_unstable_by_key(|r| r[1]);
            assert_eq!(after, before, "len {len} kind {kind}");
        }
    }
}

#[test]
fn the_context_reaches_the_comparison_and_empty_calls_do_nothing() {
    unsafe extern "win64" fn by_key_times(context: *mut c_void, a: *const c_void, b: *const c_void) -> i32 {
        // SAFETY: the test passes an i32 and sorts `Row`s.
        unsafe { *context.cast::<i32>() * by_key(a, b) }
    }
    let mut table = rows([3, 1, 2]);
    let mut backwards = -1i32;
    // SAFETY: a table of `Row`s with its own length and width; the other calls must not touch their null table.
    unsafe {
        win_qsort_s(table.as_mut_ptr().cast(), 3, size_of::<Row>(), Some(by_key_times), (&raw mut backwards).cast());
        win_qsort(ptr::null_mut(), 3, 8, Some(by_key));
        win_qsort(table.as_mut_ptr().cast(), 3, 0, Some(by_key));
        win_qsort(table.as_mut_ptr().cast(), 3, 8, None);
    }
    assert_eq!(table, [[3, 0], [2, 2], [1, 1]]);
}
