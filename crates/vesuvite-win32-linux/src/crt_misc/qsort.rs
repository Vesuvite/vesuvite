//! `qsort` and `qsort_s` with the steps of Microsoft's C library: a quicksort around the median of the first, middle and last element, and a selection sort for parts of up to eight.
//!
//! The title sees which steps they are. Elements that compare as equal come out in an order of the method's own, and a comparison that contradicts itself (NaN, or data that changes meanwhile) still ends, with every element in the table once. Rust's own sorts stop the program on such a comparison: the title's call at `+0x51d118a` did that to a run on 24.12.2026.

use std::ffi::c_void;
use std::ptr;

/// Parts of at most this many elements are sorted by selection.
const SMALL_PART: usize = 8;

/// The table under the sort, by element index.
struct Table<F> {
    base: *mut u8,
    width: usize,
    compare: F,
}

impl<F: FnMut(*const c_void, *const c_void) -> i32> Table<F> {
    fn at(&self, i: usize) -> *mut u8 {
        // SAFETY: `sort` only asks for elements of the table that its caller vouches for.
        unsafe { self.base.add(i * self.width) }
    }

    fn compare(&mut self, a: usize, b: usize) -> i32 {
        let (a, b) = (self.at(a), self.at(b));
        (self.compare)(a.cast(), b.cast())
    }

    fn swap(&mut self, a: usize, b: usize) {
        if a != b {
            // SAFETY: two different elements of the table.
            unsafe { ptr::swap_nonoverlapping(self.at(a), self.at(b), self.width) };
        }
    }

    /// Puts the largest element of `lo..=hi` last, then goes on with one element less.
    fn select(&mut self, lo: usize, mut hi: usize) {
        while hi > lo {
            let mut largest = lo;
            for i in lo + 1..=hi {
                if self.compare(i, largest) > 0 {
                    largest = i;
                }
            }
            self.swap(largest, hi);
            hi -= 1;
        }
    }

    /// Splits `lo..=hi` around a pivot. What comes back still has to be sorted: `lo..=.0` and `.1..=hi`.
    fn split(&mut self, lo: usize, hi: usize) -> (usize, usize) {
        let mut pivot = lo + (hi - lo + 1) / 2;
        for (a, b) in [(lo, pivot), (lo, hi), (pivot, hi)] {
            if self.compare(a, b) > 0 {
                self.swap(a, b);
            }
        }
        // `up` ends at `hi + 1` at the most and `down` at `lo` at the least, whatever the comparison says.
        let (mut up, mut down) = (lo, hi);
        loop {
            if pivot > up {
                loop {
                    up += 1;
                    if up >= pivot || self.compare(up, pivot) > 0 {
                        break;
                    }
                }
            }
            if pivot <= up {
                loop {
                    up += 1;
                    if up > hi || self.compare(up, pivot) > 0 {
                        break;
                    }
                }
            }
            loop {
                down -= 1;
                if down <= pivot || self.compare(down, pivot) <= 0 {
                    break;
                }
            }
            if down < up {
                break;
            }
            self.swap(up, down);
            if pivot == down {
                pivot = up;
            }
        }
        // Elements equal to the pivot are in their place already.
        down += 1;
        if pivot < down {
            loop {
                down -= 1;
                if down <= pivot || self.compare(down, pivot) != 0 {
                    break;
                }
            }
        }
        if pivot >= down {
            loop {
                down -= 1;
                if down <= lo || self.compare(down, pivot) != 0 {
                    break;
                }
            }
        }
        (down, up)
    }

    fn sort(&mut self, num: usize) {
        let mut waiting = Vec::new();
        let mut part = Some((0, num - 1));
        while let Some((lo, hi)) = part {
            if hi - lo < SMALL_PART {
                self.select(lo, hi);
                part = waiting.pop();
                continue;
            }
            let (left_end, right_start) = self.split(lo, hi);
            let left = (lo < left_end).then_some((lo, left_end));
            let right = (right_start < hi).then_some((right_start, hi));
            // The larger part waits, so at most log2(num) of them do.
            let left_is_larger = left_end as isize - lo as isize >= hi as isize - right_start as isize;
            let (larger, smaller) = if left_is_larger { (left, right) } else { (right, left) };
            waiting.extend(larger);
            part = smaller.or_else(|| waiting.pop());
        }
    }
}

/// # Safety
/// `base` holds `num` elements of `width` bytes that nobody else uses meanwhile, and `compare` may be called with any two of them.
unsafe fn sort(base: *mut c_void, num: usize, width: usize, compare: impl FnMut(*const c_void, *const c_void) -> i32) {
    if !base.is_null() && num > 1 && width > 0 {
        Table { base: base.cast(), width, compare }.sort(num);
    }
}

pub(super) unsafe extern "win64" fn win_qsort(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*const c_void, *const c_void) -> i32>,
) {
    let Some(compare) = compare else { return };
    // SAFETY: the title's own table and comparison.
    unsafe { sort(base, num, width, |a, b| compare(a, b)) }
}

pub(super) unsafe extern "win64" fn win_qsort_s(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32>,
    context: *mut c_void,
) {
    let Some(compare) = compare else { return };
    // SAFETY: the title's own table, comparison and context.
    unsafe { sort(base, num, width, |a, b| compare(context, a, b)) }
}

#[cfg(test)]
#[path = "qsort_tests.rs"]
mod qsort_tests;
