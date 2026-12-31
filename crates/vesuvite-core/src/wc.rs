//! Copies to and from card memory the CPU has mapped (write-combined): streaming stores and loads of 32 bytes. What the C library picks for a large copy, `rep movsb`, takes 170 times as long there, and an ordinary load 527 ns.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

const VECTOR: usize = 32;

/// The one window such memory lies in, and the reads and bytes counted there since the start.
static WINDOW: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Sets the window of the title's addresses that are mapped card memory.
pub fn window(at: usize, len: usize) {
    WINDOW[1].store(at + len, Relaxed);
    WINDOW[0].store(at, Release);
}

/// Whether `at` lies in the window.
#[inline]
pub fn holds(at: usize) -> bool {
    let from = WINDOW[0].load(Acquire);
    from != 0 && from <= at && at < WINDOW[1].load(Relaxed)
}

/// Reads by the CPU counted in the window since the start, and their bytes.
pub fn reads() -> [u64; 2] {
    READS.each_ref().map(|c| c.load(Relaxed))
}

/// Counts a read of `len` bytes of the window.
pub fn count_read(len: usize) {
    READS[0].fetch_add(1, Relaxed);
    READS[1].fetch_add(len as u64, Relaxed);
}

/// Copies as `memmove` does for ranges apart, by streaming stores where `to` lies in the window and by streaming loads (counted) where `from` does.
///
/// # Safety
/// `len` bytes are readable at `from` and writable at `to`, and the two do not overlap.
pub unsafe fn copy(to: *mut u8, from: *const u8, len: usize) {
    // SAFETY: by the contract.
    unsafe {
        if holds(from as usize) {
            count_read(len);
            load(to, from, len);
        } else if holds(to as usize) {
            store(to, from, len);
        } else {
            std::ptr::copy_nonoverlapping(from, to, len);
        }
    }
}

fn avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// Streaming stores of `len` bytes to `to`, then a store fence.
///
/// # Safety
/// As [`copy`].
pub unsafe fn store(to: *mut u8, from: *const u8, len: usize) {
    // SAFETY: by the contract; the processor has AVX2 where it is used.
    unsafe {
        let head = to.align_offset(VECTOR).min(len);
        if !avx2() || len < head + VECTOR {
            std::ptr::copy_nonoverlapping(from, to, len);
        } else {
            std::ptr::copy_nonoverlapping(from, to, head);
            let body = (len - head) / VECTOR * VECTOR;
            store_vectors(to.add(head), from.add(head), body);
            std::ptr::copy_nonoverlapping(from.add(head + body), to.add(head + body), len - head - body);
        }
        fence();
    }
}

/// # Safety
/// As [`copy`]; `to` on 32 bytes, `len` a multiple of 32, and the processor has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn store_vectors(to: *mut u8, from: *const u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};
    for at in (0..len).step_by(VECTOR) {
        // SAFETY: by the contract.
        unsafe { _mm256_stream_si256(to.add(at).cast::<__m256i>(), _mm256_loadu_si256(from.add(at).cast::<__m256i>())) };
    }
}

/// Fills `len` bytes at `to` with `byte` by streaming stores, then a store fence.
///
/// # Safety
/// `len` bytes are writable at `to`.
pub unsafe fn fill(to: *mut u8, byte: u8, len: usize) {
    // SAFETY: by the contract; the processor has AVX2 where it is used.
    unsafe {
        let head = to.align_offset(VECTOR).min(len);
        if !avx2() || len < head + VECTOR {
            std::ptr::write_bytes(to, byte, len);
        } else {
            std::ptr::write_bytes(to, byte, head);
            let body = (len - head) / VECTOR * VECTOR;
            fill_vectors(to.add(head), byte, body);
            std::ptr::write_bytes(to.add(head + body), byte, len - head - body);
        }
        fence();
    }
}

/// # Safety
/// As [`fill`]; `to` on 32 bytes, `len` a multiple of 32, and the processor has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn fill_vectors(to: *mut u8, byte: u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_set1_epi8, _mm256_stream_si256};
    let of = _mm256_set1_epi8(byte as i8);
    for at in (0..len).step_by(VECTOR) {
        // SAFETY: by the contract.
        unsafe { _mm256_stream_si256(to.add(at).cast::<__m256i>(), of) };
    }
}

/// Streaming loads of `len` bytes at `from`. It reads whole vectors on 32 bytes, so up to 31 bytes on either side, on the same pages.
///
/// # Safety
/// As [`copy`].
pub unsafe fn load(to: *mut u8, from: *const u8, len: usize) {
    // SAFETY: by the contract; the processor has AVX2 where it is used.
    unsafe {
        if avx2() {
            load_vectors(to, from, len);
        } else {
            std::ptr::copy_nonoverlapping(from, to, len);
        }
    }
}

/// # Safety
/// As [`load`], and the processor has AVX2.
#[target_feature(enable = "avx2")]
unsafe fn load_vectors(to: *mut u8, from: *const u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm_mfence, _mm256_storeu_si256, _mm256_stream_load_si256};
    // A streaming load may pass earlier stores without it.
    _mm_mfence();
    let mut done = 0;
    while done < len {
        let at = from as usize + done;
        let skip = at % VECTOR;
        let n = (VECTOR - skip).min(len - done);
        let mut vector = [0u8; VECTOR];
        // SAFETY: by the contract, the vector that holds `at` is on the page of a readable byte.
        unsafe {
            let loaded = _mm256_stream_load_si256((at - skip) as *const __m256i);
            if n == VECTOR {
                _mm256_storeu_si256(to.add(done).cast::<__m256i>(), loaded);
            } else {
                _mm256_storeu_si256(vector.as_mut_ptr().cast::<__m256i>(), loaded);
                std::ptr::copy_nonoverlapping(vector.as_ptr().add(skip), to.add(done), n);
            }
        }
        done += n;
    }
}

/// The stores of this thread leave its write-combining buffers.
#[inline]
pub fn fence() {
    // SAFETY: SSE is part of x86-64.
    unsafe { std::arch::x86_64::_mm_sfence() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_length_and_place_copies_and_fills_its_bytes_and_no_others() {
        let from: Vec<u8> = (0..400u32).map(|i| (i * 7 + 1) as u8).collect();
        for at in [0usize, 1, 15, 31, 32, 33] {
            for len in [0usize, 1, 31, 32, 33, 64, 95, 200] {
                for how in 0..3 {
                    let mut to = vec![0xEEu8; 400];
                    // SAFETY: both ranges lie inside the vectors.
                    unsafe {
                        match how {
                            0 => store(to.as_mut_ptr().add(at), from.as_ptr().add(at + 3), len),
                            1 => load(to.as_mut_ptr().add(at), from.as_ptr().add(at + 3), len),
                            _ => fill(to.as_mut_ptr().add(at), 0x5A, len),
                        }
                    }
                    for (i, &byte) in to.iter().enumerate() {
                        let inside = i >= at && i < at + len;
                        let want = if !inside { 0xEE } else if how == 2 { 0x5A } else { from[i + 3] };
                        assert_eq!(byte, want, "{how} at {at}+{len}, byte {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn only_the_window_is_counted() {
        let memory = vec![3u8; 256];
        let mut out = [0u8; 64];
        // SAFETY: inside `memory` and `out`.
        unsafe { copy(out.as_mut_ptr(), memory.as_ptr(), 64) };
        let before = reads();
        window(memory.as_ptr() as usize, 128);
        assert!(holds(memory.as_ptr() as usize + 127) && !holds(memory.as_ptr() as usize + 128));
        // SAFETY: as above.
        unsafe { copy(out.as_mut_ptr(), memory.as_ptr().add(64), 64) };
        assert_eq!((reads(), out), ([before[0] + 1, before[1] + 64], [3; 64]));
    }
}
