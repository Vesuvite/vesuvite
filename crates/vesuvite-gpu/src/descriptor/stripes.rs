//! How a record in a title slot (`vesuvite_gpu_abi::view_record`) is stored and read whole by threads that share no lock.

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::view_record::{LAST_HALF, SAMPLER_WORDS, TAG, TAG_BYTE, VIEW_WORDS, WORD_SLOT};

#[cfg(test)]
use super::read_tests;
use super::shader_slot;

/// A slot's record is read by threads other than the one that writes it:
/// the title writes records on its threads (view creation, descriptor
/// copies) while recording threads make host slots from them at binds and
/// the submitting thread at its drain ([`read_key`]). A record is
/// several words, and a read that met a write half done would take the
/// index of one record with the generation of another: a lookup that
/// misses, or names another view.
///
/// So every write of a record the layer makes is counted in a stripe of
/// record addresses ([`writing`]): the low bits of the stripe's word count
/// the writes under way, the bits above ([`STRIPE_DONE`]) the writes done.
/// A reader reads the stripe's word, the record, and the word again, and
/// keeps what it read only if no write was under way and none finished
/// meanwhile; else it reads again. The reader pays two loads and takes no
/// lock; writers in a stripe count with no lock either, and the stripes
/// are a line of memory each, so writers of slots apart do not share one
/// (slots in a row lie in stripes in a row).
///
/// The title's own stores into records are not counted: the pool's push
/// of a freed slot (`crate::slotfree`) stores one word, the free list's
/// link, over the first, which no reader here reads, and the transient
/// tables' fill (`descriptor_table_fill`) copies each record as one 32-byte
/// store. A reader reads the 16 bytes that hold the tag and the key, a view
/// record's last or a sampler's only ones, as one aligned load
/// ([`read_words`]), which the processors with AVX the title needs carry
/// out whole; against that store it reads the record before or after, never
/// a mix.
#[repr(align(128))]
pub(super) struct Stripe(pub(super) std::sync::atomic::AtomicU64);
pub(super) const STRIPES: usize = 64;
pub(super) static STRIPE: [Stripe; STRIPES] = [const { Stripe(std::sync::atomic::AtomicU64::new(0)) }; STRIPES];
/// A stripe's word: the writes under way below this, the writes done in
/// units of it.
pub(super) const STRIPE_DONE: u64 = 1 << 16;

/// The stripe of the record at `handle`: by its 32-byte slot.
pub(super) fn stripe(handle: u64) -> &'static std::sync::atomic::AtomicU64 {
    &STRIPE[(handle >> 5) as usize % STRIPES].0
}

/// A write of the record at a handle under way ([`writing`]).
pub(crate) struct Writing(pub(super) &'static std::sync::atomic::AtomicU64);

impl Drop for Writing {
    fn drop(&mut self) {
        #[cfg(test)]
        test_gate::pause_record_drop();
        // The record's words are stored before the write counts done.
        self.0.fetch_add(STRIPE_DONE - 1, std::sync::atomic::Ordering::Release);
    }
}

/// The layer is about to write the record at `handle` (its stores follow,
/// and end when the guard goes): readers of the stripe read again until it
/// is done ([`Stripe`]). Holds no lock; nothing is to be waited for while
/// a guard is held.
pub(crate) fn writing(handle: u64) -> Writing {
    use std::sync::atomic::{Ordering, fence};
    let stripe = stripe(handle);
    stripe.fetch_add(1, Ordering::Relaxed);
    // The count is seen before any of the record's words.
    fence(Ordering::Release);
    #[cfg(test)]
    test_gate::pause_record_enter();
    Writing(stripe)
}

pub(crate) const RECORD_STRIPES: usize = STRIPES;
pub(crate) const STRIPE_DONE_BIT: u64 = STRIPE_DONE;
pub(crate) const STRIPE_IN_PROGRESS_MASK: u64 = STRIPE_DONE - 1;

pub(crate) fn record_stripe_index(handle: u64) -> u32 {
    ((handle >> 5) as usize % STRIPES) as u32
}

pub(crate) fn record_stripe_word(stripe: u32) -> u64 {
    STRIPE
        .get(stripe as usize)
        .map_or(STRIPE_IN_PROGRESS_MASK, |s| s.0.load(std::sync::atomic::Ordering::Acquire))
}

pub(crate) const fn stripe_word_idle(word: u64) -> bool {
    (word & STRIPE_IN_PROGRESS_MASK) == 0
}

#[cfg(test)]
pub(crate) mod test_gate {
    use std::cell::RefCell;
    use std::sync::{Arc, Barrier};

    #[derive(Clone)]
    pub(crate) struct TestGate {
        entered: Arc<Barrier>,
        release: Arc<Barrier>,
    }

    impl TestGate {
        pub(crate) fn new() -> Self {
            Self {
                entered: Arc::new(Barrier::new(2)),
                release: Arc::new(Barrier::new(2)),
            }
        }

        pub(crate) fn pause(&self) {
            self.entered.wait();
            self.release.wait();
        }

        pub(crate) fn wait_paused(&self) {
            self.entered.wait();
        }

        pub(crate) fn resume(&self) {
            self.release.wait();
        }
    }

    thread_local! {
        static RECORD_ENTER: RefCell<Option<TestGate>> = const { RefCell::new(None) };
        static RECORD_DROP: RefCell<Option<TestGate>> = const { RefCell::new(None) };
    }

    pub(crate) struct RecordGateGuard {
        _private: (),
    }

    impl Drop for RecordGateGuard {
        fn drop(&mut self) {
            RECORD_ENTER.with_borrow_mut(|g| *g = None);
            RECORD_DROP.with_borrow_mut(|g| *g = None);
        }
    }

    pub(crate) fn install_record_gates(enter: Option<TestGate>, before_drop: Option<TestGate>) -> RecordGateGuard {
        RECORD_ENTER.with_borrow_mut(|g| *g = enter);
        RECORD_DROP.with_borrow_mut(|g| *g = before_drop);
        RecordGateGuard { _private: () }
    }

    pub(super) fn pause_record_enter() {
        let gate = RECORD_ENTER.with_borrow_mut(Option::take);
        if let Some(gate) = gate {
            gate.pause();
        }
    }

    pub(super) fn pause_record_drop() {
        let gate = RECORD_DROP.with_borrow_mut(Option::take);
        if let Some(gate) = gate {
            gate.pause();
        }
    }
}

/// Spin iterations in [`read_key`] before sleeping 1 ms.
///
/// 32 spins (~1 µs) caused command-list recording threads to hit 1 ms sleeps
/// on ordinary, unpreempted writes to other slots in the same stripe, producing
/// periodic 50–100 ms frame-time spikes on Windows (first measured in #923).
/// 2048 spins (~tens of µs) lets normal writers finish without sleeping while
/// still backing off to 1 ms when a writer is genuinely preempted.
pub(crate) const READ_SPINS: u32 = 2048;

/// The tag, low and high key word of the record at `handle`, a `sampler`'s or a view's: never parts of two writes ([`Stripe`]). The key means nothing without the tag.
pub(crate) fn read_key(handle: u64, sampler: bool) -> [u32; 3] {
    debug_assert!(
        shader_slot(handle).is_none_or(|(heap, _)| heap.samplers() == sampler),
        "the record at {handle:#x} read as {} of a heap of the other kind",
        if sampler { "a sampler's" } else { "a view's" }
    );
    let read = if sampler {
        let [_slot, low, high, tag] = read_settled(handle, 0);
        [tag, low, high]
    } else {
        let [_slot, tag, low, high] = read_settled(handle, LAST_HALF);
        [tag, low, high]
    };
    if read[0] != TAG {
        look_for_other_form(handle, sampler);
    }
    read
}

/// Places read in a form their record does not have.
pub(super) static WRONG_FORM: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "wrong_form")
    .what("records of one form (view, sampler, or tag first as before) read as another: taken for no view");

/// A place with no record of the form asked for must hold none of another: a reader or writer that was missed when the forms changed would else pass for an empty place.
#[cold]
fn look_for_other_form(handle: u64, sampler: bool) {
    let words @ [first, _, _, shape] = read_words(handle);
    if holds_other_form(words, sampler) {
        let count = WRONG_FORM.hit();
        if should_warn_pow2(count) {
            tracing::error!(
                handle = format_args!("{handle:#x}"),
                sampler,
                first = format_args!("{first:#x}"),
                shape = format_args!("{shape:#x}"),
                count,
                "view records: a place read in a form its record does not have (counted; said at each count that doubles)"
            );
        }
    }
}

/// Whether the first four words of a place that has no `sampler` record, or no view's, are those of another form.
pub(super) fn holds_other_form([first, _, _, shape]: [u32; 4], sampler: bool) -> bool {
    let sampler_there = shape == TAG;
    let view_there = !sampler_there && shape & 0xff << 24 == TAG_BYTE;
    first == TAG || if sampler { view_there } else { sampler_there }
}

/// The four words from word `from` of the record at `handle`, read while no counted write of its stripe ran.
fn read_settled(handle: u64, from: usize) -> [u32; 4] {
    #[cfg(test)]
    use read_tests::{read_words, sleep, spin_loop};
    #[cfg(not(test))]
    use std::{hint::spin_loop, thread::sleep};
    use std::sync::atomic::{Ordering, fence};
    let stripe = stripe(handle);
    let mut spins_left = READ_SPINS;
    loop {
        let before = stripe.load(Ordering::Acquire);
        if before.is_multiple_of(STRIPE_DONE) {
            let words = read_words(handle + 4 * from as u64);
            // The words are read before the stripe is read again.
            fence(Ordering::Acquire);
            if stripe.load(Ordering::Relaxed) == before {
                return words;
            }
        }
        // A preempted lower-priority writer needs a runnable CPU to finish.
        // Yielding only to other runnable peers can keep all cores busy.
        if spins_left > 0 {
            spins_left -= 1;
            spin_loop();
        } else {
            sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The first `N` words at `handle`: at a 16-byte boundary (a slot of the
/// title's heaps) by 16-byte loads, each one access.
pub(super) fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(target_arch = "x86_64")]
    if handle.is_multiple_of(16) {
        let mut words = [0; N];
        for (k, part) in words.chunks_mut(4).enumerate() {
            // SAFETY: inside the slot (16 bytes at least, 32 for a view's
            // whole record), aligned.
            let four = unsafe { load_16(handle + 16 * k as u64) };
            part.copy_from_slice(&four[..part.len()]);
        }
        return words;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    unsafe { (handle as *const [u32; N]).read_unaligned() }
}

/// One load of 16 bytes. Written out: optimised code makes two loads of 8 of a volatile read, and a sampler's key lies across them.
///
/// # Safety
/// `at` is 16 readable bytes, aligned.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_16(at: u64) -> [u32; 4] {
    let words: core::arch::x86_64::__m128i;
    // SAFETY: by the contract.
    unsafe { std::arch::asm!("movdqa {}, [{}]", out(xmm_reg) words, in(reg) at, options(readonly, nostack, preserves_flags)) };
    // SAFETY: any bytes are words.
    unsafe { std::mem::transmute(words) }
}

/// Stores a view's record at `handle`, whole.
pub(super) fn store_view(handle: u64, record: [u32; VIEW_WORDS]) {
    let _writing = writing(handle);
    #[cfg(target_arch = "x86_64")]
    if handle.is_multiple_of(4 * VIEW_WORDS as u64) && std::is_x86_feature_detected!("avx") {
        // SAFETY: AVX is there, and the handle is a view's descriptor slot: 32 bytes, aligned.
        unsafe { store_32(handle, record) };
        return;
    }
    // SAFETY: the handle is a view's descriptor slot, 32 bytes.
    unsafe { (handle as *mut [u32; VIEW_WORDS]).write_unaligned(record) };
}

/// One store of 32 bytes, written out as [`load_16`] is.
///
/// # Safety
/// `at` is 32 writable bytes, aligned.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn store_32(at: u64, record: [u32; VIEW_WORDS]) {
    // SAFETY: a local's bytes, and any bytes are words.
    let record = unsafe { core::arch::x86_64::_mm256_loadu_si256(record.as_ptr().cast()) };
    // SAFETY: by the contract.
    unsafe { std::arch::asm!("vmovdqa [{}], {}", in(reg) at, in(ymm_reg) record, options(nostack, preserves_flags)) };
}

/// Stores the slot of the numbered view record at `handle`, alone: the view and its key stay, so no stripe counts it. Expects: lock C held, and the record is of a number that lists the place.
pub(super) fn store_slot(handle: u64, slot: u32) {
    // SAFETY: an aligned word of a view's descriptor slot, only written atomically or in whole stores meanwhile.
    unsafe { std::sync::atomic::AtomicU32::from_ptr((handle as *mut u32).add(WORD_SLOT)) }.store(slot, std::sync::atomic::Ordering::Release);
}

/// Stores a sampler's record at `handle`, whole.
pub(super) fn store_sampler(handle: u64, record: [u32; SAMPLER_WORDS]) {
    let _writing = writing(handle);
    // SAFETY: the handle is a sampler's descriptor slot, 16 bytes.
    unsafe { store_16(handle, record) };
}

/// The view record at `handle` names no view from here on. Its first words stay for lists that still show it.
pub(crate) fn clear_view(handle: u64) {
    let _writing = writing(handle);
    // SAFETY: the handle is a view's descriptor slot, 32 bytes.
    unsafe { store_16(handle + 4 * LAST_HALF as u64, [0; VIEW_WORDS - LAST_HALF]) };
}

/// One store of 16 bytes where `at` is aligned to them, written out as [`load_16`] is.
///
/// # Safety
/// `at` is 16 writable bytes.
unsafe fn store_16(at: u64, words: [u32; 4]) {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(16) {
        // SAFETY: any bytes are a vector.
        let words: core::arch::x86_64::__m128i = unsafe { std::mem::transmute(words) };
        // SAFETY: by the contract, and aligned.
        unsafe { std::arch::asm!("movdqa [{}], {}", in(reg) at, in(xmm_reg) words, options(nostack, preserves_flags)) };
        return;
    }
    // SAFETY: by the contract.
    unsafe { (at as *mut [u32; 4]).write_unaligned(words) };
}
