//! The title's two frame counters and the flags of its threads that choose between them, read as its ring functions read them (`gbuf_ring_lock_write` 0x145121579): threads of the render frame (flags `& 6` in their title TLS block) go by the count the render frame was started with, `*0x14ABCE2A8`, all others by the game's own, 0x14ABCE29C.

use std::sync::OnceLock;

use super::RingWatch;

static WATCH: OnceLock<RingWatch> = OnceLock::new();

/// Where they are; once, before the title runs.
pub(super) fn watch(watch: RingWatch) {
    tracing::debug!(
        tls_index = ?watch.tls_index,
        flags_at = format_args!("{:#x}", watch.flags_at),
        flags_mask = format_args!("{:#x}", watch.flags_mask),
        live_counter = format_args!("{:#x}", watch.live_counter),
        snapshot_counter = format_args!("{:#x}", watch.snapshot_counter),
        "write-combined heap: the title's frame counters are read here, and its threads' flags in this slot of the TLS array"
    );
    let _ = WATCH.set(watch);
}

/// Where the game's counter is.
#[cfg(feature = "diagnostics")]
pub(crate) fn live_counter() -> Option<usize> {
    WATCH.get().map(|w| w.live_counter)
}

/// The calling thread's state; `None` where it cannot be read (no title TLS
/// block, no hooks table).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct State {
    /// The flags byte `& mask`.
    pub(crate) flags: Option<u8>,
    pub(crate) live: Option<u32>,
    pub(crate) snapshot: Option<u32>,
}

/// `T` at `at`, if `at` is not null.
pub(crate) fn read<T: Copy>(at: usize) -> Option<T> {
    // SAFETY: the callers pass the title's globals, the title's TLS block
    // of this thread and its TLS array, or a ring object of the title's,
    // each alive while the title runs.
    (at != 0).then(|| unsafe { (at as *const T).read_volatile() })
}

/// The number of the frame being rendered, on any thread.
pub(crate) fn render() -> Option<u32> {
    WATCH.get().and_then(|w| read::<usize>(w.snapshot_counter)).and_then(read::<u32>)
}

/// The state of a thread of the title's.
pub(crate) fn state() -> State {
    let Some(w) = WATCH.get() else { return State::default() };
    let flags = w.tls_index.and_then(|index| {
        let array = tls_array();
        let block: usize = read(array.checked_add(8 * index as usize).filter(|_| array != 0)?)?;
        read::<u8>(block.checked_add(w.flags_at).filter(|_| block != 0)?).map(|b| b & w.flags_mask)
    });
    State { flags, live: read::<u32>(w.live_counter), snapshot: render() }
}

/// This thread's TLS array (`TEB.ThreadLocalStoragePointer`).
#[cfg(target_arch = "x86_64")]
fn tls_array() -> usize {
    let array: usize;
    // SAFETY: reads the TEB field of the calling thread.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    array
}

#[cfg(not(target_arch = "x86_64"))]
fn tls_array() -> usize {
    0
}
