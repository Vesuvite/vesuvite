//! What the driver has given this device and not got back, by the memory type really taken: whole blocks, single allocations and the backend's own, whatever they were asked for.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use ash::vk;
use vesuvite_core::faults::{FaultCounter, FaultKind};

static UNKNOWN: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.memory", "unknown_free")
    .what("frees of memory the driver did not give through this book, or twice; what is taken of the driver is counted wrong from then on");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    bytes: u64,
    on_card: bool,
}

/// Every allocation by its handle. The lock is held for one map operation beside a driver call that takes far longer, and never during it.
#[derive(Default)]
pub(super) struct Taken {
    pieces: Mutex<HashMap<vk::DeviceMemory, Piece>>,
    /// Bytes in the PC's memory.
    ram: AtomicU64,
    /// Calls to the driver for the PC's memory: begun, and ended with their bytes counted.
    begun: AtomicU64,
    ended: AtomicU64,
}

impl Taken {
    fn pieces(&self) -> std::sync::MutexGuard<'_, HashMap<vk::DeviceMemory, Piece>> {
        self.pieces.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `ask`, the driver's allocation of `bytes`; what fails counts nothing.
    pub(super) fn takes<E>(&self, on_card: bool, bytes: u64, ask: impl FnOnce() -> Result<vk::DeviceMemory, E>) -> Result<vk::DeviceMemory, E> {
        if !on_card {
            self.begun.fetch_add(1, Release);
        }
        let made = ask();
        if let Ok(memory) = &made {
            self.pieces().insert(*memory, Piece { bytes, on_card });
            if !on_card {
                self.ram.fetch_add(bytes, Relaxed);
            }
        }
        if !on_card {
            self.ended.fetch_add(1, Release);
        }
        made
    }

    /// Runs `give`, the driver's free of `memory`; one nobody took is said.
    pub(super) fn gives(&self, memory: vk::DeviceMemory, give: impl FnOnce()) {
        // Forgotten first: the driver may give the handle out again at once.
        let piece = if memory == vk::DeviceMemory::null() { None } else { self.pieces().remove(&memory) };
        if piece.is_none() && memory != vk::DeviceMemory::null() {
            let nth = UNKNOWN.hit();
            if vesuvite_core::faults::should_warn_pow2(nth) {
                tracing::error!(?memory, nth, "memory: a free of memory the driver did not give us, or gave and got back already (said at each count that doubles)");
            }
        }
        let ram = piece.filter(|p| !p.on_card);
        if ram.is_some() {
            self.begun.fetch_add(1, Release);
        }
        give();
        if let Some(piece) = ram {
            self.ram.fetch_sub(piece.bytes, Relaxed);
            self.ended.fetch_add(1, Release);
        }
    }

    /// Bytes in the PC's memory, and the calls begun and ended.
    pub(super) fn ram(&self) -> [u64; 3] {
        let ended = self.ended.load(Acquire);
        let bytes = self.ram.load(Acquire);
        [bytes, self.begun.load(Acquire), ended]
    }

    /// What was not given back: allocations, their bytes on the card and in the PC's memory.
    pub(super) fn rest(&self) -> (usize, [u64; 2]) {
        let pieces = self.pieces();
        let sum = |on_card: bool| pieces.values().filter(|p| p.on_card == on_card).map(|p| p.bytes).sum();
        (pieces.len(), [sum(true), sum(false)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn memory(n: u64) -> vk::DeviceMemory {
        vk::DeviceMemory::from_raw(n)
    }

    #[test]
    fn ram_is_counted_by_what_was_taken_and_card_memory_is_not_ram() {
        let t = Taken::default();
        let take = |on_card, bytes, n| t.takes(on_card, bytes, || Ok::<_, ()>(memory(n))).unwrap();
        take(false, 100, 1);
        take(true, 5000, 2);
        take(false, 30, 3);
        assert_eq!((t.ram(), t.rest()), ([130, 2, 2], (3, [5000, 130])));
        assert_eq!(t.takes(false, 7, || Err(9)), Err(9));
        assert_eq!(t.ram(), [130, 3, 3], "a refusal counts no bytes and is over");
        t.gives(memory(1), || ());
        t.gives(memory(2), || ());
        assert_eq!((t.ram(), t.rest()), ([30, 4, 4], (1, [0, 30])));
        t.gives(memory(3), || ());
        assert_eq!((t.ram(), t.rest()), ([0, 5, 5], (0, [0, 0])));
    }

    #[test]
    fn a_call_under_way_shows() {
        let t = Taken::default();
        t.takes(false, 100, || {
            assert_eq!(t.ram(), [0, 1, 0], "the driver may hold it already");
            Ok::<_, ()>(memory(1))
        })
        .unwrap();
        t.gives(memory(1), || assert_eq!(t.ram(), [100, 2, 1], "the driver may have it back already"));
        assert_eq!(t.ram(), [0, 2, 2]);
    }

    #[test]
    fn a_free_nobody_took_is_a_fault_and_takes_nothing_off() {
        let t = Taken::default();
        t.takes(false, 100, || Ok::<_, ()>(memory(1))).unwrap();
        let before = UNKNOWN.get();
        t.gives(vk::DeviceMemory::null(), || ());
        assert_eq!(UNKNOWN.get(), before, "to free nothing is allowed");
        t.gives(memory(77), || ());
        t.gives(memory(1), || ());
        t.gives(memory(1), || ());
        assert!(UNKNOWN.get() >= before + 2);
        assert_eq!(t.ram(), [0, 2, 2]);
    }
}
