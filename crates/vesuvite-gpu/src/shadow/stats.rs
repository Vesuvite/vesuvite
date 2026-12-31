#[allow(unused_imports)]
use super::*;

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of them, copies of memory the GPU owns ([`Shadow::owned`]): how many,
/// their buffers' bytes in the card's memory, and how many are windows
/// outside buffers.
pub(super) static OWNED_LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the reservations' lines: [`OWNED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn owned_copies() -> [u64; 3] {
    std::array::from_fn(|i| OWNED_LIVE[i].load(Ordering::Relaxed))
}

/// For the alias pool's line (`crate::regions::log_pool`): the copies of
/// memory the GPU owns that start in `[from, to)` and are not taken
/// buffers' ([`Shadow::owned`]), each once: its title memory (start,
/// length) and whether it is a window outside buffers. Read only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(from: u64, to: u64) -> Vec<(u64, u64, bool)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |s: &Arc<Shadow>| {
        if s.owned && !s.taken && !s.fed && !s.permanent() && s.uploaded.is_none() && seen.insert(Arc::as_ptr(s) as usize) {
            out.push((s.start, s.len, s.window));
        }
    };
    for entry in buffers().range((from, 0)..(to, 0)) {
        if let Some(s) = &entry.1.shadow {
            add(s);
        }
    }
    for s in LOOSE.lock().unwrap_or_else(|e| e.into_inner()).range((from, 0)..(to, 0)) {
        add(s.1);
    }
    out
}

/// Of them, copies of taken buffers of the write-combined heap
/// ([`Shadow::taken`]): how many, and their buffers' bytes in the card's
/// memory.
pub(super) static TAKEN_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the write-combined heap's lines: [`TAKEN_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn taken_copies() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_LIVE[i].load(Ordering::Relaxed))
}

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]): how
/// many, and their buffers' bytes in the card's memory. Not among
/// [`OWNED_LIVE`].
pub(super) static UPLOADED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the buffer objects' lines: [`UPLOADED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn uploaded_copies() -> [u64; 2] {
    std::array::from_fn(|i| UPLOADED_LIVE[i].load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        // Its snapshot's memory goes with it.
        if let Some(bytes) = self.before.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let (id, start) = (self.id, self.start);
            snapshot_ends(&bytes, || format!("{id} at {start:#x}, with the copy itself"));
        }
        // Never counted (`Shadow::pieces`, `Shadow::fixed`).
        if self.permanent() {
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.window;
        if self.mapped {
            MAPPED[0].fetch_sub(self.len, Ordering::Relaxed);
        }
        if self.uploaded.is_some() {
            UPLOADED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
        } else if self.fed {
            // Not among the copies of memory the GPU owns.
        } else if self.owned {
            OWNED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            OWNED_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            if window {
                OWNED_LIVE[2].fetch_sub(1, Ordering::Relaxed);
            }
            if self.taken {
                TAKEN_LIVE[0].fetch_sub(1, Ordering::Relaxed);
                TAKEN_LIVE[1].fetch_sub(self.len.next_multiple_of(1 << 16), Ordering::Relaxed);
            }
        } else if self.card.is_none() && !window && !self.mapped && self.len.next_multiple_of(1 << 16) < CARD_LEAST {
            SMALL[0].fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            let before = card.before.get_mut().unwrap_or_else(|e| e.into_inner());
            if let Some(b) = before.take() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
                if let Some(h) = crate::host::host() {
                    h.retire_buffer(b);
                } else if let Some(backend) = crate::backend::backend() {
                    backend.destroy_buffer(b);
                }
            }
            if let Some(h) = crate::host::host() {
                h.retire_buffer(card.staging);
            } else if let Some(backend) = crate::backend::backend() {
                backend.destroy_buffer(card.staging);
            }
        }
        {
            let retire = |buf| {
                if let Some(h) = crate::host::host() {
                    h.retire_buffer(buf);
                } else if let Some(backend) = crate::backend::backend() {
                    backend.destroy_buffer(buf);
                }
            };
            if let Some(lines) = &mut self.lines {
                for (_, buf) in lines.made.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                    retire(buf);
                }
                // The heap and its first buffer are the backend's (`Shadow::fed_copy`).
            } else if self.arena.is_none() {
                retire(self.buffer);
            }
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
pub(super) fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
pub(super) fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
pub(super) static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; and the windows
/// asked for without a length (root views) and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 7] {
    let mut out = [0u64; 7];
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: nothing made earlier still reads
///   it;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The idle times only choose: a copy let go is dropped once its ticket is reached (`crate::frame::retire`).
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const EVERY_MS: u64 = 500;
    const IDLE_FRAMES: u64 = 4;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    // With the card's memory at its target, a window whose copy is in it goes after the shortest wait.
    let vram_tight = crate::cardmem::figures().is_some_and(|f| f.used + f.reserve() >= f.target());
    let vram_idle_ms = if vram_tight { idle_ms.min(2_000) } else { idle_ms };
    let idle = |s: &Shadow| {
        let limit_ms = if s.mapped || s.card.is_some() { vram_idle_ms } else { idle_ms };
        crate::host::long_ago(s.used.load(Ordering::Relaxed), limit_ms, IDLE_FRAMES)
    };
    sweep(idle, |s| crate::host::references(&s.buffer), crate::frame::retire);
}

/// Whether a window under `keys` keys goes, whose `Arc` has `strong` holders and whose buffer `refs` references: nothing asked for it lately, and only its keys hold it. Owned ones hold their bytes alone.
fn goes(strong: usize, keys: usize, refs: u32, owned: bool, idle: bool) -> bool {
    idle && !owned && strong == keys && refs <= 1
}

/// Under [`LOOSE`]: takes the windows that go out of the table.
fn take_idle(map: &mut LooseMap, idle: impl Fn(&Shadow) -> bool, refs: impl Fn(&Shadow) -> u32) -> Vec<Arc<Shadow>> {
    let mut by_copy: std::collections::BTreeMap<usize, Vec<(u64, u64)>> = Default::default();
    for (key, s) in map.iter() {
        by_copy.entry(Arc::as_ptr(s) as usize).or_default().push(*key);
    }
    let mut out = Vec::new();
    for keys in by_copy.into_values() {
        let Some(s) = map.get(&keys[0]) else { continue };
        if goes(Arc::strong_count(s), keys.len(), refs(s), s.owned, idle(s)) {
            out.extend(take_keys(map, &keys));
        }
    }
    out
}

/// Removes a window's `keys` from the table: its copy, once.
fn take_keys(map: &mut LooseMap, keys: &[(u64, u64)]) -> Option<Arc<Shadow>> {
    keys.iter().filter_map(|key| map.remove(key)).reduce(|first, _| first)
}

/// [`let_go_idle`] past its throttle: the copies of windows let go, each handed to `retire`.
fn sweep(idle: impl Fn(&Shadow) -> bool, refs: impl Fn(&Shadow) -> u32, mut retire: impl FnMut(Arc<Shadow>)) -> usize {
    // `loose` hands a copy out under the same lock, so none is handed out in between.
    let let_go = take_idle(&mut LOOSE.lock().unwrap_or_else(|e| e.into_inner()), idle, refs);
    let went = let_go.len();
    if went != 0 {
        let bytes = let_go.iter().map(|s| s.len).sum::<u64>();
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in let_go {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Lists and batches of now may still read it.
        retire(shadow);
    }
    went
}

/// [`let_go_idle`] without its throttle, with `idle` deciding which windows nothing asked for lately: the copies let go.
#[cfg(test)]
pub(crate) fn let_go_idle_for_test(idle: impl Fn(&Shadow) -> bool) -> usize {
    sweep(idle, |s| crate::host::references(&s.buffer), crate::frame::retire)
}

/// A window of `len` bytes from `start` put in [`LOOSE`]: the table's `Arc` and the one returned hold it.
#[cfg(test)]
pub(crate) fn loose_window_for_test(start: u64, len: u64) -> Arc<Shadow> {
    let s = window_for_test(start, len);
    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).insert((start, len), s.clone());
    s
}

/// A copy shaped as the fed heap's over the window from `start`, put in [`LOOSE`] for the run: its start and end.
#[cfg(test)]
pub(crate) fn fed_window_for_test(start: u64) -> (u64, u64) {
    let len = super::resolve::WINDOW;
    let mut s = Shadow::new(vesuvite_gpu_abi::BufferId::from_parts(0x5eed, 0x7e57), std::ptr::null_mut(), 0, start, len);
    (s.owned, s.fed) = (true, true);
    let s = Arc::new(s);
    std::mem::forget(Arc::clone(&s));
    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).insert((start, len), s);
    (start, start + len)
}

/// A window of `len` bytes from `start` that no table holds.
#[cfg(test)]
pub(crate) fn window_for_test(start: u64, len: u64) -> Arc<Shadow> {
    Arc::new(Shadow::new(vesuvite_gpu_abi::BufferId::from_parts(0x5eed, 0x7e57), std::ptr::null_mut(), 0, start, len))
}

/// Of windows outside buffers, each given as its copy (the `Arc`'s
/// address), its bytes, the holders of the `Arc` and the references on its
/// host buffer, each copy once: how many there are and their bytes; those
/// something holds beside their table (a list not yet reset, the records'
/// set of buffers) and their bytes; those a view
/// slot shows (a slot keeps the buffer it views) and their bytes. The last
/// two are what [`let_go_idle`] leaves however long nothing asked for them.
pub(super) fn windows_held(windows: impl Iterator<Item = (usize, u64, usize, u32)>) -> [u64; 6] {
    let mut seen = std::collections::HashSet::new();
    let mut out = [0u64; 6];
    for (copy, bytes, holders, references) in windows {
        if !seen.insert(copy) {
            continue;
        }
        out[0] += 1;
        out[1] += bytes;
        if holders > 1 {
            out[2] += 1;
            out[3] += bytes;
        }
        if references > 1 {
            out[4] += 1;
            out[5] += bytes;
        }
    }
    out
}

/// Every build's memory line, once a minute and at the first report: the
/// process's memory beside what of the layer's grows with the time played
/// and what keeps it (a run whose memory grows for hours says here which of
/// these grew with it).
pub(crate) fn memory_line() {
    const EVERY_MS: u64 = 60_000;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + EVERY_MS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let windows = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        windows_held(loose.values().map(|s| {
            (Arc::as_ptr(s) as usize, s.len, Arc::strong_count(s), crate::host::references(&s.buffer))
        }))
    };
    let kept: u64 = POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| v.capacity() as u64).sum();
    let (started, finished) = crate::host::submissions();
    let waiting = crate::host::retired_waiting();
    tracing::info!(
        "memory: process {} MB private and resident; host copies of title memory {} alive {} MB; placed textures kept \
         {}; snapshot buffers kept {} MB; submissions started and not finished {}; objects waiting for one to finish {}",
        crate::host::private_resident() >> 20,
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed) >> 20,
        crate::resource::placed_textures(),
        kept >> 20,
        started.saturating_sub(finished),
        waiting,
    );
    tracing::info!(
        "  windows of title memory outside buffers {} alive {} MB ({} MB mapped in the card's memory), {} of them {} MB \
         held beside their table, {} of them {} MB shown by a view slot, {} let go so far {} MB",
        windows[0],
        windows[1] >> 20,
        MAPPED[0].load(Ordering::Relaxed) >> 20,
        windows[2],
        windows[3] >> 20,
        windows[4],
        windows[5] >> 20,
        LET_GO[0].load(Ordering::Relaxed),
        LET_GO[1].load(Ordering::Relaxed) >> 20,
    );
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

#[cfg(test)]
mod sweep_tests {
    use super::*;

    #[test]
    fn a_window_goes_when_idle_and_held_by_its_keys_alone() {
        assert!(goes(1, 1, 1, false, true));
        assert!(goes(2, 2, 1, false, true));
        assert!(!goes(2, 1, 1, false, true), "a list or the records' set holds it");
        assert!(!goes(3, 1, 1, false, true));
        assert!(!goes(1, 1, 2, false, true), "its buffer is held");
        assert!(!goes(1, 1, 1, true, true), "owned");
        assert!(!goes(1, 1, 1, false, false), "asked for lately");
    }

    #[test]
    fn a_window_let_go_is_dropped_once_its_ticket_is_reached() {
        use crate::reclaim::{ReclaimEpoch, Reclaimed, release};
        let epoch: ReclaimEpoch<Reclaimed> = ReclaimEpoch::with_kinds(Reclaimed::kind);
        let s = loose_window_for_test(0x6e57_0000_0000, 4 << 20);
        let copy = Arc::as_ptr(&s) as usize;
        let weak = Arc::downgrade(&s);
        drop(s);
        let retire = |s: Arc<Shadow>| release(epoch.retire_now([2, 0, 0], [Reclaimed::boxed(s)]).ready);
        assert_eq!(sweep(|w| std::ptr::from_ref(w) as usize == copy, |_| 1, retire), 1);
        assert!(weak.upgrade().is_some(), "the batches submitted at the sweep are in flight");
        release(epoch.reap([1, 0, 0]).ready);
        assert!(weak.upgrade().is_some());
        release(epoch.reap([2, 0, 0]).ready);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn a_window_under_two_keys_goes_once_with_both() {
        const LEN: u64 = 4 << 20;
        let s = window_for_test(0x4000_0000, LEN);
        let mut map = LooseMap::new();
        map.insert((0x4000_0000, LEN), s.clone());
        map.insert((0x4000_0000, LEN / 2), s.clone());
        assert!(take_idle(&mut map, |_| true, |_| 1).is_empty(), "a holder beside the keys keeps it");
        drop(s);
        assert_eq!(take_idle(&mut map, |_| true, |_| 1).len(), 1);
        assert!(map.is_empty());
    }
}
