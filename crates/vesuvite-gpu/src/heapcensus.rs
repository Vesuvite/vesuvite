//! `VSV_RAM_CENSUS=1`: how much of our heap and of the C heap is free but still held, by block size. Off the present thread; the C heap's count briefly holds each arena's lock, so it is for a measuring run and not for play.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Upper block sizes of the rows, in bytes; the last row takes the rest.
pub const ROWS: [usize; 7] = [2 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, usize::MAX];

/// Per row of [`ROWS`]: bytes in use, and bytes free inside pages the heap has taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeapUse {
    pub used: [u64; ROWS.len()],
    pub free: [u64; ROWS.len()],
}

impl HeapUse {
    /// A page of blocks of `block` bytes, `used` of them handed out, of `taken` bytes.
    pub fn page(&mut self, block: usize, used: usize, taken: usize) {
        let row = ROWS.iter().position(|&most| block <= most).expect("the last row takes any size");
        let used = (used * block).min(taken) as u64;
        self.used[row] += used;
        self.free[row] += taken as u64 - used;
    }
}

static WALK: OnceLock<fn() -> HeapUse> = OnceLock::new();

/// The program's allocator, which only the program knows, tells what it holds.
pub fn heap_walk(walk: fn() -> HeapUse) {
    if WALK.set(walk).is_err() {
        tracing::error!("memory census: a second heap walk was given and is not used");
    }
}

/// Used, free and mapped-apart bytes of the C heap; none where the system has no such count.
fn c_heap() -> Option<[u64; 3]> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: takes nothing and returns plain numbers.
        let m = unsafe { libc::mallinfo2() };
        Some([m.uordblks, m.fordblks, m.hblkhd].map(|b| b as u64))
    }
    #[cfg(not(target_os = "linux"))]
    None
}

fn format(heap: Option<&HeapUse>, c: Option<[u64; 3]>) -> String {
    let mb = |b: u64| b >> 20;
    let ours = heap.map_or_else(
        || "heap=n/a".to_owned(),
        |h| {
            let rows: Vec<String> = ROWS
                .iter()
                .zip(h.used.iter().zip(&h.free))
                .map(|(&most, (&used, &free))| {
                    let name = if most == usize::MAX { "more".to_owned() } else { format!("{}k", most >> 10) };
                    format!("{name}={}/{}", mb(used), mb(free))
                })
                .collect();
            format!("heap[used_mb={} free_mb={} by_block_used/free_mb[{}]]", mb(h.used.iter().sum()), mb(h.free.iter().sum()), rows.join(" "))
        },
    );
    let c = c.map_or_else(
        || "c_heap=n/a".to_owned(),
        |[used, free, apart]| format!("c_heap[used_mb={} free_mb={} mapped_apart_mb={}]", mb(used), mb(free), mb(apart)),
    );
    format!("ram_census: {ours} {c}")
}

fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VSV_RAM_CENSUS").is_some_and(|v| v == "1"))
}

/// With the memory lines: counts on a thread of its own, one at a time.
pub(crate) fn line() {
    static COUNTING: AtomicBool = AtomicBool::new(false);
    if !wanted() || COUNTING.swap(true, Relaxed) {
        return;
    }
    let made = std::thread::Builder::new().name("vesuvite-census".to_owned()).spawn(|| {
        let began = std::time::Instant::now();
        let heap = WALK.get().map(|walk| walk());
        let line = format(heap.as_ref(), c_heap());
        tracing::info!("{line} took_ms={}", began.elapsed().as_millis());
        COUNTING.store(false, Relaxed);
    });
    if let Err(e) = made {
        COUNTING.store(false, Relaxed);
        tracing::warn!(error = %e, "memory census: no thread for it, not counted");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_are_summed_by_block_size() {
        let mut h = HeapUse::default();
        h.page(64, 1_000, 64_000 * 2);
        h.page(100 << 10, 0, 40 << 20);
        h.page(8 << 20, 1, 8 << 20);
        h.page(0, 5, 0);
        assert_eq!((h.used[0], h.free[0]), (64_000, 64_000));
        assert_eq!((h.used[3], h.free[3]), (0, 40 << 20));
        assert_eq!((h.used[6], h.free[6]), (8 << 20, 0));
        assert_eq!(
            format(Some(&h), Some([3 << 30, 44 << 20, 1 << 30])),
            "ram_census: heap[used_mb=8 free_mb=40 by_block_used/free_mb[2k=0/0 16k=0/0 64k=0/0 256k=0/40 1024k=0/0 4096k=0/0 more=8/0]] \
             c_heap[used_mb=3072 free_mb=44 mapped_apart_mb=1024]"
        );
        assert_eq!(format(None, None), "ram_census: heap=n/a c_heap=n/a");
    }
}
