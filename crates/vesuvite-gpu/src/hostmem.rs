//! Host-device memory accounting by pool (`Pool`) and placement (`Place`) for periodic logs and the perf overlay.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// What memory is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Pool {
    /// Streamed texture allocator heaps, including the kept mip textures (`crate::mips`).
    Streamed = 0,
    /// The title's texture objects (its render targets and the other
    /// textures it makes as objects, `crate::resource` `host_texture`),
    /// their depth twins and the buffers copies between twins and aliased
    /// textures go through.
    Textures,
    /// Host copies of title memory (`crate::shadow`): buffers on the card,
    /// windows mapped on the card or in the PC's memory, buffer objects'
    /// copies, the hashes of copies' pieces on the card.
    Copies,
    /// The title's graphics heap fed on the card (`crate::heapfeed`,
    /// `Host::uav_buffer_in_heap`).
    FedHeap,
    /// The buffers streamed geometry is cut from (`crate::pieces`).
    Geometry,
    /// Ray tracing (`crate::rt`): structures, scratch, the positions' pool,
    /// decoded inputs, instance arrays, counts.
    RayTracing,
    /// What binding takes: the lists' scratch chunks and constants on the
    /// card, indirect work's budget and arguments, the shift table
    /// (`crate::descriptor::host`), the walks' directory and tables
    /// (`crate::memory`), buffers a list's copy goes through.
    Bind,
    /// Frame generation's own textures (`crate::dlssfg`).
    FrameGen,
    /// The sharpening pass's copy of the upscaled picture (`crate::sharpen`).
    Sharpen,
    /// Upload and staging memory the CPU fills for the card to read.
    Upload,
    /// Memory the card writes for the CPU to read: read-back buffers,
    /// textures' read-back buffers (`crate::copyback`), what shaders wrote
    /// to copies fetched back, occlusion query results.
    ReadBack,
    /// Diagnostics and timing: time stamps, the pass recorder, captures.
    Diagnostics,
    /// The heaps the title's alias pool's host copies share
    /// (`crate::poolheap`); without sharing those copies are with the
    /// texture objects and the title memory copies.
    AliasPool,
}

/// Every pool, in [`Pool`]'s order.
pub(crate) const POOLS: [Pool; 13] = [
    Pool::Streamed,
    Pool::Textures,
    Pool::Copies,
    Pool::FedHeap,
    Pool::Geometry,
    Pool::RayTracing,
    Pool::Bind,
    Pool::FrameGen,
    Pool::Sharpen,
    Pool::Upload,
    Pool::ReadBack,
    Pool::Diagnostics,
    Pool::AliasPool,
];
const N: usize = POOLS.len();

impl Pool {
    /// Its name in the log line and on the panel (20 characters at most).
    pub(crate) fn name(self) -> &'static str {
        let (key, fallback) = match self {
            Pool::Streamed => ("pool.streamed", "streamed textures"),
            Pool::Textures => ("pool.textures", "texture objects"),
            Pool::Copies => ("pool.copies", "title memory copies"),
            Pool::FedHeap => ("pool.fed_heap", "fed graphics heap"),
            Pool::Geometry => ("pool.geometry", "geometry pieces"),
            Pool::RayTracing => ("pool.ray_tracing", "ray tracing"),
            Pool::Bind => ("pool.bind", "bind scratch, tables"),
            Pool::FrameGen => ("pool.frame_gen", "frame generation"),
            Pool::Sharpen => ("pool.sharpen", "sharpening"),
            Pool::Upload => ("pool.upload", "upload, staging"),
            Pool::ReadBack => ("pool.read_back", "read-backs"),
            Pool::Diagnostics => ("pool.diagnostics", "diagnostics"),
            Pool::AliasPool => ("pool.alias_pool", "alias pool, shared"),
        };
        vesuvite_core::i18n::lookup(key).unwrap_or(fallback)
    }

    pub(crate) fn to_abi(self) -> vesuvite_gpu_abi::MemoryPool {
        match self {
            Pool::Streamed => vesuvite_gpu_abi::MemoryPool::Streamed,
            Pool::Textures => vesuvite_gpu_abi::MemoryPool::Textures,
            Pool::Copies => vesuvite_gpu_abi::MemoryPool::Copies,
            Pool::FedHeap => vesuvite_gpu_abi::MemoryPool::FedHeap,
            Pool::Geometry => vesuvite_gpu_abi::MemoryPool::Geometry,
            Pool::RayTracing => vesuvite_gpu_abi::MemoryPool::RayTracing,
            Pool::Bind => vesuvite_gpu_abi::MemoryPool::Bind,
            Pool::FrameGen => vesuvite_gpu_abi::MemoryPool::FrameGen,
            Pool::Sharpen => vesuvite_gpu_abi::MemoryPool::Sharpen,
            Pool::Upload => vesuvite_gpu_abi::MemoryPool::Upload,
            Pool::ReadBack => vesuvite_gpu_abi::MemoryPool::ReadBack,
            Pool::Diagnostics => vesuvite_gpu_abi::MemoryPool::Diagnostics,
            Pool::AliasPool => vesuvite_gpu_abi::MemoryPool::AliasPool,
        }
    }
}

/// Where memory lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    /// The card's own memory.
    Card = 0,
    /// The PC's memory.
    Pc = 1,
}

pub(crate) fn place_of_kind(kind: vesuvite_gpu_abi::MemoryKind, has_rebar: bool) -> Place {
    match kind {
        vesuvite_gpu_abi::MemoryKind::Card | vesuvite_gpu_abi::MemoryKind::CardMapped => Place::Card,
        vesuvite_gpu_abi::MemoryKind::UploadCard if has_rebar => Place::Card,
        _ => Place::Pc,
    }
}

/// Bytes alive by pool and place: committed resources, whole heaps, and `crate::heaps` pieces.
static BYTES: [[AtomicU64; 2]; N] = [const { [const { AtomicU64::new(0) }; 2] }; N];
/// `crate::heaps`' heaps by place, and the bytes of their pieces taken.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Objects that took no private data, so are not counted (said once).
static UNTAGGED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn add(pool: Pool, place: Place, bytes: u64) {
    BYTES[pool as usize][place as usize].fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn sub(pool: usize, place: usize, bytes: u64) {
    BYTES[pool][place].fetch_sub(bytes, Ordering::Relaxed);
}

/// A heap of `crate::heaps`' of `bytes` was made at `place`;
/// [`heap_of_pieces_gone`] when it is released.
pub(crate) fn heap_of_pieces(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A heap [`heap_of_pieces`] counted was released.
pub(crate) fn heap_of_pieces_gone(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// A piece of `bytes` of a heap of `crate::heaps`' at `place` was taken for
/// `pool`; [`piece_back`] when it is given back.
pub(crate) fn piece(pool: Pool, place: Place, bytes: u64) {
    add(pool, place, bytes);
    IN_HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A piece [`piece`] counted was given back.
pub(crate) fn piece_back(pool: Pool, place: Place, bytes: u64) {
    sub(pool as usize, place as usize, bytes);
    IN_HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// The account as it stands.
pub(crate) struct Account {
    /// Bytes by pool and place.
    pub(crate) pools: [[u64; 2]; N],
    /// The free space of the layer's heaps by place, and of it what is in
    /// the streamed textures' heaps (on the card).
    pub(crate) free: [u64; 2],
    pub(crate) streamed_free: u64,
}

impl Account {
    /// What the layer took at `place`: its pools and its heaps' free space.
    pub(crate) fn total(&self, place: Place) -> u64 {
        self.pools.iter().map(|p| p[place as usize]).sum::<u64>() + self.free[place as usize]
    }

    /// The pools at `place` with bytes, largest first.
    pub(crate) fn largest(&self, place: Place) -> Vec<(Pool, u64)> {
        let mut pools: Vec<(Pool, u64)> =
            POOLS.iter().map(|&p| (p, self.pools[p as usize][place as usize])).filter(|&(_, b)| b > 0).collect();
        pools.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        pools
    }
}

/// Reads the account from atomics and the backend's streamed texture allocator stats.
pub(crate) fn now() -> Account {
    let mut pools = [[0u64; 2]; N];
    for (p, bytes) in pools.iter_mut().zip(&BYTES) {
        *p = [0, 1].map(|i| bytes[i].load(Ordering::Relaxed));
    }
    let free_of = |i: usize| HEAPS[i].load(Ordering::Relaxed).saturating_sub(IN_HEAPS[i].load(Ordering::Relaxed));
    let mut free = [free_of(0), free_of(1)];
    let [heaps, taken] = crate::backend::backend()
        .and_then(|b| b.streamed_allocator_stats())
        .map_or([0, 0], |s| [s.heaps_bytes, s.taken_bytes]);
    let streamed_free = heaps.saturating_sub(taken);
    pools[Pool::Streamed as usize][Place::Card as usize] += taken;
    free[Place::Card as usize] += streamed_free;
    Account { pools, free, streamed_free }
}

/// Bytes of the title's streamed textures on the card now.
pub fn streamed_textures() -> u64 {
    now().pools[Pool::Streamed as usize][Place::Card as usize]
}

/// The title's write-combined heap's allocator object, 0 until named
/// ([`title_wc_heap`]).
static TITLE_WC_HEAP: AtomicU64 = AtomicU64::new(0);

/// Names the title's write-combined heap's allocator (the object's address;
/// `vesuvite_game::hooks::Capacities::wc_heap_allocator`), for the line's
/// reading of how full that heap is: the title stops at a break when an
/// allocation finds no room in it.
pub fn title_wc_heap(allocator: usize) {
    TITLE_WC_HEAP.store(allocator as u64, Ordering::Relaxed);
}

/// The title's write-combined heap as its allocator counts it: bytes
/// handed out, the heap's size, and the largest allocation made so far.
/// Zeros before the title made the heap.
pub(crate) fn title_wc_heap_use() -> Option<[u64; 3]> {
    let allocator = TITLE_WC_HEAP.load(Ordering::Relaxed) as usize;
    if allocator == 0 {
        return None;
    }
    // SAFETY: a static object of the title's image, named by the build's
    // table; three aligned u64 fields the title writes under its own lock,
    // read here as figures for a log line.
    Some([88, 48, 128].map(|at| unsafe { ((allocator + at) as *const u64).read_volatile() }))
}

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(30);

/// When the line was last written, in milliseconds from [`START`]; whether
/// the card's use was above its budget at the last look.
static START: OnceLock<Instant> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicBool = AtomicBool::new(false);

/// Of `usage` bytes of the card this process has, those the backend made for no pool: the driver's own, most of it the programs' code, and the descriptor buffer (some 100 MB).
pub(crate) fn drivers_own(usage: u64, m: &vesuvite_gpu_abi::VkMemoryStats) -> u64 {
    usage.saturating_sub(m.card_total() + m.card_unused())
}

/// `made` programs are made at the start: said when the driver took 16 MB more since the last time. It takes the memory for their code in blocks that double.
pub(crate) fn programs_made(made: u64) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let Some(backend) = crate::backend::backend() else { return };
    let (Some(info), Some(m)) = (backend.video_memory_info(), backend.memory_stats()) else { return };
    let own = drivers_own(info.local_usage, &m);
    let last = LAST.load(Ordering::Relaxed);
    if own >= last + (16 << 20) {
        LAST.store(own, Ordering::Relaxed);
        tracing::info!(made, driver_mb = own >> 20, more_mb = (own - last) >> 20, "card memory: the driver's own, as the start makes the programs");
    }
}

/// Once a second (the frame line's): writes the account's line every
/// [`EVERY`], and at once when the card's use first passes its budget.
pub(crate) fn second() {
    let debug = tracing::enabled!(tracing::Level::DEBUG);
    let placed_info = crate::perf_flags::placed_arenas() && tracing::enabled!(tracing::Level::INFO);
    if !debug && !placed_info {
        return;
    }
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_millis() as u64;
    let groups = if debug {
        crate::backend::backend().and_then(|b| b.video_memory_info()).map(|v| {
            [
                [v.local_budget, v.local_usage, v.local_avail_res, v.local_cur_res],
                [v.non_local_budget, v.non_local_usage, v.non_local_avail_res, v.non_local_cur_res],
            ]
        })
    } else {
        None
    };
    let over = groups.is_some_and(|[own, _]| own[1] > own[0]);
    let was_over = OVER.swap(over, Ordering::Relaxed);
    let passed = over && !was_over;
    if !passed && now < WRITTEN.load(Ordering::Relaxed) + EVERY.as_millis() as u64 {
        return;
    }
    WRITTEN.store(now, Ordering::Relaxed);
    if debug {
        line(groups, passed);
    }
    if placed_info {
        let placed = crate::shadow::placed::line();
        if !placed.is_empty() {
            tracing::info!("{}", placed.trim_start_matches("; "));
        }
    }
}

/// The account's line. The kept mip textures' bytes in it are read under
/// the mip handles' lock (`crate::mips::kept_bytes`): once a line, not by
/// the panel.
fn line(groups: Option<[[u64; 4]; 2]>, passed: bool) {
    let mb = |b: u64| b >> 20;
    let a = now();
    let kept = crate::mips::kept_bytes();
    let list = |place: Place| {
        a.largest(place)
            .iter()
            .map(|&(p, b)| {
                if p == Pool::Streamed {
                    format!("{} {} (kept mip textures {})", p.name(), mb(b), mb(kept))
                } else {
                    format!("{} {}", p.name(), mb(b))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let card = a.total(Place::Card);
    let system = groups.map_or_else(
        || "the system reports no figures".to_owned(),
        |[own, shared]| {
            format!(
                "the system's count: the card's own memory in use {} of a budget of {}, the PC's shared with the card in \
                 use {} of {}; on the card and in no pool (the runtime's and the driver's, DLSS's, the swap chain, \
                 pipelines, descriptor heaps): {}",
                mb(own[1]),
                mb(own[0]),
                mb(shared[1]),
                mb(shared[0]),
                (own[1] as i64 - card as i64) / (1 << 20)
            )
        },
    );
    let placed = crate::shadow::placed::line();
    tracing::debug!(
        "the layer's memory on the host device, MB{}: on the card {}: {}; free in the layer's heaps there {} (of it in the \
         streamed textures' heaps {}); in the PC's memory {}: {}; free in the layer's heaps there {}; {}{}{}{}{placed}",
        if passed { ", as the card's use passes its budget" } else { "" },
        mb(card),
        list(Place::Card),
        mb(a.free[0]),
        mb(a.streamed_free),
        mb(a.total(Place::Pc)),
        list(Place::Pc),
        mb(a.free[1]),
        system,
        match title_wc_heap_use() {
            Some([used, size, largest]) if size > 0 => format!(
                "; the title's write-combined heap: {} of {} handed out, its largest allocation {}{}",
                mb(used),
                mb(size),
                mb(largest),
                match crate::wcdemand::figures() {
                    Some(([now, most, outside, refused], [commits, commit_ms, decommits, decommit_ms])) => format!(
                        ", committed for it {} (at most {}), {outside} pages committed for an access outside an \
                         allocation, {refused} commits refused, {commits:.1} commits ({commit_ms:.3} ms) and \
                         {decommits:.1} decommits ({decommit_ms:.3} ms) a frame",
                        mb(now),
                        mb(most)
                    ),
                    None => ", committed whole".to_owned(),
                }
            ),
            _ => String::new(),
        },
        match UNTAGGED.load(Ordering::Relaxed) {
            0 => String::new(),
            n => format!("; {n} objects not counted (they took no private data)"),
        },
        crate::cardmem::line(&a, kept)
    );
}

#[cfg(test)]
mod tests {
    use super::{Place, place_of_kind};
    use vesuvite_gpu_abi::MemoryKind;

    #[test]
    fn place_of_kind_accounts_rebar_upload_card_as_card() {
        for has_rebar in [false, true] {
            assert_eq!(place_of_kind(MemoryKind::Card, has_rebar), Place::Card);
            assert_eq!(place_of_kind(MemoryKind::CardMapped, has_rebar), Place::Card);
            assert_eq!(place_of_kind(MemoryKind::Upload, has_rebar), Place::Pc);
            assert_eq!(place_of_kind(MemoryKind::ReadBack, has_rebar), Place::Pc);
            assert_eq!(place_of_kind(MemoryKind::Shared, has_rebar), Place::Pc);
        }
        assert_eq!(place_of_kind(MemoryKind::UploadCard, true), Place::Card);
        assert_eq!(place_of_kind(MemoryKind::UploadCard, false), Place::Pc);
    }
}
