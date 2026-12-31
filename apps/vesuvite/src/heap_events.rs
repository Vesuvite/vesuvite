//! The title's statements that a range of its graphics heap is written,
//! heard for the heap as a card buffer (`vesuvite_gpu::heapfeed`):
//! each detour turns its function's
//! arguments into byte ranges of title memory and tells the feed. The table
//! for the build is `vesuvite_game::hooks::HeapEvents`. What the feed does
//! with a range is its own.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

use vesuvite_game::hooks::{Function, HeapEvents, ViewItems};
use vesuvite_hle::heapfeed::{self, Event};
use vesuvite_loader::PatchOp;

use crate::hooks::manifest::{self, Absent, HookState};

const FEATURE: &str = "heap_events";
#[cfg(feature = "diagnostics")]
const HIT_RECORD_FEATURE: &str = "heap_events.hit_record";

/// The build's table and the image's base, set before the first detour is
/// placed.
static TABLE: OnceLock<(HeapEvents, usize)> = OnceLock::new();

/// The functions as they were, one per hook, by the indices below.
static ORIGINALS: [AtomicUsize; 18] = [const { AtomicUsize::new(0) }; 18];
const WRITEBACK: usize = 0;
const FLIP: usize = 1;
const ENQUEUE_LISTS: usize = 2;
const ENQUEUE_BATCH: usize = 3;
const KICK: usize = 4;
const KICK_ASYNC: usize = 5;
const END_PHASE_SUBMIT: usize = 6;
const MATERIAL_CREATE: usize = 7;
const MATERIAL_SET_PARAM: usize = 8;
const MATERIAL_SET_TEXTURE: usize = 9;
const MATERIAL_REBUILD_TEXTURES: usize = 10;
const MATERIAL_BIND: usize = 11;
const RECORD_REBUILD: usize = 12;
const DRAWPACKET_BUILD: usize = 13;
const DISCARD_BATCH: usize = 14;
const VIEW_FINISH: usize = 15;
const MATERIAL_COPY_PARAM: usize = 16;
#[cfg(feature = "diagnostics")]
const HIT_RECORD: usize = 17;

/// # Safety
/// Slot `row` of [`ORIGINALS`] holds the function as it was, of type `F`
/// (stored by the detour before the hook could be reached).
unsafe fn original<F: Copy>(row: usize) -> F {
    let at = ORIGINALS[row].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// A field of a title structure.
///
/// # Safety
/// `address` is readable for a `T`.
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_unaligned() }
}

/// A title global, which other threads may store meanwhile (a single
/// aligned load).
///
/// # Safety
/// `address` is a global of the title's image, aligned for a `T`.
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: by the contract.
    unsafe { (address as *const T).read_volatile() }
}

/// What the detours saw that the reading of the title's code says does not
/// happen, since the start, by the indices below: a walk past its guard ([`walk_guard_passed`], an error); a page or a kept cursor outside the
/// transient pool or its page (not marked); a page's mark below its
/// cursor, so of an earlier lifetime of the page (ignored); the bytes by
/// which a context's cursor at the nested enqueue of a kick and of an end
/// of phase stood below its cursor at the outer entry less the trim; the
/// transient bytes allocated inside an async kick. And how often a
/// material's bind ended while a setter of material instances ran on
/// another thread, and of those how often the setter was of the bound
/// material, so that the bind waited for it ([`setters_done`]).
static SEEN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const WALK_STOPPED: usize = 0;
const OUTSIDE: usize = 1;
const STALE_MARK: usize = 2;
const KICK_BELOW_TRIM: usize = 3;
const END_PHASE_BELOW_TRIM: usize = 4;
const ASYNC_KICK_ALLOCATED: usize = 5;
const BIND_WHILE_SETTING: usize = 6;
const BIND_WAITED: usize = 7;

fn seen(what: usize, n: u64) {
    SEEN[what].fetch_add(n, Ordering::Relaxed);
}

/// The flips between two lines of [`SEEN`].
const FLIPS_PER_LINE: u64 = 300;
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A walk's bound where the title gives none (a batch's entries, the pages before the pool is known) and the most a view's list is read to hold: far above either, so passing it is an error ([`walk_guard_passed`]).
const WALK_GUARD: usize = 1 << 16;

/// The walk `walk` reached `reached` against its guard `bound`: a hard error, never a quiet truncation. Counted ([`WALK_STOPPED`]) and said as an error at the first and each power of two; returns the count since the start.
fn walk_guard_passed(walk: &'static str, reached: usize, bound: usize) -> u64 {
    let n = SEEN[WALK_STOPPED].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::error!(
            walk,
            reached,
            bound,
            passed_since_start = n,
            "heap events: a walk of the title's structures passed its guard; the build's table reads the title wrong \
             there (said at each power of two)"
        );
    }
    n
}

mod flips;
mod enqueue;
mod material;
mod record;

use enqueue::*;
use flips::*;
use material::*;
use record::*;

/// Detours the title's statements that a range of its graphics heap is
/// written, in the image at `base`, if it is a build we have them for, and
/// tells the feed when all are in (`vesuvite_gpu::heapfeed::hooked`):
/// without all of them the heap is not fed (its buffers have host copies
/// of their own). Call before the title runs.
pub fn heap_events(blake3_hex: &str, base: usize) {
    let Some(events) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.heap_events) else {
        tracing::warn!("hook: none for this build (heap events); the graphics heap is not fed");
        manifest::record(FEATURE, HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let _ = TABLE.set((events, base));
    let e = &events;
    // The enqueues and the discard first, which take what the kicks note
    // and mark; the flip before the write-back, whose marks it takes. Until
    // the feed is told the hooks are in, each placed hook only calls the
    // function.
    let detours: [(&str, &Function, usize, usize); 17] = [
        ("frame_gpuqueue_enqueue_lists", &e.enqueue_lists, enqueueing_lists as *const () as usize, ENQUEUE_LISTS),
        ("frame_gpuqueue_enqueue_batch", &e.enqueue_batch, enqueueing_batch as *const () as usize, ENQUEUE_BATCH),
        (
            "frame_gpuqueue_discard_batch_items_q",
            &e.discard_batch,
            discarding as *const () as usize,
            DISCARD_BATCH,
        ),
        ("gctx_kick_q", &e.kick, kicking as *const () as usize, KICK),
        ("gctx_end_phase_submit", &e.end_phase_submit, phase_submitting as *const () as usize, END_PHASE_SUBMIT),
        ("cctx_kick_async_q", &e.kick_async, kicking_async as *const () as usize, KICK_ASYNC),
        ("frameheap_flip", &e.flip, flipping as *const () as usize, FLIP),
        ("xmem_cache_writeback_range", &e.writeback, written_back as *const () as usize, WRITEBACK),
        ("gbuf_material_cb_instances_create_q", &e.material_create, material_created as *const () as usize, MATERIAL_CREATE),
        ("gbuf_material_set_cb_param_q", &e.material_set_param, material_param_set as *const () as usize, MATERIAL_SET_PARAM),
        (
            "gbuf_material_copy_param_q",
            &e.material_copy_param,
            material_param_copied as *const () as usize,
            MATERIAL_COPY_PARAM,
        ),
        (
            "gbuf_material_set_texture_index_q",
            &e.material_set_texture,
            material_texture_set as *const () as usize,
            MATERIAL_SET_TEXTURE,
        ),
        (
            "gbuf_material_rebuild_texture_indices_q",
            &e.material_rebuild_textures,
            material_textures_rebuilt as *const () as usize,
            MATERIAL_REBUILD_TEXTURES,
        ),
        ("gbuf_material_bind_instances_q", &e.material_bind, material_binding as *const () as usize, MATERIAL_BIND),
        ("gpupool_record48_rebuild_q", &e.record_rebuild, record_rebuilt as *const () as usize, RECORD_REBUILD),
        ("drawpacket_build", &e.drawpacket_build, drawpacket_built as *const () as usize, DRAWPACKET_BUILD),
        ("frameheap_view_finish_fill_items", &e.view_finish, view_finished as *const () as usize, VIEW_FINISH),
    ];
    let ops: Vec<PatchOp> = detours
        .iter()
        .map(|&(_, f, hook, row)| PatchOp::Detour { target: base + f.rva, displaced: f.entry, rip_relative: f.rip_relative, hook, original: &ORIGINALS[row] })
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let placed = unsafe { vesuvite_loader::patch_all(&ops) };
    if let Err(e) = &placed {
        tracing::warn!("hook: the heap events' detours not placed: {e}; the graphics heap is not fed (heap events)");
    }
    if !manifest::record_result(FEATURE, placed) {
        return;
    }
    for (name, f, _, _) in &detours {
        tracing::debug!("hook: {name} at title+{:#x} (heap events)", f.rva);
    }
    #[cfg(feature = "diagnostics")]
    hit_record_detour(&events, base);
    heapfeed::hooked();
    tracing::debug!("hook: heap events: all 17 hooks in; the title's statements that a range of the graphics heap is written are heard");
}

/// Diagnostics: the hit records' builder, for the slots their material tables name (`vesuvite_gpu` `tableslots`); nothing rests on it.
#[cfg(feature = "diagnostics")]
fn hit_record_detour(e: &HeapEvents, base: usize) {
    let f = &e.hit_record;
    let op = PatchOp::Detour { target: base + f.rva, displaced: f.entry, rip_relative: f.rip_relative, hook: hit_record_built as *const () as usize, original: &ORIGINALS[HIT_RECORD] };
    // SAFETY: as the detours above.
    let placed = unsafe { vesuvite_loader::patch_all(&[op]) };
    match &placed {
        Ok(()) => tracing::debug!("hook: the hit records' builder at title+{:#x} (material tables' slots)", f.rva),
        Err(e) => tracing::debug!("hook: the hit records' builder at title+{:#x} not placed: {e}", f.rva),
    }
    manifest::record_result(HIT_RECORD_FEATURE, placed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_passed_walk_guard_is_counted_every_time() {
        let before = SEEN[WALK_STOPPED].load(Ordering::Relaxed);
        let first = walk_guard_passed("test walk", WALK_GUARD + 1, WALK_GUARD);
        let second = walk_guard_passed("test walk", WALK_GUARD + 7, WALK_GUARD);
        assert!(first > before);
        assert!(second > first);
        assert!(SEEN[WALK_STOPPED].load(Ordering::Relaxed) >= before + 2);
    }
}
