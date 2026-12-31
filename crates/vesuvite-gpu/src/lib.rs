//! D3D12.X on host Vulkan: the title's inlined command recording reaches us as calls (its put limits stay zero), run on the host's Vulkan device, with the title's GPU addresses being its CPU addresses (console memory is unified); [`device`], [`dxgi`], [`resource`], [`fence`], [`queue`], [`list`], [`descriptor`], [`root`], [`query`], [`signature`], [`pipeline`], [`frame`], [`object`] and [`console`] are the title-facing objects.

pub mod areas;
pub mod backend;
pub mod ccd;
pub(crate) mod os;
mod submitzones;
mod submit_line;
pub mod framewaits;
mod askwhy;
mod barriers;
mod made;
mod heaps;
mod sparse;
pub mod cardmem;
mod hostmem;
pub mod ramheld;
pub mod heapcensus;
mod uploadheld;
mod oneblock;
mod poolheap;
pub mod heapfeed;
pub mod pager;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
mod shows;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
pub mod bvh;
pub mod dlss;
pub mod dlssfg;
/// The programs of the title's depth of field, listed; nothing acts on them yet.
pub mod dof;
pub mod ffx;
pub mod fsr;
pub mod capture;
pub mod console;
pub mod copyback;
#[cfg(feature = "diagnostics")]
mod constcheck;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
mod copystat;
/// The diagnostics build's counting allocator, for the binary to wrap its own in.
#[cfg(feature = "diagnostics")]
pub use copystat::Counting;
pub mod descriptor;
pub mod device;
mod draw;
/// Diagnostics, `VSV_DIAG_CENSUS=1`: candidate drop-class pages kept `PROT_NONE`, their touches counted.
#[cfg(feature = "diagnostics")]
mod droptrap;
mod perf_flags;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod finals;
pub mod cardzones;
mod fillclose;
pub mod fixed;
pub use vesuvite_gpu_abi::{address_map, graphics_heap};
mod frameorder;
mod formatviews;
mod halves;
pub mod hdr;
pub(crate) mod hudless;
pub(crate) mod titlecopy;
mod host;
pub mod nvapi;
mod indirect;
pub mod list;
pub mod listmem;
mod loopreport;
pub mod object;
pub mod overlay;
mod output_mode;
mod packets;
pub mod pipeline;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
/// Host-wide reclamation: recording serials and the queues' completed vector.
mod reclaim;
mod reporter;
pub mod reflex;
pub mod regions;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
mod sampler;
pub mod shader_cache;
pub mod shader_interface;
pub mod shader_replace;
pub mod sharpen;
mod memory;
mod retile;
pub mod titleslab;
/// One owner per page of title memory: plain, imported, placed or discarded.
pub mod titlepages;
mod titleread;
mod shadow;
mod safecopy;
mod staging;
#[cfg(feature = "diagnostics")]
mod nullviews;
#[cfg(feature = "diagnostics")]
mod skinstat;
pub mod signature;
pub mod texevents;
/// `VSV_TEXTURE_PROBE=1`: at a scene's `shot`, every slot that names a texture against our books and the card.
pub mod texprobe;
/// A slot a drawn material names, null though its texture is on the card, is counted and named in every build.
pub mod slotguard;
#[cfg(feature = "diagnostics")]
mod pickwatch;
#[cfg(feature = "diagnostics")]
mod texlevels;
#[cfg(windows)]
pub mod tdr;
mod texture;
mod titleviews;
pub mod planes;
mod stall;
pub mod streamed;
pub mod tablefill;
mod vmcalls;
mod watch;
pub mod wcheap;
pub mod wcdemand;
mod workers;
#[cfg(feature = "diagnostics")]
mod writers;

pub use backend::install_backend;
pub use finals::{note_entity_batch_commit, note_explicit_writeback};
pub use host::{alt_enter, on_alt_enter, on_every_report, on_failure, on_frame_thread, on_report, on_wine, set_borderless};
#[cfg(windows)]
pub use host::attach_title_window;
pub use output_mode::{set_default_present_cap, set_present_size};
pub use hostmem::{streamed_textures, title_wc_heap};
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`vesuvite-hle` xmem): `f`, a call that maps (`unmap` false) or takes away (true) a view of title memory, timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(unmap: bool, f: impl FnOnce() -> T) -> T {
    let _zone = if unmap {
        vesuvite_tracy::zone!("title memory: unmap a view")
    } else {
        vesuvite_tracy::zone!("title memory: map a view")
    };
    vmcalls::timed(f, |_| if unmap { vmcalls::Vm::Unmap } else { vmcalls::Vm::Map })
}
/// The runtime's memory-map calls other than mapping a view into a placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there, or joining the placeholders a range lies over.
    Split,
}
/// For the runtime's other memory-map calls: `f`, a call of kind `kind`, timed with our own memory-map calls in diagnostics builds; `ok` says whether it did what it was asked (a split that failed is counted apart).
pub fn mapping_call_of<T>(kind: MappingCall, f: impl FnOnce() -> T, ok: impl FnOnce(&T) -> bool) -> T {
    let _zone = match kind {
        MappingCall::Split => vesuvite_tracy::zone!("title memory: split a placeholder"),
    };
    vmcalls::timed(f, |r| match kind {
        MappingCall::Split if ok(r) => vmcalls::Vm::Split,
        MappingCall::Split => vmcalls::Vm::SplitFailed,
    })
}
/// Diagnostics, for the runtime's changes of mapping: counts `n` under `what` (0 scattered mappings, 1 their pages, 2 their runs of addresses that follow one another, 3 pages mapped where they are shown already, 4 placeholder splits not made as the range was known to be one placeholder, 5 of those mappings failing all the same).
pub fn mapping_note(what: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_note(what, n);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (what, n);
}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
/// Diagnostics: one change of title memory's mapping from `origin`, mapping (`map`) or clearing `pages` pages.
pub fn mapping_change(origin: MappingOrigin, map: bool, pages: u64) {
    #[cfg(feature = "diagnostics")]
    vmcalls::mapping_change(origin, map, pages);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (origin, map, pages);
}
pub use areas::PagesRefused;
pub use watch::{
    KernelWrite, ViewShort, kernel_write_begins, title_memory_reading, title_memory_remapped,
    title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};
#[doc(hidden)]
pub use watch::{RemapWaitHook, on_remap_wait_for_test, title_memory_reading_now};

/// The title's memory in `[at, at + len)` is released, decommitted or handed back: its registered runs end ([`titlepages::ended`]) and the placed textures over it are taken out, how many. Call before the range can be handed out again, without a lock held that the texture table's release paths take.
pub fn title_memory_released(at: u64, len: u64) -> usize {
    release_title_range(at as usize, at.saturating_add(len) as usize)
}

/// Title memory `[start, end)` is released: its registered runs end, the watched copies over it stop, and the placed textures over it are taken out, how many.
pub(crate) fn release_title_range(start: usize, end: usize) -> usize {
    titlepages::ended(start, end);
    shadow::released_range(start, end);
    resource::evict_placed(start as u64, end as u64)
}

/// What backs the title's page holding `at` ([`titlepages`]).
pub fn title_memory_backing(at: u64) -> titlepages::Backing {
    titlepages::backing(at as usize)
}

/// The title's memory in `[at, at + len)` is to be decommitted: its runs end ([`title_memory_released`]), and `decommit` runs once no import or placement over it is held, at once if none is, else where the host-wide epoch's releases run; never blocks.
pub fn title_memory_decommit(at: u64, len: u64, decommit: impl FnOnce() + Send + 'static) {
    let (start, end) = (at as usize, at.saturating_add(len) as usize);
    titlepages::ended(start, end);
    shadow::released_range(start, end);
    titlepages::when_unheld(start, end, under_release(start, end, decommit));
}

/// `take` run as a release of `[start, end)` in progress (`titleread::begin_release`): a claim taken while it runs reads as released, never as a hole.
fn under_release(start: usize, end: usize, take: impl FnOnce() + Send + 'static) -> titlepages::Then {
    Box::new(move || {
        let _release = titleread::begin_release(start, end);
        take();
    })
}

pub struct RetireToken {
    start: usize,
    end: usize,
    evicted: usize,
}

impl RetireToken {
    pub fn evicted(&self) -> usize {
        self.evicted
    }

    pub fn is_held(&self) -> bool {
        titlepages::holds(self.start, self.end)
    }

    pub fn when_unheld(self, take: Box<dyn FnOnce() + Send>) {
        titlepages::when_unheld(self.start, self.end, under_release(self.start, self.end, take));
    }
}

pub fn title_memory_retire(at: u64, len: u64) -> RetireToken {
    let (start, end) = (at as usize, at.saturating_add(len) as usize);
    let evicted = release_title_range(start, end);
    RetireToken { start, end, evicted }
}

/// Whether a release of title memory meeting `[at, at + len)` is in progress now.
#[doc(hidden)]
pub fn title_memory_being_released_for_test(at: usize, len: usize) -> bool {
    titleread::released_since(titleread::release_epoch(), at, at + len)
}

#[doc(hidden)]
pub struct EpochPin(reclaim::Live);

impl EpochPin {
    #[doc(hidden)]
    pub fn release(mut self) {
        self.0.end();
    }
}

#[doc(hidden)]
pub fn pin_reclaim_epoch_for_test() -> EpochPin {
    let mut live = reclaim::Live::default();
    live.begin();
    EpochPin(live)
}

pub mod hud_layout;

#[cfg(test)]
mod test_child;
#[cfg(test)]
mod test_log;
#[cfg(test)]
mod test_pages;

#[cfg(test)]
mod release_tests {
    use crate::titleread::{Readout, Site, read_resident_since, release_epoch};
    use std::sync::{Arc, Mutex};

    type Seen = Arc<Mutex<Option<(Readout, [u8; 8])>>>;

    /// A claim on `at` taken and read where `seen` records it.
    fn claim(at: usize, seen: &Seen) {
        let mut buf = [0xA5u8; 8];
        let out = read_resident_since(release_epoch(), at, &mut buf, Site::TextureRuns);
        *seen.lock().unwrap() = Some((out, buf));
    }

    #[test]
    fn decommit_closure_runs_under_a_release_guard() {
        let at = 0x7A68_0000_0000u64;
        let seen: Seen = Arc::default();
        let into = seen.clone();
        super::title_memory_decommit(at, 0x2000, move || claim(at as usize + 0x1000, &into));
        assert_eq!(*seen.lock().unwrap(), Some((Readout::Released, [0xA5; 8])), "nothing holds the range: the decommit ran at once, under a release");
        let token = super::title_memory_retire(at + 0x10_0000, 0x1000);
        assert!(!token.is_held());
        let into = seen.clone();
        *seen.lock().unwrap() = None;
        token.when_unheld(Box::new(move || claim(at as usize + 0x10_0800, &into)));
        assert_eq!(*seen.lock().unwrap(), Some((Readout::Released, [0xA5; 8])), "a retire's take runs under a release too");
    }
}
