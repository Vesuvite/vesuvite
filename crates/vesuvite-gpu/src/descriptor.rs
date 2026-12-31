//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

pub(crate) mod cardrec;
pub(crate) mod host;
/// What `crate::texprobe` asks of the title's view heaps.
pub(crate) mod probe;
#[cfg(test)]
mod read_tests;
pub(crate) mod stage;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The handle of descriptor `index` of this heap.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    pub(crate) fn count(&self) -> u32 {
        self.desc.count
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The handle past this heap's last descriptor (its start for a kind
    /// with no step, where [`Heap::index`] finds none). A handle at or past
    /// the start lies in the heap exactly when it is below this: for
    /// integers, floor((handle - start) / step) < count is
    /// handle - start < step * count. A run of handles from one that lies in
    /// the heap is so tested with no division.
    pub(crate) fn end(&self) -> u64 {
        increment(self.desc.kind).map_or(self.start, |step| self.start + u64::from(step) * u64::from(self.desc.count))
    }
}

/// Bytes of a sampler's descriptor.
const SAMPLER_STEP: u64 = 16;
const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

#[cfg(test)]
pub(crate) fn test_view_heap() -> Box<Heap> {
    test_view_heap_at(0, 32)
}

/// A shader-visible view heap of `count` descriptors at `start`.
#[cfg(test)]
pub(crate) fn test_view_heap_at(start: u64, count: u32) -> Box<Heap> {
    Box::new(Heap { object: Object::new(&FUNCTIONS),
        desc: HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 0 },
        start, memory: None })
}

/// A sampler heap of `count` descriptors at `start` no card reads.
#[cfg(test)]
pub(crate) fn test_sampler_heap_at(start: u64, count: u32) -> Box<Heap> {
    let mut heap = test_view_heap_at(start, count);
    (heap.desc.kind, heap.desc.flags) = (SAMPLERS, 0);
    heap
}

/// Records `view` at `handle` as the device's descriptor writes do, and has nothing made for it.
#[cfg(test)]
pub(crate) fn test_write(handle: u64, view: View) -> bool {
    write_record(handle, view)
}

/// Shader-visible heaps by address range:
/// start, end, heap. Changed when a heap is made or dropped.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// [`SHADER_HEAPS`] as of its last change, for [`shader_slot`]: every
/// recording thread asks at every descriptor the title writes, and a lock's
/// count, even one only read, is a line of memory they pass between them. A
/// list is published whole and stays for the run (a reader may be in it):
/// one for each heap made or dropped, a few a run. A reader in an older
/// list may find a heap dropped since, where the lock had the drop wait for
/// it: only for a descriptor the title writes into a heap it is releasing,
/// whose callers used the heap past the lock as well. Every bind reads it, so
/// it lies on a cache line with nothing that others write.
static SHADER_HEAPS_READ: stage::Apart<std::sync::atomic::AtomicPtr<Vec<(u64, u64, usize)>>> =
    stage::Apart(std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()));

/// Changes [`SHADER_HEAPS`] by `f` and publishes it.
fn shader_heaps_change(f: impl FnOnce(&mut Vec<(u64, u64, usize)>)) {
    let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    f(&mut heaps);
    let read = Box::leak(Box::new(heaps.clone()));
    SHADER_HEAPS_READ.store(read, std::sync::atomic::Ordering::Release);
}

/// Registers `heap`, which must live on, as the title's making of a shader-visible heap does.
#[cfg(test)]
pub(crate) fn test_heap_of(handle: u64) -> Option<*const Heap> {
    shader_slot(handle).map(|(heap, _)| std::ptr::from_ref(heap))
}

#[cfg(test)]
pub(crate) fn test_register(heap: &'static Heap) {
    shader_heaps_change(|heaps| heaps.push((heap.start, heap.end(), std::ptr::from_ref(heap) as usize)));
}

/// The shader-visible heap holding `handle`, and the descriptor's index.
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    // SAFETY: null, or a list published for the run.
    let heaps = unsafe { SHADER_HEAPS_READ.load(std::sync::atomic::Ordering::Acquire).as_ref() }?;
    let &(_, _, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    // SAFETY: a heap is in the list until it is dropped, and the title
    // writes no descriptor into a heap it is releasing ([`SHADER_HEAPS_READ`]).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Whether `handle` is in a sampler heap that shaders see, else a view heap, and the descriptors from it to the heap's end.
pub(crate) fn records_from(handle: u64) -> Option<(bool, u32)> {
    let (heap, index) = shader_slot(handle)?;
    Some((heap.samplers(), heap.count() - index))
}

/// Whether no record of the view heap names `copy` but those the title freed ([`cardrec::shared::CardRecords::only_freed_slots_name`]); in a run without records nothing says so.
pub(crate) fn only_freed_slots_name(copy: &crate::shadow::Shadow) -> bool {
    cardrec::shared::all().is_some_and(|all| all.only_freed_slots_name(copy))
}

/// The title is about to store a console record at `handle` itself, past every device call (`gbuf_create_resource` before its device is ours): said and counted.
pub fn console_record(handle: u64) {
    cardrec::write::console_record(handle);
}

/// The title address of the top level that the structure view at `handle`
/// names, if a shader-visible heap holds one there.
pub(crate) fn structure_view_at(handle: u64) -> Option<u64> {
    shader_slot(handle)?;
    view(handle).as_ref().and_then(structure_address)
}

/// The title address of the top level a structure view (a shader view of
/// dimension 11, `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`)
/// names: description words 4 and 5.
pub(crate) fn structure_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if d[1] == 11 => Some(u64::from(d[4]) | u64::from(d[5]) << 32),
        _ => None,
    }
}

impl Heap {
    /// The records' places of a heap that no shader sees end.
    fn places_end(&self) {
        if self.desc.kind == VIEWS_KIND && self.desc.flags & SHADER_VISIBLE == 0 {
            cardrec::cpu_heaps::ended(self.start, self.desc.count);
        }
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        // Again for a heap the title never let go of; else they have ended, and nobody makes a heap at its address before this ([`create_heap`]).
        self.places_end();
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        shader_heaps_change(|heaps| heaps.retain(|&(_, _, h)| h != at));
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, SAMPLER_STEP as u32, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "win64" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
// SAFETY: plain words; `resource` is a title object's address, never
// followed through the record itself (a draw state keeps the records of
// the targets it set, and spare states are shared between threads).
unsafe impl Send for RtvRecord {}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    pub(crate) fn desc(&self) -> Option<vesuvite_gpu_abi::RtvDesc> {
        const TEXTURE_2D: u32 = 4;
        let words = self.host_words(TEXTURE_2D)?;
        let (mip_slice, first_array_slice, array_size, plane_slice) = match words[1] {
            2 => (words[2], 0, 1, 0),
            3 | 8 => (words[2], words[3], words[4], 0),
            4 => (words[2], 0, 1, words[3]),
            5 => (words[2], words[3], words[4], words[5]),
            6 => (0, 0, 1, 0),
            7 => (0, words[2], words[3], 0),
            _ => (words[2], words[3], words[4].max(1), words[5]),
        };
        Some(vesuvite_gpu_abi::RtvDesc {
            format: vesuvite_gpu_abi::DxgiFormat(words[0]),
            dimension: words[1],
            mip_slice,
            first_array_slice,
            array_size,
            plane_slice,
        })
    }

    pub(crate) fn depth_desc(&self) -> Option<vesuvite_gpu_abi::DsvDesc> {
        const TEXTURE_2D: u32 = 3;
        let words = self.host_words(TEXTURE_2D)?;
        let (mip_slice, first_array_slice, array_size) = match words[1] {
            1 | 3 => (words[3], 0, 1),
            2 | 4 => (words[3], words[4], words[5]),
            5 => (0, 0, 1),
            6 => (0, words[3], words[4]),
            _ => (words[3], words[4], words[5].max(1)),
        };
        Some(vesuvite_gpu_abi::DsvDesc {
            format: vesuvite_gpu_abi::DxgiFormat(words[0]),
            dimension: words[1],
            flags: words[2],
            mip_slice,
            first_array_slice,
            array_size,
        })
    }

    fn host_words(&self, dimension: u32) -> Option<[u32; 6]> {
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [crate::resource::view_format(self.resource)?, dimension, 0, 0, 0, 0]
        };
        words[0] = crate::resource::pc_format(words[0]);
        if dimension == 4 {
            words[0] = crate::resource::target_format(words[0]);
        }
        Some(words)
    }

}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "win64" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "win64" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory): such views get host slots only for
    /// draws. So does an unordered-access view of a texture the title
    /// placed, which gets no host view on any path (`host::make`).
    pub(crate) fn is_buffer(&self) -> bool {
        const BUFFER: u32 = 1;
        match self {
            // A shader view of a texture the title placed has its host
            // texture whenever its record is there: the registry's
            // (`crate::texevents`), or the texture of the object at its
            // memory (`host::placed_texture`), whose bytes come at that
            // object's statements or from the card. Its slot is made at
            // the write.
            View::Placed(unordered, resource, _) => *unordered || resource[0] == BUFFER,
            View::Constant(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second. So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// sizes of buffers, however often it moves them).
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Table entries of views with no resource, oldest first
    /// ([`Views::entry`]). A placed view that no longer fits in a record
    /// becomes one of these, and nothing else ever frees it.
    ownerless: std::collections::VecDeque<(u32, u32)>,
    ended: held::Ended,
    /// How many shapes of views of placed memory there are
    /// ([`SHAPE_PAGES`]; the number of each: [`SHAPE_INDEX`]).
    shapes: usize,
}

static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    ownerless: std::collections::VecDeque::new(),
    ended: held::Ended::new(),
    shapes: 0,
});

const VIEW_PAGE_SHIFT: usize = 10;
const VIEW_PAGE: usize = 1 << VIEW_PAGE_SHIFT;
const VIEW_PAGES_MAX: usize = 4096;
const VIEW_SLOT_WORDS: usize = 31;

struct ViewSlot {
    seq: std::sync::atomic::AtomicU64,
    generation: std::sync::atomic::AtomicU32,
    words: [std::sync::atomic::AtomicU32; VIEW_SLOT_WORDS],
}

impl ViewSlot {
    fn new() -> Self {
        Self {
            seq: std::sync::atomic::AtomicU64::new(0),
            generation: std::sync::atomic::AtomicU32::new(0),
            words: std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
        }
    }
}

static VIEW_PAGES: [std::sync::OnceLock<Box<[ViewSlot]>>; VIEW_PAGES_MAX] =
    [const { std::sync::OnceLock::new() }; VIEW_PAGES_MAX];

mod encode;
pub(crate) mod held;
#[allow(unused_imports)]
pub use encode::*;

mod records;
#[allow(unused_imports)]
pub use records::*;
#[cfg(test)]
mod key_tests;

mod stripes;
#[allow(unused_imports)]
pub use stripes::*;

mod stencil_views;
mod unmade;
pub(crate) use unmade::{before_submission, before_title_copy};
pub(crate) use stencil_views::tell_stencil_moved;

mod vtable;
#[allow(unused_imports)]
pub use vtable::*;

#[cfg(test)]
mod tests {
    use super::{normalize_placed_desc, shape_of};

    #[test]
    fn normalize_placed_desc_preserves_tex1d_array_srv_min_lod_clamp() {
        let mut a = [0xDEAD_BEEF; 16];
        a[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        a[1] = 3; // D3D12_SRV_DIMENSION_TEXTURE1DARRAY
        a[2] = 0x1688; // Shader4ComponentMapping
        a[3] = 0xCAFE_BABE; // alignment padding (must be zeroed)
        a[4] = 0; // MostDetailedMip
        a[5] = 4; // MipLevels
        a[6] = 1; // FirstArraySlice
        a[7] = 2; // ArraySize
        a[8] = 2.0f32.to_bits(); // ResourceMinLODClamp (must survive)
        a[9] = 0xBAAD_F00D; // union tail padding (must be zeroed)
        a[10] = 0x1111_2222; // placed address lo
        a[11] = 0x0000_0001; // placed address hi
        // a[12..16] stay 0xDEAD_BEEF (console trailing fields, must be zeroed)

        let norm_a = normalize_placed_desc(false, &a);
        assert_eq!(norm_a[3], 0, "SRV alignment padding word 3 must be zeroed");
        assert_eq!(
            norm_a[8],
            2.0f32.to_bits(),
            "Texture1DArray SRV ResourceMinLODClamp (word 8) must be preserved"
        );
        assert_eq!(norm_a[9], 0, "SRV union tail word 9 must be zeroed");
        assert_eq!(norm_a[10], a[10]);
        assert_eq!(norm_a[11], a[11]);
        assert_eq!(&norm_a[12..], &[0, 0, 0, 0], "console trailing words 12..16 must be zeroed");

        let mut b = a;
        b[8] = 3.0f32.to_bits();
        let resource = [0u32; 14];
        assert_ne!(
            shape_of(false, &resource, &a).0,
            shape_of(false, &resource, &b).0,
            "Texture1DArray SRVs with different ResourceMinLODClamp must produce distinct Shape keys"
        );

        let mut a_dirty = a;
        a_dirty[3] = 0x1234_5678;
        a_dirty[9] = 0x8765_4321;
        a_dirty[12] = 0xAAAA_BBBB;
        assert_eq!(
            shape_of(false, &resource, &a).0,
            shape_of(false, &resource, &a_dirty).0,
            "identical Texture1DArray SRVs with different padding/tail garbage must produce the same Shape key"
        );

        // UAV Texture1DArray uses 5 words (0..5); words 5..10 remain zeroed.
        let mut uav = [0xDEAD_BEEF; 16];
        uav[0] = 28;
        uav[1] = 3; // D3D12_UAV_DIMENSION_TEXTURE1DARRAY
        uav[2] = 0; // MipSlice
        uav[3] = 1; // FirstArraySlice
        uav[4] = 2; // ArraySize
        uav[10] = 0x3333_4444;
        uav[11] = 0x0000_0002;
        let norm_uav = normalize_placed_desc(true, &uav);
        assert_eq!(&norm_uav[..5], &uav[..5]);
        assert_eq!(&norm_uav[5..10], &[0; 5]);
        assert_eq!(norm_uav[10], uav[10]);
        assert_eq!(norm_uav[11], uav[11]);
        assert_eq!(&norm_uav[12..], &[0; 4]);
    }
}
