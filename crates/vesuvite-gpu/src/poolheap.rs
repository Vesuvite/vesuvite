//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `vesuvite_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `vesuvite_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

use vesuvite_gpu_abi::{BufferId, DxgiFormat, HeapId, HostBackend, ImageId, MemoryKind, MemoryPool, ResourceDesc, SampleDesc};

type Desc = ResourceDesc;

type HostHeap = Arc<HeapGuard>;

/// A pool heap that is retired, behind the GPU's fence, when its last holder (the layout or a placed copy) lets go.
pub(crate) struct HeapGuard {
    id: HeapId,
    bytes: u64,
}

impl HeapGuard {
    pub(crate) fn new(id: HeapId, bytes: u64) -> Self {
        Self { id, bytes }
    }

    pub(crate) fn id(&self) -> HeapId {
        self.id
    }
}

impl Drop for HeapGuard {
    fn drop(&mut self) {
        retire_heap_id(self.id);
        crate::hostmem::sub(crate::hostmem::Pool::AliasPool as usize, crate::hostmem::Place::Card as usize, self.bytes);
    }
}

#[cfg(test)]
static RETIRED: Mutex<Vec<HeapId>> = Mutex::new(Vec::new());

fn retire_heap_id(id: HeapId) {
    #[cfg(test)]
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push(id);
    if let Some(h) = crate::host::host() {
        h.retire_heap(id);
    } else if let Some(b) = crate::backend::backend() {
        b.destroy_heap(id);
    }
}

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: Desc,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: Desc,
    /// The castable formats and bytes it was laid out with.
    casts: Box<[u32]>,
    size: u64,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    generation: u64,
    heaps: Vec<HostHeap>,
    places: HashMap<usize, Place>,
    /// The memory types every member laid out can be bound to.
    memory_types: u32,
}

/// A member's place in its pool heap on the host, held while a host copy is placed there.
pub(crate) struct Slot {
    pub(crate) heap: Arc<HeapGuard>,
    pub(crate) offset: u64,
    size: u64,
    memory_types: u32,
}

/// Why a host copy cannot take its slot.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Misfit {
    NoRequirements,
    MemoryType { needs: u32, laid_out: u32 },
    Alignment { offset: u64, alignment: u64 },
    Size { needs: u64, slot: u64 },
}

/// Whether a host copy of requirements `req` (`HostBackend::alias_requirements`: size, alignment, memory type bits) fits `slot`.
pub(crate) fn fits(req: Option<(u64, u64, u32)>, slot: &Slot) -> Result<(), Misfit> {
    let (size, alignment, bits) = req.ok_or(Misfit::NoRequirements)?;
    if bits & slot.memory_types == 0 {
        return Err(Misfit::MemoryType { needs: bits, laid_out: slot.memory_types });
    }
    if alignment == 0 || !slot.offset.is_multiple_of(alignment) {
        return Err(Misfit::Alignment { offset: slot.offset, alignment });
    }
    if size > slot.size {
        return Err(Misfit::Size { needs: size, slot: slot.size });
    }
    Ok(())
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
/// Members a layout left out: the host has no requirements for them, or no memory type they share with those laid out.
const LEFT_OUT: usize = 8;
const COUNTS: usize = 9;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: Desc, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

/// The slot of the host copy of the texture at `address`, of host description `desc` made castable to `casts`; `None`: it is made with memory of its own.
pub(crate) fn image(address: usize, desc: &Desc, casts: &[u32]) -> Option<Slot> {
    place(address, desc, |layout, place| {
        if *place.casts != *casts {
            COUNT[UNLIKE].fetch_add(1, Relaxed);
            return None;
        }
        Some(slot(layout, place))
    })
}

/// As [`image`], for the host copy of the buffer at `address` of `size` bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<Slot> {
    place(address, &buffer_desc(size), |layout, place| Some(slot(layout, place)))
}

fn slot(layout: &Layout, place: &Place) -> Slot {
    Slot {
        heap: layout.heaps[place.heap].clone(),
        offset: place.offset,
        size: place.size,
        memory_types: layout.memory_types,
    }
}

/// The host copy of the texture of `desc` in `slot`, checked against the slot first; `None` (counted, said once): the caller makes it with memory of its own.
pub(crate) fn place_image(
    backend: &dyn HostBackend,
    slot: &Slot,
    desc: &ResourceDesc,
    layout: u32,
    castable: &[DxgiFormat],
    clear: Option<vesuvite_gpu_abi::ClearValue>,
) -> Option<ImageId> {
    let made = fits(backend.alias_requirements(desc, castable), slot)
        .map_err(|misfit| format!("{misfit:?}"))
        .and_then(|()| {
            backend.create_placed_image(slot.heap.id(), slot.offset, desc, layout, castable, clear).map_err(|e| e.to_string())
        });
    placed(made, PLACED_TEXTURES, "texture", slot.offset)
}

/// As [`place_image`], for a buffer of `size` bytes.
pub(crate) fn place_buffer(backend: &dyn HostBackend, slot: &Slot, size: u64) -> Option<BufferId> {
    let made = fits(backend.alias_requirements(&buffer_desc(size), &[]), slot)
        .map_err(|misfit| format!("{misfit:?}"))
        .and_then(|()| backend.create_placed_buffer(slot.heap.id(), slot.offset, size, true).map_err(|e| e.to_string()));
    placed(made, PLACED_BUFFERS, "buffer", slot.offset)
}

fn placed<T>(made: Result<T, String>, count: usize, what: &'static str, offset: u64) -> Option<T> {
    match made {
        Ok(made) => {
            COUNT[count].fetch_add(1, Relaxed);
            Some(made)
        }
        Err(why) => {
            refused();
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(what, offset, why, "alias pool: a host copy could not take its slot in the pool's heap: made on its own (said once; counted)");
            });
            None
        }
    }
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

pub(crate) fn buffer_desc(size: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: 1,
        width: size.max(1),
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0x4,
        ..Default::default()
    }
}

fn same(a: &ResourceDesc, b: &ResourceDesc) -> bool {
    (a.dimension, a.width, a.height, a.depth_or_array_size, a.mip_levels, a.format, a.sample_desc, a.flags)
        == (b.dimension, b.width, b.height, b.depth_or_array_size, b.mip_levels, b.format, b.sample_desc, b.flags)
}

fn place<R>(address: usize, desc: &Desc, take: impl FnOnce(&Layout, &Place) -> Option<R>) -> Option<R> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    place_in_state_with(
        s,
        range,
        placement,
        address,
        desc,
        crate::regions::pool_ranges,
        crate::regions::mapped_pages_generation,
        lay_out,
        take,
    )
}

#[allow(clippy::too_many_arguments)]
fn place_in_state_with<R>(
    s: &mut State,
    range: (usize, usize),
    placement: u64,
    address: usize,
    desc: &Desc,
    live_ranges: impl FnOnce() -> Vec<(usize, usize)>,
    mut current_generation: impl FnMut() -> Option<u64>,
    mut build_layout: impl FnMut(&BTreeMap<usize, Member>, (usize, usize), u64) -> Result<Layout, Why>,
    take: impl FnOnce(&Layout, &Place) -> Option<R>,
) -> Option<R> {
    if let Some(pos) = s.layouts.iter().position(|l| l.range == range && l.placement == placement) {
        let Some(now) = current_generation() else {
            COUNT[BUSY].fetch_add(1, Relaxed);
            return None;
        };
        if s.layouts[pos].generation == now {
            let layout = &s.layouts[pos];
            let Some(place) = layout.places.get(&address) else {
                COUNT[LATE].fetch_add(1, Relaxed);
                return None;
            };
            if !same(&place.desc, desc) {
                COUNT[UNLIKE].fetch_add(1, Relaxed);
                return None;
            }
            let out = take(layout, place);
            match current_generation() {
                Some(after) if after == now => return out,
                Some(_) => {
                    s.layouts.remove(pos);
                    COUNT[BUSY].fetch_add(1, Relaxed);
                    return None;
                }
                None => {
                    COUNT[BUSY].fetch_add(1, Relaxed);
                    return None;
                }
            }
        }
        s.layouts.remove(pos);
    }
    let live = live_ranges();
    s.layouts.retain(|l| l.placement == placement && live.contains(&l.range));
    s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
    if s.refused.contains(&(range.0, range.1, placement)) {
        return None;
    }
    for _ in 0..LAYOUT_RETRIES {
        let layout = match build_layout(&s.members, range, placement) {
            Ok(layout) => layout,
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        };
        match current_generation() {
            Some(now) if now == layout.generation => {
                s.layouts.push(layout);
                let layout = s.layouts.last()?;
                let Some(place) = layout.places.get(&address) else {
                    COUNT[LATE].fetch_add(1, Relaxed);
                    return None;
                };
                if !same(&place.desc, desc) {
                    COUNT[UNLIKE].fetch_add(1, Relaxed);
                    return None;
                }
                let out = take(layout, place);
                match current_generation() {
                    Some(after) if after == now => return out,
                    Some(_) => {
                        s.layouts.pop();
                        COUNT[BUSY].fetch_add(1, Relaxed);
                        return None;
                    }
                    None => {
                        COUNT[BUSY].fetch_add(1, Relaxed);
                        return None;
                    }
                }
            }
            Some(_) => {
                drop(layout);
                continue;
            }
            None => {
                drop(layout);
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
        }
    }
    COUNT[BUSY].fetch_add(1, Relaxed);
    None
}

#[derive(Debug, PartialEq, Eq)]
enum Why {
    Busy,
    NoHeap,
}

const LAYOUT_RETRIES: usize = 4;

/// The layout on a Vulkan host: one heap, each member sized, aligned and typed as the backend places it (`HostBackend::alias_requirements`, castable formats and the alias flag included); a member that shares no memory type with those before it is left out.
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let backend = crate::backend::backend().ok_or(Why::NoHeap)?;
    lay_out_with(
        members,
        range,
        placement,
        crate::regions::pool_pages_with_generation,
        crate::regions::mapped_pages_generation,
        |desc, castable| backend.alias_requirements(desc, castable),
        |kind, pool, size, allow_textures| backend.create_heap(kind, pool, size, allow_textures).ok(),
    )
}

fn lay_out_with(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
    mut read_pages: impl FnMut(usize, usize) -> Option<(Vec<(usize, [usize; 2])>, u64)>,
    mut current_generation: impl FnMut() -> Option<u64>,
    mut alias_requirements: impl FnMut(&ResourceDesc, &[DxgiFormat]) -> Option<(u64, u64, u32)>,
    mut create_heap: impl FnMut(MemoryKind, MemoryPool, u64, bool) -> Option<HeapId>,
) -> Result<Layout, Why> {
    struct One {
        address: usize,
        desc: ResourceDesc,
        casts: Box<[u32]>,
        size: u64,
        alignment: u64,
    }
    for _ in 0..LAYOUT_RETRIES {
        let (pages, gen_before) = read_pages(range.0, range.1).ok_or(Why::Busy)?;
        let under = |from: usize, to: usize| {
            let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
            pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
        };
        let mut ones: Vec<One> = Vec::new();
        let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
        let mut memory_types = u32::MAX;
        let mut left_out = 0u64;
        for (&address, m) in members.range(range.0..range.1) {
            let its: Vec<[usize; 2]> = under(address, m.end).collect();
            if its.is_empty() {
                continue;
            }
            let castable: Vec<DxgiFormat> = m.casts.iter().map(|&f| DxgiFormat(f)).collect();
            let Some((size, alignment, bits)) = alias_requirements(&m.desc, &castable).filter(|r| r.0 > 0 && r.1 > 0)
            else {
                left_out += 1;
                continue;
            };
            if bits & memory_types == 0 {
                left_out += 1;
                continue;
            }
            memory_types &= bits;
            for page in its {
                by_page.entry(page).or_default().push(ones.len());
            }
            ones.push(One { address, desc: m.desc, casts: m.casts.clone(), size, alignment: alignment.max(PAGE as u64) });
        }
        let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
        for there in by_page.values() {
            for &i in there {
                for &j in there {
                    shares[i][j] = i != j;
                }
            }
        }
        let mut order: Vec<usize> = (0..ones.len()).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
        let mut placed: Vec<(u64, u64, usize)> = Vec::new();
        let mut ends: Vec<u64> = vec![0];
        let mut offsets = vec![0u64; ones.len()];
        for &i in &order {
            let one = &ones[i];
            let at = ends
                .iter()
                .map(|&end| end.next_multiple_of(one.alignment))
                .find(|&at| placed.iter().all(|&(from, to, j)| to <= at || from >= at + one.size || shares[i][j]))
                .unwrap_or(0);
            offsets[i] = at;
            placed.push((at, at + one.size, i));
            let end = at + one.size;
            if let Err(spot) = ends.binary_search(&end) {
                ends.insert(spot, end);
            }
        }
        let top = placed.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = placed.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let heap_size = top.next_multiple_of(alignment);
        match current_generation() {
            Some(g) if g == gen_before => {}
            Some(_) => continue,
            None => return Err(Why::Busy),
        }
        let Some(heap) = create_heap(MemoryKind::Card, MemoryPool::AliasPool, heap_size, true) else {
            tracing::warn!(bytes = heap_size, "alias pool: no heap for its host copies: each gets memory of its own");
            return Err(Why::NoHeap);
        };
        crate::hostmem::add(crate::hostmem::Pool::AliasPool, crate::hostmem::Place::Card, heap_size);
        let guard = Arc::new(HeapGuard::new(heap, heap_size));
        let own: u64 = ones.iter().map(|o| o.size).sum();
        let member_count = ones.len();
        let places = ones
            .into_iter()
            .zip(offsets)
            .map(|(o, offset)| {
                (o.address, Place { heap: 0, offset, desc: o.desc, casts: o.casts, size: o.size })
            })
            .collect();
        match current_generation() {
            Some(g) if g == gen_before => {}
            Some(_) => {
                drop(guard);
                continue;
            }
            None => {
                drop(guard);
                return Err(Why::Busy);
            }
        }
        if left_out > 0 {
            COUNT[LEFT_OUT].fetch_add(left_out, Relaxed);
        }
        COUNT[LAID_OUT].fetch_add(1, Relaxed);
        LAST[0].store(member_count as u64, Relaxed);
        LAST[1].store(own, Relaxed);
        LAST[2].store(heap_size, Relaxed);
        tracing::debug!(
            "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
             own each, {} MB in one heap of memory types {memory_types:#x}",
            range.0,
            range.1 - range.0,
            member_count,
            members.range(range.0..range.1).count(),
            own >> 20,
            heap_size >> 20,
        );
        return Ok(Layout {
            range,
            placement,
            generation: gen_before,
            heaps: vec![guard],
            places,
            memory_types,
        });
    }
    Err(Why::Busy)
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}; members left out of a layout (no requirements, or no memory type \
         shared) {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[LEFT_OUT],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hostmem::{Place, Pool};
    use crate::shadow::Shadow;
    use vesuvite_gpu_abi::BufferId;

    const BYTES: u64 = 3 << 20;

    fn alias_card() -> u64 {
        crate::hostmem::now().pools[Pool::AliasPool as usize][Place::Card as usize]
    }

    fn retired(id: HeapId) -> bool {
        RETIRED.lock().unwrap_or_else(|e| e.into_inner()).contains(&id)
    }

    #[test]
    fn heap_is_retired_only_when_layout_and_every_placed_shadow_let_go() {
        // Other tests put memory in and out of the same pool count.
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_POOL_COUNT", "poolheap::tests::heap_is_retired_only_when_layout_and_every_placed_shadow_let_go", |_| ()) {
            return;
        }
        let id = HeapId::from_parts(0x7e57_0001, 1);
        crate::hostmem::add(Pool::AliasPool, Place::Card, BYTES);
        let counted = alias_card();
        let guard = Arc::new(HeapGuard::new(id, BYTES));
        let seen = Arc::downgrade(&guard);
        let layout =
            Layout { range: (0, 0), placement: 0, generation: 0, heaps: vec![guard.clone()], places: HashMap::new(), memory_types: u32::MAX };
        let first = Shadow::placed_for_test(BufferId::from_parts(0x7e57, 1), guard.clone());
        let second = Shadow::placed_for_test(BufferId::from_parts(0x7e57, 2), guard.clone());
        drop(guard);
        assert_eq!(seen.strong_count(), 3);

        drop(layout);
        assert_eq!(seen.strong_count(), 2);
        assert!(!retired(id));
        assert_eq!(alias_card(), counted);

        drop(first);
        assert_eq!(seen.strong_count(), 1);
        assert!(!retired(id));
        assert_eq!(alias_card(), counted);

        drop(second);
        assert_eq!(seen.strong_count(), 0);
        assert!(retired(id));
        assert_eq!(alias_card(), counted - BYTES);
    }

    fn slot(offset: u64, size: u64, memory_types: u32) -> Slot {
        Slot { heap: Arc::new(HeapGuard::new(HeapId::from_parts(0x7e57_0002, 1), 0)), offset, size, memory_types }
    }

    #[test]
    fn a_copy_of_another_memory_type_is_refused_its_slot() {
        let s = slot(0, 1 << 20, 0b0100);
        assert_eq!(fits(Some((1 << 16, 1 << 16, 0b0100)), &s), Ok(()));
        assert_eq!(fits(Some((1 << 16, 1 << 16, 0b0011)), &s), Err(Misfit::MemoryType { needs: 0b0011, laid_out: 0b0100 }));
    }

    #[test]
    fn a_copy_off_its_alignment_is_refused_its_slot() {
        let s = slot(0x1_0000, 1 << 20, 1);
        assert_eq!(fits(Some((0x1000, 0x1_0000, 1)), &s), Ok(()));
        assert_eq!(fits(Some((0x1000, 0x2_0000, 1)), &s), Err(Misfit::Alignment { offset: 0x1_0000, alignment: 0x2_0000 }));
        assert_eq!(fits(Some((0x1000, 0, 1)), &s), Err(Misfit::Alignment { offset: 0x1_0000, alignment: 0 }));
    }

    #[test]
    fn a_copy_larger_than_its_slot_is_refused_it() {
        let s = slot(0, 0x2_0000, 1);
        assert_eq!(fits(Some((0x2_0000, 0x1_0000, 1)), &s), Ok(()));
        assert_eq!(fits(Some((0x2_0001, 0x1_0000, 1)), &s), Err(Misfit::Size { needs: 0x2_0001, slot: 0x2_0000 }));
        assert_eq!(fits(None, &s), Err(Misfit::NoRequirements));
    }

    fn two_members(base: usize) -> BTreeMap<usize, Member> {
        let desc = buffer_desc(PAGE as u64);
        BTreeMap::from([
            (base, Member { object: 1, end: base + PAGE, desc, casts: Box::new([]) }),
            (base + PAGE, Member { object: 2, end: base + 2 * PAGE, desc, casts: Box::new([]) }),
        ])
    }

    #[test]
    fn lay_out_retries_when_generation_changes_during_layout_computation() {
        let base = 0x10_0000usize;
        let members = two_members(base);
        let generation = std::cell::Cell::new(10u64);
        let mut reads = 0usize;
        let mut req_calls = 0usize;
        let mut heap_sizes = Vec::new();
        let heap_id = HeapId::from_parts(0x7e57_0101, 1);

        let layout = lay_out_with(
            &members,
            (base, base + 2 * PAGE),
            1,
            |from, to| {
                assert_eq!((from, to), (base, base + 2 * PAGE));
                reads += 1;
                let g = generation.get();
                let pages = if g == 10 {
                    vec![(base, [1, 0]), (base + PAGE, [1, 0])]
                } else {
                    vec![(base, [1, 0]), (base + PAGE, [1, 1])]
                };
                Some((pages, g))
            },
            || Some(generation.get()),
            |_, _| {
                req_calls += 1;
                if req_calls == 1 {
                    generation.set(11);
                }
                Some((PAGE as u64, PAGE as u64, 1))
            },
            |_, _, size, _| {
                heap_sizes.push(size);
                Some(heap_id)
            },
        )
        .expect("recomputed layout after generation change");

        assert_eq!(reads, 2);
        assert_eq!(heap_sizes, vec![2 * PAGE as u64]);
        let a = layout.places[&base].offset;
        let b = layout.places[&(base + PAGE)].offset;
        assert_ne!(a, b, "recomputed layout must not publish stale overlapping offsets");
        assert!(!retired(heap_id));
        drop(layout);
        assert!(retired(heap_id));
    }

    #[test]
    fn lay_out_retires_stale_heap_and_retries_when_generation_changes_during_create_heap() {
        let base = 0x20_0000usize;
        let members = two_members(base);
        let generation = std::cell::Cell::new(20u64);
        let stale_heap = HeapId::from_parts(0x7e57_0201, 1);
        let fresh_heap = HeapId::from_parts(0x7e57_0202, 1);
        let mut heap_calls = 0usize;

        let layout = lay_out_with(
            &members,
            (base, base + 2 * PAGE),
            1,
            |_, _| {
                let g = generation.get();
                let pages = if g == 20 {
                    vec![(base, [2, 0]), (base + PAGE, [2, 0])]
                } else {
                    vec![(base, [2, 0]), (base + PAGE, [2, 1])]
                };
                Some((pages, g))
            },
            || Some(generation.get()),
            |_, _| Some((PAGE as u64, PAGE as u64, 1)),
            |_, _, size, _| {
                heap_calls += 1;
                if heap_calls == 1 {
                    assert_eq!(size, PAGE as u64);
                    generation.set(21);
                    Some(stale_heap)
                } else {
                    assert_eq!(size, 2 * PAGE as u64);
                    Some(fresh_heap)
                }
            },
        )
        .expect("layout recomputed after remap during create_heap");

        assert_eq!(heap_calls, 2);
        assert!(retired(stale_heap), "stale heap created before remap must be dropped");
        assert!(!retired(fresh_heap));
        assert_eq!(layout.heaps[0].id(), fresh_heap);
        assert_ne!(layout.places[&base].offset, layout.places[&(base + PAGE)].offset);
        drop(layout);
        assert!(retired(fresh_heap));
    }

    #[test]
    fn lay_out_returns_busy_and_retires_heaps_when_retries_exhaust() {
        let base = 0x30_0000usize;
        let members = two_members(base);
        let generation = std::cell::Cell::new(30u64);
        let mut created = Vec::new();

        let res = lay_out_with(
            &members,
            (base, base + 2 * PAGE),
            1,
            |_, _| Some((vec![(base, [3, 0]), (base + PAGE, [3, 0])], generation.get())),
            || Some(generation.get()),
            |_, _| Some((PAGE as u64, PAGE as u64, 1)),
            |_, _, _, _| {
                let id = HeapId::from_parts(0x7e57_0300 + created.len() as u32, 1);
                created.push(id);
                generation.set(generation.get() + 1);
                Some(id)
            },
        );

        assert!(matches!(res, Err(Why::Busy)));
        assert_eq!(created.len(), LAYOUT_RETRIES);
        for id in created {
            assert!(retired(id), "aborted attempt heap {id:?} must be retired");
        }
    }

    #[test]
    fn lay_out_returns_busy_and_retires_heap_when_post_heap_probe_is_busy() {
        let base = 0x40_0000usize;
        let members = two_members(base);
        let heap_id = HeapId::from_parts(0x7e57_0401, 1);
        let mut gen_probes = 0usize;

        let res = lay_out_with(
            &members,
            (base, base + 2 * PAGE),
            1,
            |_, _| Some((vec![(base, [4, 0]), (base + PAGE, [4, 0])], 40)),
            || {
                gen_probes += 1;
                if gen_probes == 1 { Some(40) } else { None }
            },
            |_, _| Some((PAGE as u64, PAGE as u64, 1)),
            |_, _, _, _| Some(heap_id),
        );

        assert!(matches!(res, Err(Why::Busy)));
        assert_eq!(gen_probes, 2);
        assert!(retired(heap_id), "heap must be retired when post-heap validation sees busy table");
    }

    #[test]
    fn place_retries_when_generation_changes_before_cache_publication() {
        let base = 0x50_0000usize;
        let range = (base, base + 2 * PAGE);
        let mut state = State {
            members: two_members(base),
            layouts: Vec::new(),
            refused: Vec::new(),
        };
        let desc = buffer_desc(PAGE as u64);
        let generation = std::cell::Cell::new(50u64);
        let stale_heap = HeapId::from_parts(0x7e57_0501, 1);
        let fresh_heap = HeapId::from_parts(0x7e57_0502, 1);
        let mut builds = 0usize;

        let got = place_in_state_with(
            &mut state,
            range,
            1,
            base + PAGE,
            &desc,
            || vec![range],
            || Some(generation.get()),
            |members, r, p| {
                builds += 1;
                let build_gen = generation.get();
                let (pages, heap_id) = if builds == 1 {
                    (vec![(base, [5, 0]), (base + PAGE, [5, 0])], stale_heap)
                } else {
                    (vec![(base, [5, 0]), (base + PAGE, [5, 1])], fresh_heap)
                };
                let layout = lay_out_with(
                    members,
                    r,
                    p,
                    |_, _| Some((pages.clone(), build_gen)),
                    || Some(build_gen),
                    |_, _| Some((PAGE as u64, PAGE as u64, 1)),
                    |_, _, _, _| Some(heap_id),
                )?;
                if builds == 1 {
                    generation.set(51);
                }
                Ok(layout)
            },
            |layout, p| Some(super::slot(layout, p)),
        )
        .expect("second build succeeds at publication boundary");

        assert_eq!(builds, 2);
        assert!(retired(stale_heap), "stale layout must not be published or leaked");
        assert!(!retired(fresh_heap));
        assert_eq!(got.heap.id(), fresh_heap);
        assert_eq!(state.layouts.len(), 1);
        assert_eq!(state.layouts[0].generation, 51);
        assert_ne!(
            state.layouts[0].places[&base].offset,
            state.layouts[0].places[&(base + PAGE)].offset,
        );
        drop(got);
        state.layouts.clear();
        assert!(retired(fresh_heap));
    }

    #[test]
    fn place_evicts_stale_cached_layout_on_generation_change_before_consumption() {
        let base = 0x60_0000usize;
        let range = (base, base + 2 * PAGE);
        let mut state = State {
            members: two_members(base),
            layouts: Vec::new(),
            refused: Vec::new(),
        };
        let desc = buffer_desc(PAGE as u64);
        let generation = std::cell::Cell::new(60u64);
        let heap1 = HeapId::from_parts(0x7e57_0601, 1);
        let heap2 = HeapId::from_parts(0x7e57_0602, 1);
        let mut builds = 0usize;

        let build = |members: &BTreeMap<usize, Member>, r: (usize, usize), p: u64, builds: &mut usize| {
            *builds += 1;
            let g = generation.get();
            let (pages, heap_id) = if g == 60 {
                (vec![(base, [6, 0]), (base + PAGE, [6, 0])], heap1)
            } else {
                (vec![(base, [6, 0]), (base + PAGE, [6, 1])], heap2)
            };
            lay_out_with(
                members,
                r,
                p,
                |_, _| Some((pages.clone(), g)),
                || Some(g),
                |_, _| Some((PAGE as u64, PAGE as u64, 1)),
                |_, _, _, _| Some(heap_id),
            )
        };

        let first = place_in_state_with(
            &mut state,
            range,
            1,
            base,
            &desc,
            || vec![range],
            || Some(generation.get()),
            |m, r, p| build(m, r, p, &mut builds),
            |layout, p| Some(super::slot(layout, p)),
        )
        .expect("initial layout published");
        assert_eq!(builds, 1);
        assert_eq!(first.heap.id(), heap1);
        drop(first);

        generation.set(61);
        let second = place_in_state_with(
            &mut state,
            range,
            1,
            base + PAGE,
            &desc,
            || vec![range],
            || Some(generation.get()),
            |m, r, p| build(m, r, p, &mut builds),
            |layout, p| Some(super::slot(layout, p)),
        )
        .expect("stale cached layout evicted and rebuilt");

        assert_eq!(builds, 2);
        assert!(retired(heap1), "evicted stale cached heap must retire");
        assert_eq!(second.heap.id(), heap2);
        assert_eq!(state.layouts.len(), 1);
        assert_eq!(state.layouts[0].generation, 61);
        assert_ne!(
            state.layouts[0].places[&base].offset,
            state.layouts[0].places[&(base + PAGE)].offset,
        );
        drop(second);
        state.layouts.clear();
        assert!(retired(heap2));
    }

    #[test]
    fn place_returns_none_and_does_not_publish_when_busy_at_publication() {
        let base = 0x70_0000usize;
        let range = (base, base + 2 * PAGE);
        let mut state = State {
            members: two_members(base),
            layouts: Vec::new(),
            refused: Vec::new(),
        };
        let desc = buffer_desc(PAGE as u64);
        let heap_id = HeapId::from_parts(0x7e57_0701, 1);

        let res = place_in_state_with(
            &mut state,
            range,
            1,
            base,
            &desc,
            || vec![range],
            || None,
            |members, r, p| {
                lay_out_with(
                    members,
                    r,
                    p,
                    |_, _| Some((vec![(base, [7, 0]), (base + PAGE, [7, 0])], 70)),
                    || Some(70),
                    |_, _| Some((PAGE as u64, PAGE as u64, 1)),
                    |_, _, _, _| Some(heap_id),
                )
            },
            |layout, p| Some(super::slot(layout, p)),
        );

        assert!(res.is_none());
        assert!(state.layouts.is_empty(), "busy publication must not cache layout");
        assert!(retired(heap_id), "unpublished layout heap must retire");
    }
}
