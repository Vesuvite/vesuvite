#[allow(unused_imports)]
use super::*;
use crate::list::releases::{Keeps, Released};

/// Device method.
pub(crate) extern "win64" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title creates a view");
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "win64" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title creates a view");
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "win64" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title creates a view");
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "win64" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title creates a view");
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let resource = crate::resource::placed_desc_key(&resource);
        let desc = normalize_placed_desc(false, &desc);
        // A mip handle where the address was: the view of the handle's
        // texture (`crate::mips`; the title's view writers call it directly).
        if crate::mips::is_handle(u64::from(desc[10]) | u64::from(desc[11]) << 32) {
            crate::mips::view_of(&resource, &desc, handle, true);
            return;
        }
        let view = View::Placed(false, resource, desc);
        // Before anything here looks for a texture there.
        placed_view_named(&view);
        // A texture of `crate::texevents`: its levels go up now, and the record shows it once their copy is queued.
        if crate::texevents::takes(&view) {
            crate::texevents::placed(&view);
            if handle != 0 {
                event_record(handle, view);
            }
            return;
        }
        crate::texevents::left(&view);
        placed_record(handle, view);
    }
}

/// The record of `view`, a view of a mip handle (`crate::mips`), written at
/// the title slot `handle`, as a texture event's ([`event_record`]).
pub(crate) fn write_mip_view(handle: u64, view: View) {
    event_record(handle, view);
}

/// The record of a texture event's `view` (a placed texture of `crate::texevents`, [`create_placed_srv`], or a view of a mip handle, [`write_mip_view`]) written at the title slot `handle`: it shows the texture once its copy is queued (`cardrec`).
pub(super) fn event_record(handle: u64, view: View) {
    placed_view_named(&view);
    let key = key_for(&view);
    cardrec::write::view(handle, &view, key, |store| store());
}

/// Before a record of a view of placed memory is written, by either of its writers ([`event_record`], [`placed_record`]).
#[inline]
fn placed_view_named(view: &View) {
    if let View::Placed(_, resource, desc) = view {
        crate::resource::view_named(resource, desc);
    }
}

pub(crate) extern "win64" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title creates a view");
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let resource = crate::resource::placed_desc_key(&resource);
        let desc = normalize_placed_desc(true, &desc);
        placed_record(handle, View::Placed(true, resource, desc));
    }
}

/// [`record`] of a view of placed memory.
pub(super) fn placed_record(handle: u64, view: View) {
    placed_view_named(&view);
    record(handle, view);
}

/// Device method.
pub(crate) extern "win64" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "win64" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "win64" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title copies views");
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // The only writes into the title's persistent tables.
        let _writing = (kind == VIEWS_KIND).then(|| crate::tablefill::writing(dst, len));
        // Slot by slot, each write counted in its stripe ([`writing`]); from
        // the last slot back where the destination overlaps the source past
        // its start, as a copy of the whole range would.
        let back = dst > src && dst < src + len;
        for k in 0..u64::from(count) {
            let at = (if back { u64::from(count) - 1 - k } else { k }) * step;
            match kind {
                VIEWS_KIND => cardrec::write::copy_view(src + at, dst + at),
                SAMPLERS => cardrec::write::copy_sampler(src + at, dst + at),
                _ => {
                    let _writing = writing(dst + at);
                    // SAFETY: both ranges are descriptor slots the title owns.
                    unsafe { std::ptr::copy((src + at) as *const u8, (dst + at) as *mut u8, step as usize) };
                }
            }
        }
        if kind == VIEWS_KIND {
            (0..u64::from(count)).for_each(|i| made_for_picks(dst + i * step));
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let _zone = vesuvite_tracy::zone_fine!("views: the title copies views");
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// A target slot as the title's call passed it: the handle, and the view recorded there when it was read.
#[derive(Clone, Copy, Default)]
pub(crate) struct TargetRef {
    pub(crate) handle: u64,
    record: Option<RtvRecord>,
}

impl TargetRef {
    /// Reads the render target view recorded at `handle`, if one is.
    pub(crate) fn rtv(handle: u64) -> Self {
        Self { handle, record: tagged_record(handle, RTV_TAG) }
    }

    /// Reads the depth view recorded at `handle`, if one is.
    pub(crate) fn dsv(handle: u64) -> Self {
        Self { handle, record: tagged_record(handle, DSV_TAG) }
    }

    /// The recorded view, if it names a title resource.
    pub(crate) fn view(&self) -> Option<&RtvRecord> {
        self.record.as_ref().filter(|record| !record.resource.is_null())
    }

    /// The title resource the view names, if it names one.
    pub(crate) fn resource(&self) -> Option<This> {
        self.view().map(|record| record.resource)
    }

    /// Whether a view is recorded that names no resource.
    pub(crate) fn described_null(&self) -> bool {
        self.record.is_some_and(|record| record.resource.is_null())
    }

    /// The host image of the named resource, looked up now.
    pub(crate) fn image(&self) -> Option<vesuvite_gpu_abi::ImageId> {
        crate::resource::host_resource(self.resource()?)
    }

    pub(crate) fn host_rtv(&self) -> Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)> {
        Some((self.image()?, self.record?.desc()?))
    }

    pub(crate) fn host_dsv(&self) -> Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)> {
        Some((self.image()?, self.record?.depth_desc()?))
    }
}

pub(super) fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "win64" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap: created");
    let (start, memory) = if placed {
        crate::list::releases::make_room(placement.address..placement.address + size, crate::list::releases::Made { by: "create_descriptor_heap", what: "descriptor_heap" });
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
    });
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        shader_heaps_change(|heaps| heaps.push((start, start + size, at)));
        cardrec::shared::heap_made(desc.kind == SAMPLERS, start, desc.count);
    } else if desc.kind == VIEWS_KIND {
        cardrec::cpu_heaps::made(start, desc.count);
    }
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

pub(super) extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
impl object::Titles for Heap {
    /// In memory of the title's another heap may be made at its address ([`create_heap`] waits for its end); in ours none can.
    fn released(&self) -> Released {
        let size = increment(self.desc.kind).map_or(0, |i| u64::from(i) * u64::from(self.desc.count.max(1)));
        let at = if self.memory.is_none() { self.start..self.start + size } else { 0..0 };
        let ram = if self.memory.is_some() { size } else { 0 };
        Released { what: "descriptor_heap", at, keeps: Keeps { ram, card: 0 }, ..Released::default() }
    }

    /// No waiting packet reads a heap that no shader sees, and its records are written until their places end.
    fn let_go(&self) {
        self.places_end();
    }
}

pub(super) extern "win64" fn release(this: This) -> u32 {
    object::release_titles::<Heap>(this)
}
pub(super) extern "win64" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
pub(super) extern "win64" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
pub(super) static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};
