#[allow(unused_imports)]
use super::*;
use crate::packets::check::at as check;

impl Resource {
    pub(super) fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            // Not memory: what the object's GPU address answers.
            Backing::Handle(handle) => handle as *mut u8,
        }
    }
}

pub(super) fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

/// Before the title's own call makes a texture that answers for its address from then on, one the host writes ([`TARGETS_AT`]) or, with [`create_at_address`], any ([`ADDRESSED`]): if a packet may find another answer there ([`viewed`]), the title's lists that hold packets run first, so their views show what was there at the call. Whether they had to. Only in the title's call, with no lock of ours held; [`hand_out_resource`] is reached from decoding too. Whatever is made, a buffer or heap the title released there ends first; a texture has left the address ([`Resource::leaves_address`]).
pub(super) fn before_target(entry: viewed::Entry, desc: &ResourceDesc, at: u64) -> bool {
    crate::list::releases::make_room(at..at + footprint(desc).map_or(0, |info| info.size), entry.makes(desc));
    if desc.dimension == BUFFER || (entry != viewed::Entry::AtAddress && fills(desc)) {
        return false;
    }
    let found = viewed::found_at(at);
    viewed::created(entry, desc, at, found);
    if found.nothing() {
        return false;
    }
    crate::list::settle_all(crate::list::Cause::Target);
    true
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
pub(super) fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let resource = new_resource(desc, heap, heap_flags, backing, state, clear, casts);
    // The host copy waits for the texture's first use ([`Hosted`]).
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        viewed::stands(resource.data() as u64);
        if !fills(&desc) {
            let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
            targets.insert(resource.data() as u64, at);
            check::TARGETS.changed(resource.data() as u64, Some(standing(at)));
            drop(targets);
            object_changed(resource.data() as u64);
        }
    }
    // A buffer at a piece's address (`crate::pieces`) is no title buffer:
    // binds there are the piece's buffer's. Nor is one in fixed memory
    // (`crate::fixed`), whose one copy answers for all of it; the alias
    // pool keeps a book of its own.
    let at = resource.data() as u64;
    if desc.dimension == BUFFER {
        crate::fixed::alias::registered(std::ptr::from_ref::<Resource>(&resource) as usize, at, desc.width);
    }
    if desc.dimension == BUFFER && !crate::pieces::holds(at, desc.width) && !crate::fixed::holds(at, desc.width) {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// A resource of the layer's, not yet in any table and not handed out.
pub(super) fn new_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
) -> Box<Resource> {
    Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        host: Hosted {
            cell: ObjectCell::new(),
            made: std::sync::Mutex::new(None),
            made_ready: std::sync::atomic::AtomicBool::new(false),
            layout,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            refused: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            evented: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            locked: std::sync::atomic::AtomicBool::new(false),
            left: std::sync::atomic::AtomicBool::new(false),
            casts: casts.into(),
        },
    })
}

impl Resource {
    /// This texture leaves the tables that find one by the address of its memory, [`TARGETS_AT`] and [`ADDRESSED`], unless `stays`, asked with both locked: every lookup is before both that question and the leaving, or after both. Whether it left. What another texture has there stays. The change is told with both let go, as the creates do: told, it may end other textures ([`crate::reclaim`]), which lock the tables.
    pub(super) fn leaves_address(&self, stays: impl FnOnce() -> bool) -> bool {
        let (this, at) = (std::ptr::from_ref(self) as usize, self.data() as u64);
        let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        let mut addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        if stays() {
            return false;
        }
        let mut changed = false;
        if targets.get(&at) == Some(&this) {
            targets.remove(&at);
            check::TARGETS.changed(at, None);
            changed = true;
        }
        if let Some(objects) = addressed.get_mut(&at).filter(|objects| objects.contains(&this)) {
            objects.retain(|&object| object != this);
            check::OBJECTS.changed(at, objects.first().copied().map(standing));
            if objects.is_empty() {
                addressed.remove(&at);
                changed = true;
            }
        }
        drop((targets, addressed));
        if changed {
            object_changed(at);
        }
        true
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        self.host.cell.end();
        // Out of the table of textures first: whoever looks at the ones in
        // it does so under its lock.
        if self.desc.dimension != BUFFER {
            let listed = textures().remove(&(std::ptr::from_ref::<Resource>(self) as usize));
            crate::texevents::object_released(std::ptr::from_ref::<Resource>(self).cast());
            if !*self.host.left.get_mut() && self.leaves_address(|| false) && listed {
                viewed::stands_no_more(self.data() as u64);
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        *self.host.made_ready.get_mut() = false;
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault). (A staged
            // view of the texture not yet let go holds it too,
            // `crate::descriptor::stage`'s `Kept::texture`.)
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::debug!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset, or a staged view not yet let go, \
                     holds its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        if let Backing::Address(at) = self.backing {
            crate::poolheap::gone(std::ptr::from_ref::<Resource>(self) as usize, at as usize);
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::copyback::buffers::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER && !crate::areas::in_window(self.data() as u64) {
            crate::fixed::alias::unregistered(std::ptr::from_ref::<Resource>(self) as usize, self.data() as u64);
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
        // The title's last Release of an object at a loaded handle: the
        // object names the handle no longer (its host copy, the handle's
        // texture, was retired above with the lists that hold it).
        if let Backing::Handle(handle) = self.backing {
            crate::mips::object_gone(handle);
        }
    }
}

pub(crate) extern "win64" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    committed(viewed::Entry::Committed, heap, heap_flags, desc, crate::barriers::state_layout(state), clear, &[], iid, out)
}

/// [`create_committed`] with the title's castable formats (`casts`), a
/// texture in `layout` (a `D3D12_BARRIER_LAYOUT`).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(super) fn committed(
    entry: viewed::Entry,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    casts: &[u32],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::trace!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    before_target(entry, &desc, memory.ptr.as_ptr() as u64);
    let made = hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        layout,
        clear,
        casts,
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Committed);
    }
    made
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked. The
/// castable formats are kept for the host copy (`crate::formatviews`;
/// the title's calls read pass none: counted, the first said).
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "win64" fn create_committed3(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    _protected: This,
    castable_count: u32,
    castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let casts: &[u32] = if castable_count == 0 || castable.is_null() {
        &[]
    } else {
        // SAFETY: the title passes `castable_count` formats.
        unsafe { std::slice::from_raw_parts(castable, castable_count as usize) }
    };
    if !casts.is_empty() {
        crate::formatviews::add(crate::formatviews::N::TitleLists, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            // SAFETY: the title passes a description (null is tolerated).
            let desc = unsafe { desc.as_ref() }.copied();
            tracing::debug!(?desc, ?casts, "format views: the title made a committed resource with a castable list (said once; counted)");
        });
    }
    committed(viewed::Entry::Committed3, heap, heap_flags, desc, layout, clear, casts, iid, out)
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "win64" fn create_at_address(
    this: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    if crate::mips::is_handle(address) {
        return at_handle(address, desc, layout, clear, iid, out);
    }
    // A texture object of the title's in the streaming arena: in a
    // resource's chunk, where a loaded texture's object is at its handle,
    // it is counted (`crate::mips::arena_texture`).
    if !this.is_null() && desc.dimension != BUFFER && crate::pager::in_arena(address as usize, 1) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        crate::mips::arena_texture(address, false, &words);
    }
    tracing::trace!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    // (No device: ours, for a placed view that decoding looks up.)
    if !this.is_null() {
        before_target(viewed::Entry::AtAddress, &desc, address);
    }
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let made = hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        layout,
        clear,
        &[],
        iid,
        out,
    );
    // A member of the alias pool, if it lies there (`crate::poolheap`):
    // with its host copy's description, a buffer's as
    // `crate::shadow` makes the copy of memory the GPU owns.
    if made == S_OK && !this.is_null() && !out.is_null() {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        if desc.dimension == BUFFER {
            let size = desc.width.next_multiple_of(1 << 16);
            crate::poolheap::member(
                object,
                address as usize,
                (address + desc.width) as usize,
                crate::poolheap::buffer_desc(size),
                Box::default(),
            );
        } else if let Some(title) = footprint(&desc) {
            let d = host_desc(&desc);
            let (host, casting) = (to_abi_desc(&d), crate::formatviews::casting());
            let casts = if casting { crate::formatviews::casts_for(d.format, d.flags, d.sample_count, &[]) } else { Vec::new() };
            crate::poolheap::member(object, address as usize, (address + title.size) as usize, host, casts.into_boxed_slice());
        }
    }
    // The title's own texture objects at addresses (not those `texture_at`
    // makes, which pass no device): placed views of their memory are
    // theirs ([`object_at`]).
    if made == S_OK && !this.is_null() && desc.dimension != BUFFER {
        // SAFETY: on success the title's out pointer holds the resource.
        let object = unsafe { out.read() } as usize;
        let mut addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        let objects = addressed.entry(address).or_default();
        objects.push(object);
        check::OBJECTS.changed(address, objects.first().copied().map(standing));
        drop(addressed);
        object_changed(address);
        evented_from_creation(object as This, Creation::Address);
    }
    made
}
