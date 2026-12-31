#[allow(unused_imports)]
use super::*;

impl Shadow {
    pub(crate) fn note_read_in(&self, flight: u64) {
        // Most lists of a submission hold the same copies: only the first writes the line all threads read.
        if self.read_in.load(Ordering::Acquire) < flight {
            self.read_in.fetch_max(flight, Ordering::Release);
        }
    }

    pub(crate) fn race_stats() -> (u64, u64) {
        (
            READ_RACE[0].swap(0, Ordering::Relaxed),
            READ_RACE[1].swap(0, Ordering::Relaxed),
        )
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer`, on the card at `gpu`, holds the pieces at addresses
    /// `[start, start + len)` (`start` on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: HostBuffer, gpu: u64, start: u64, len: u64) -> Shadow {
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.pieces = true;
        shadow
    }

    /// Whether this is one permanent buffer over a wide range of addresses:
    /// a buffer of pieces, or memory at the title's own address.
    pub(crate) fn permanent(&self) -> bool {
        self.pieces || self.fixed
    }

    /// The host copy object of title memory that is `buffer`'s own
    /// (`crate::fixed`): `[start, start + len)` on both sides, on the card
    /// at `card`. As [`Shadow::pieces`]: owned, with no page of it noted and
    /// not counted with the copies.
    pub(crate) fn fixed(buffer: HostBuffer, card: u64, start: u64, len: u64) -> Shadow {
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), card, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fixed = true;
        shadow
    }

    /// [`Shadow::fixed`] over memory the CPU has none of: only the card
    /// writes it. Any title buffer may start on any 64 KiB of it, so it has
    /// grids ([`Shadow::on_element`]); a title buffer's first line is one.
    /// `grids`: the buffers that show the bytes from that byte on, one for
    /// each grid of 12-byte elements but the buffer's own.
    pub(crate) fn card_only(self, grids: [(u64, HostBuffer); 2]) -> Shadow {
        let mut shadow = self.card_only_on_its_grid();
        shadow.lines = Some(Lines { under: Under::Given, lead: 0, bytes: shadow.len, made: Mutex::new(grids.to_vec()) });
        shadow
    }

    /// [`Shadow::fixed`] over memory the CPU has none of, in which every
    /// title buffer starts on the grid of 12-byte elements
    /// (`crate::areas`): no other buffer shows its bytes.
    pub(crate) fn card_only_on_its_grid(mut self) -> Shadow {
        self.card_only = true;
        self
    }

    /// Whether only the card has the memory ([`Shadow::card_only`]).
    pub(crate) fn only_the_card_has_it(&self) -> bool {
        self.card_only
    }

    /// Whether the title memory is the buffer's own ([`Shadow::fixed`]).
    pub(crate) fn at_title_address(&self) -> bool {
        self.fixed
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`): a buffer in the card's memory of the
    /// copy's size on 64 KiB, made zeroed, that no CPU maps. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed.
    pub(super) fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let (buffer, gpu, pool_heap) = {
            let backend = crate::backend::backend()?;
            let pooled = if window { None } else { crate::poolheap::buffer(start as usize, size) }
                .and_then(|slot| crate::poolheap::place_buffer(backend, &slot, size).map(|buffer| (buffer, slot.heap)));
            let (buffer, pool_heap) = match pooled {
                Some((buffer, heap)) => (buffer, Some(heap)),
                None => (backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, size, true, false).ok()?, None),
            };
            backend.set_buffer_debug_name(buffer, &format!("title memory {start:#x}+{len:#x}, the GPU's"));
            let gpu = backend.buffer_gpu_address(buffer);
            (buffer, gpu, pool_heap)
        };
        let mut shadow = Shadow::new_with_pool_heap(buffer, gpu, start, len, pool_heap);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.taken = !window && crate::regions::in_taken(start as usize, len as usize);
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if shadow.taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(size, Ordering::Relaxed);
            shadow.readback = crate::copyback::readbacks::of(start as usize, len as usize);
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// Whether the copy's bytes come by themselves, ahead of the submission that may read them, with no ask of a bind's ([`Shadow::refresh`]): a buffer object's in its class, a taken buffer's, and memory only the card writes. Not what has an answer of its own (the fed heap, pieces, fixed memory).
    pub(crate) fn fills_itself(&self) -> bool {
        self.owned && !self.fed && !self.pieces && !self.fixed
    }

    /// The buffer object whose copy this is, if it is one's.
    pub(crate) fn uploaded_object(&self) -> Option<&crate::bufobj::Object> {
        self.uploaded.as_deref()
    }

    /// Whether it is the copy of a buffer object that has left its class since: nothing goes up to it any more.
    pub(crate) fn left_class(&self) -> bool {
        self.uploaded.as_ref().is_some_and(|object| !object.in_class())
    }

    /// The title's graphics heap fed (`crate::heapfeed`): the buffer the
    /// backend made for it at start, at the title's own address
    /// (`vesuvite_gpu_abi::graphics_heap`), over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Both stay the backend's.
    /// An error for a title buffer that buffer is not of. Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    pub(crate) fn fed_copy(start: u64, len: u64) -> Result<Shadow, String> {
        use vesuvite_gpu_abi::graphics_heap::FED;
        let backend = crate::backend::backend().ok_or("no backend")?;
        let heap = backend.graphics_heap().filter(|heap| heap.is_of(start, len));
        let Some(heap) = heap else {
            let made = if backend.graphics_heap().is_some() { "" } else { " (and none was made)" };
            return Err(format!(
                "the title's graphics heap is at {start:#x}+{len:#x}, and its card memory was made at start for {:#x}+{:#x}{made}",
                FED.at, FED.len
            ));
        };
        let lead = backend.graphics_heap_lead().ok_or("the backend does not say where in its memory the title's graphics heap begins")?;
        if lead < LEAD || !lead.is_multiple_of(1 << 16) {
            return Err(format!("the title's graphics heap begins {lead:#x} bytes into its memory: views off its elements need {LEAD:#x} or more, in whole 64 KiB lines"));
        }
        backend.set_buffer_debug_name(
            heap.buffer,
            &format!("the title's graphics heap {start:#x}+{len:#x}, fed in the card's memory"),
        );
        let mut shadow = Shadow::new(heap.buffer, std::ptr::null_mut(), heap.card, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.lines = Some(Lines { under: Under::Heap(heap.memory), lead, bytes: FED.len, made: Mutex::new(Vec::new()) });
        Ok(shadow)
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap, and memory only the card
    /// has.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// Memory only the card has at a fixed address ([`Shadow::card_only`]) is
    /// the same with nothing below it: a title buffer there starts on a line,
    /// which is a grid for every view on an element of that buffer.
    ///
    /// The fed heap's copy is placed in a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), [`LEAD`] bytes up or more: the buffers from its other
    /// lines take no memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// A view in the copy's first lines has no line above the copy's start
    /// below it: its buffer starts in one of the two lines ([`LEAD`]) below the copy,
    /// whose bytes no view reads (a view begins in the copy). Every other
    /// copy is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Option<(HostBuffer, u64, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let from = grid_start(offset, element, lines.lead)?;
        let end = lines.lead + lines.bytes;
        if from >= end {
            return None;
        }
        let bytes = end - from;
        let at = lines.lead + offset - from;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            if let Under::Given = lines.under {
                crate::fixed::GRID_VIEWS.fetch_add(1, Ordering::Relaxed);
            }
            return Some((buffer.1.clone(), at, bytes));
        }
        let buffer = {
            let backend = crate::backend::backend()?;
            let made = match lines.under {
                Under::Heap(heap) => backend.create_placed_buffer(heap, from, bytes, true),
                Under::Given => Err(vesuvite_gpu_abi::BackendError::InvalidArgument("elements of 12 bytes are the only ones off a 64 KiB line".into())),
            };
            let buffer = made.unwrap_or_else(|e| crate::fixed::stop(&format!("title memory {:#x}: no buffer for {element}-byte elements at {address:#x}: {e}", self.start)));
            backend.set_buffer_debug_name(buffer, &format!("title memory {:#x} from {from:#x}, for typed views on an element", self.start));
            buffer
        };
        tracing::debug!(
            start = format_args!("{:#x}", self.start),
            from = format_args!("{from:#x}"),
            mb = bytes >> 20,
            element,
            "host copy: another buffer over its memory, for typed views on an element"
        );
        made.push((from, buffer.clone()));
        Some((buffer, at, bytes))
    }

    /// The buffer [`Self::on_element`] gave for such a view, and the offset of `address` in it; `None` if none was made. Makes nothing.
    pub(crate) fn element_made(&self, address: u64, element: u64) -> Option<(HostBuffer, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let from = grid_start(offset, element, lines.lead)?;
        let made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        made.iter().find(|m| m.0 == from).map(|m| (m.1.clone(), lines.lead + offset - from))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a buffer in the card's memory of the
    /// object's size on 64 KiB, made zeroed, that no CPU maps; counted
    /// apart from the copies of memory the GPU owns.
    pub(super) fn uploaded_copy(object: Arc<crate::bufobj::Object>) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        let arena = super::placed::make(&object);
        let (buffer, gpu) = match &arena {
            Some(arena) => (arena.buffer, arena.gpu),
            None => {
                let backend = crate::backend::backend()?;
                let buffer = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, size, true, false).ok()?;
                backend.set_buffer_debug_name(buffer, &format!("buffer object {start:#x}+{len:#x}, uploaded"));
                let gpu = backend.buffer_gpu_address(buffer);
                (buffer, gpu)
            }
        };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.uploaded = Some(object);
        shadow.arena = arena;
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        Some(shadow)
    }

    fn new_with_pool_heap(
        buffer: BufferId,
        gpu: u64,
        start: u64,
        len: u64,
        pool_heap: Option<Arc<crate::poolheap::HeapGuard>>,
    ) -> Shadow {
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, len);
        shadow.pool_heap = pool_heap;
        shadow
    }

    #[cfg(test)]
    pub(crate) fn placed_for_test(buffer: BufferId, heap: Arc<crate::poolheap::HeapGuard>) -> Shadow {
        let mut shadow = Shadow::new_with_pool_heap(buffer, 0, 0, 1 << 16, Some(heap));
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(1 << 16, Ordering::Relaxed);
        shadow
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    pub(super) fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }
}
