#[allow(unused_imports)]
use super::*;

/// The size of a [`Slab`]: prebuilt structures are ranges of it on 256 bytes, so one costs its own bytes and not a buffer of its own.
pub(super) const SLAB: u64 = 4 << 20;

/// A structure over this many bytes has a slab of its own, of its size: one over half a slab would leave the rest of it to smaller ones only.
pub(super) const SLAB_OWN: u64 = SLAB / 2;

/// Buffers made one after another that met streamed memory's range, at most, before the making is given up.
const ASIDE_MOST: usize = 16;

pub(super) static SLABS_MADE: AtomicU64 = AtomicU64::new(0);
pub(super) static SLABS_RELEASED: AtomicU64 = AtomicU64::new(0);
pub(super) static BUFFERS_ASIDE: AtomicU64 = AtomicU64::new(0);

/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to it, each in a range on 256 bytes ([`Lease`]).
pub(super) struct Slab {
    buf: OwnedBuffer,
    gpu: u64,
    pub(super) len: u64,
    free: Runs,
    /// Bytes leased, whether or not their ranges are free again yet.
    pub(super) used: u64,
}

/// The slabs by the order they were made in, which is the order a range is looked for in, and the ranges given back that the card may still use: (the submission that must have finished, slab, offset, bytes).
pub(super) struct Slabs {
    pub(super) by_id: BTreeMap<u64, Slab>,
    next: u64,
    pub(super) retired: VecDeque<(u64, u64, u64, u64)>,
}

impl Slabs {
    pub(super) const fn new() -> Self {
        Self { by_id: BTreeMap::new(), next: 0, retired: VecDeque::new() }
    }

    /// Ranges whose submission `done` has passed are free again.
    pub(super) fn sweep(&mut self, done: u64) {
        while self.retired.front().is_some_and(|&(v, ..)| v <= done) {
            let Some((_, id, at, len)) = self.retired.pop_front() else { break };
            if let Some(slab) = self.by_id.get_mut(&id) {
                slab.free.give(at, len);
            }
        }
    }

    /// A range of `len` bytes (on 256): in the first slab with room once the finished ranges are back, else in a new one `make` gives (buffer, card address) of the size asked; over [`SLAB_OWN`], a slab of its own.
    pub(super) fn take(&mut self, len: u64, done: u64, make: impl FnOnce(u64) -> Option<(OwnedBuffer, u64)>) -> Option<(u64, u64, OwnedBuffer, u64)> {
        self.sweep(done);
        let found = if len > SLAB_OWN { None } else { self.by_id.iter_mut().find_map(|(&id, s)| s.free.take(len).map(|at| (id, at))) };
        let (id, at) = match found {
            Some(f) => f,
            None => {
                let whole = if len > SLAB_OWN { len } else { SLAB };
                let (buf, gpu) = make(whole)?;
                let mut free = Runs::new(whole);
                let at = free.take(len)?;
                let id = self.next;
                self.next += 1;
                self.by_id.insert(id, Slab { buf, gpu, len: whole, free, used: 0 });
                SLABS_MADE.fetch_add(1, Ordering::Relaxed);
                (id, at)
            }
        };
        let slab = self.by_id.get_mut(&id)?;
        slab.used += len;
        Some((id, at, slab.buf.clone(), slab.gpu + at))
    }

    /// A lease's range is given back: free once submission `stamp` has finished; the slab whose last lease it was leaves, its buffer released by the host once the card is done with it.
    pub(super) fn give(&mut self, slab: u64, at: u64, len: u64, stamp: u64) -> Option<Slab> {
        let s = self.by_id.get_mut(&slab)?;
        s.used = s.used.saturating_sub(len);
        if s.used == 0 {
            SLABS_RELEASED.fetch_add(1, Ordering::Relaxed);
            return self.by_id.remove(&slab);
        }
        self.retired.push_back((stamp, slab, at, len));
        None
    }

    /// Slabs whose card range `meets`.
    fn meeting(&self, meets: impl Fn(u64, u64) -> bool) -> usize {
        self.by_id.values().filter(|s| meets(s.gpu, s.len)).count()
    }
}

static SLABS: Mutex<Slabs> = Mutex::new(Slabs::new());

fn lock(home: &Mutex<Slabs>) -> std::sync::MutexGuard<'_, Slabs> {
    home.lock().unwrap_or_else(|e| e.into_inner())
}

/// A prebuilt structure's range of a [`Slab`], held by its destination's [`Home`], the structures made in it, the top levels built while they were alive and the lists that hold any; dropped, its bytes are another's only once the submissions recorded before have run.
pub(super) struct Lease {
    home: &'static Mutex<Slabs>,
    slab: u64,
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) buf: OwnedBuffer,
    /// The range's card address.
    pub(super) gpu: u64,
}

impl Lease {
    /// A range for a structure of `size` bytes in the layer's slabs; `None` when no slab buffer could be made.
    pub(super) fn take(backend: &dyn vesuvite_gpu_abi::HostBackend, size: u64) -> Option<Arc<Lease>> {
        Self::take_in(&SLABS, size, crate::host::finished(), |whole| structure_buffer(backend, whole, "host ray tracing: prebuilt structures"))
    }

    pub(super) fn take_in(home: &'static Mutex<Slabs>, size: u64, done: u64, make: impl FnOnce(u64) -> Option<(OwnedBuffer, u64)>) -> Option<Arc<Lease>> {
        let len = size.max(1).next_multiple_of(256);
        let (slab, at, buf, gpu) = lock(home).take(len, done, make)?;
        Some(Arc::new(Lease { home, slab, at, len, buf, gpu }))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let stamp = crate::host::started().saturating_add(1);
        let emptied = lock(self.home).give(self.slab, self.at, self.len, stamp);
        drop(emptied);
    }
}

/// A device-local buffer of `size` bytes for structures, with its card address, whose card range does not meet streamed memory's ([`crate::pager::meets_window`]): one that does is kept aside until another is made, then destroyed, so the next is not the same range again. `None` when no buffer could be made, or every one tried met the range.
pub(super) fn structure_buffer(backend: &dyn vesuvite_gpu_abi::HostBackend, size: u64, name: &str) -> Option<(OwnedBuffer, u64)> {
    let mut aside = Vec::new();
    let made = loop {
        let Ok(buf) = backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, size, true, true) else { break None };
        let gpu = backend.buffer_gpu_address(buf);
        if !crate::pager::meets_window(gpu, size) {
            break Some((buf, gpu));
        }
        BUFFERS_ASIDE.fetch_add(1, Ordering::Relaxed);
        if aside.len() >= ASIDE_MOST {
            backend.destroy_buffer(buf);
            tracing::warn!(tries = ASIDE_MOST + 1, size, "host ray tracing: every structure buffer made met streamed memory's address range; none is made");
            break None;
        }
        aside.push(buf);
    };
    for buf in aside {
        backend.destroy_buffer(buf);
    }
    let (buf, gpu) = made?;
    backend.set_buffer_debug_name(buf, name);
    Some((OwnedBuffer::new(buf), gpu))
}

/// The layer's slabs whose card range `meets`.
pub(super) fn meeting(meets: impl Fn(u64, u64) -> bool) -> usize {
    lock(&SLABS).meeting(meets)
}
