#[allow(unused_imports)]
use super::*;

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
pub(super) static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// The first level its last event showed.
    pub(super) first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::DEPTH],
}

pub(super) const ADDR_SHARDS: usize = 64;

#[inline]
pub(super) fn addr_shard_idx(address: u64) -> usize {
    let h = (address ^ (address >> 12) ^ (address >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> 58) as usize) & (ADDR_SHARDS - 1)
}

#[repr(align(64))]
pub(super) struct Padded<T>(pub(super) T);

#[derive(Default)]
pub(super) struct AddrShard {
    pub(super) entries: crate::host::FastMap<u64, Entry>,
    pub(super) ordered_entries: BTreeSet<u64>,
    pub(super) waiting: crate::host::FastMap<u64, Vec<Entry>>,
}

impl AddrShard {
    pub(super) fn insert_entry(&mut self, address: u64, entry: Entry) -> Option<Entry> {
        self.ordered_entries.insert(address);
        self.entries.insert(address, entry)
    }

    pub(super) fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            self.ordered_entries.remove(&address);
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    pub(super) fn find(&self, view: &View) -> Found {
        let View::Placed(false, resource, desc) = view else { return Found::none(Miss::Other, None) };
        let address = address(desc);
        if address == 0 {
            return Found::none(Miss::NoMemory, None);
        }
        let key = crate::resource::placed_desc_key(resource);
        let e = match self.entries.get(&address) {
            Some(e) if e.key == key => e,
            Some(_) => return Found::none(Miss::Other, Some(NO_TEXTURE_OTHER)),
            None if crate::mips::is_handle(address) => return Found::none(Miss::Creation, Some(CREATION_NULL)),
            None => return Found::none(Miss::NoEntry, Some(NO_TEXTURE_NONE)),
        };
        let clamped = e.first != crate::resource::first_mip(desc);
        let Ok(mut words) = <[u32; 10]>::try_from(&desc[..10]) else {
            return Found { texture: Err(Miss::Other), miss: None, clamped };
        };
        if e.shape.held > 0 && !from_level(&mut words, e.shape.base, e.shape.held, e.shape.levels) {
            return Found { texture: Err(Miss::Other), miss: Some(NO_TEXTURE_OTHER), clamped };
        }
        Found { texture: Ok((e.hosted.clone(), words)), miss: None, clamped }
    }
}

pub(super) struct AddrBucket {
    pub(super) lock: RwLock<AddrShard>,
    pub(super) queued_uploads: AtomicU32,
}

impl Default for AddrBucket {
    fn default() -> Self {
        Self { lock: RwLock::new(AddrShard::default()), queued_uploads: AtomicU32::new(0) }
    }
}

// Lock order: EVENT -> AddrBucket -> QUEUE/DOUBTED.
pub(super) struct ShardedRegistry {
    pub(super) addrs: Box<[Padded<AddrBucket>]>,
    #[cfg(feature = "diagnostics")]
    pub(super) cursor: Mutex<(usize, u64)>,
}

impl ShardedRegistry {
    pub(super) fn new() -> Self {
        Self {
            addrs: (0..ADDR_SHARDS).map(|_| Padded(AddrBucket::default())).collect::<Vec<_>>().into_boxed_slice(),
            #[cfg(feature = "diagnostics")]
            cursor: Mutex::new((0, 0)),
        }
    }

    #[inline]
    pub(super) fn addr_bucket(&self, address: u64) -> &AddrBucket {
        &self.addrs[addr_shard_idx(address)].0
    }

    pub(super) fn unplace(&self, address: u64) {
        let mut shard = self.addr_bucket(address).lock.write().unwrap_or_else(|e| e.into_inner());
        shard.remove_entry(address);
        drop(shard);
    }

    /// Takes `hosted` out as the entry at `address`, where the first texture waiting behind it is the entry then, or from among those waiting; whether it was there.
    pub(super) fn forget_texture(&self, address: u64, hosted: &Arc<Hosted>) -> bool {
        let mut shard = self.addr_bucket(address).lock.write().unwrap_or_else(|e| e.into_inner());
        // (An event since put a copy into it on the way.)
        if hosted.queued.load(Relaxed) != 0 {
            return false;
        }
        let its = |e: &Entry| Arc::ptr_eq(&e.hosted, hosted);
        if shard.entries.get(&address).is_some_and(its) {
            let mut waiting = shard.waiting.remove(&address).unwrap_or_default();
            shard.remove_entry(address);
            if !waiting.is_empty() {
                let next = waiting.remove(0);
                shard.insert_entry(address, next);
            }
            if !waiting.is_empty() {
                shard.waiting.insert(address, waiting);
            }
            return true;
        }
        let Some(waiting) = shard.waiting.get_mut(&address) else { return false };
        let Some(at) = waiting.iter().position(its) else { return false };
        waiting.remove(at).hosted.leave();
        if waiting.is_empty() {
            shard.waiting.remove(&address);
        }
        true
    }

    pub(super) fn lookup(&self, view: &View) -> Found {
        let View::Placed(false, _, desc) = view else { return Found::none(Miss::Other, None) };
        let addr = address(desc);
        if addr == 0 {
            return Found::none(Miss::NoMemory, None);
        }
        let shard = self.addr_bucket(addr).lock.read().unwrap_or_else(|e| e.into_inner());
        shard.find(view)
    }

    pub(super) fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let mut best_before: Option<(u64, bool)> = None;
        let mut in_range = Vec::new();
        for bucket in self.addrs.iter() {
            let shard = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
            if shard.ordered_entries.is_empty() {
                continue;
            }
            if let Some(&a) = shard.ordered_entries.range(..start).next_back()
                && best_before.is_none_or(|(b, _)| a > b)
            {
                let meets = shard.entries.get(&a).is_some_and(|e| e.shape.meets(a, start, end));
                best_before = Some((a, meets));
            }
            in_range.extend(shard.ordered_entries.range(start..end).copied());
        }
        let mut out = Vec::with_capacity(in_range.len() + 1);
        if let Some((a, true)) = best_before {
            out.push(a);
        }
        out.extend(in_range);
        out
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn prev_entry_meets(&self, start: u64, end: u64) -> bool {
        let mut best: Option<(u64, bool)> = None;
        for bucket in self.addrs.iter() {
            let shard = bucket.0.lock.read().unwrap_or_else(|e| e.into_inner());
            if let Some(&a) = shard.ordered_entries.range(..start).next_back()
                && best.is_none_or(|(b, _)| a > b)
            {
                let meets = shard.entries.get(&a).is_some_and(|e| e.shape.meets(a, start, end));
                best = Some((a, meets));
            }
        }
        best.is_some_and(|(_, meets)| meets)
    }

    /// Takes the entries that start in `[start, end)` out of shard `s`; with uploads of the shard queued, `drop_queued` runs under its lock.
    pub(super) fn evict_shard(&self, s: usize, start: u64, end: u64, drop_queued: impl FnOnce()) -> Vec<u64> {
        let bucket = &self.addrs[s].0;
        {
            let shard = bucket.lock.read().unwrap_or_else(|e| e.into_inner());
            let has_entry = !shard.ordered_entries.is_empty() && shard.ordered_entries.range(start..end).next().is_some();
            if !has_entry && bucket.queued_uploads.load(Ordering::Acquire) == 0 {
                return Vec::new();
            }
        }
        let mut shard = bucket.lock.write().unwrap_or_else(|e| e.into_inner());
        let gone: Vec<u64> = if shard.ordered_entries.is_empty() {
            Vec::new()
        } else {
            shard.ordered_entries.range(start..end).copied().collect()
        };
        for &a in &gone {
            shard.remove_entry(a);
        }
        if bucket.queued_uploads.load(Ordering::Acquire) > 0 {
            drop_queued();
        }
        gone
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn entry_count(&self) -> usize {
        self.addrs.iter().map(|b| b.0.lock.read().unwrap_or_else(|e| e.into_inner()).entries.len()).sum()
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn waiting_count(&self) -> usize {
        self.addrs
            .iter()
            .map(|b| b.0.lock.read().unwrap_or_else(|e| e.into_inner()).waiting.values().map(Vec::len).sum::<usize>())
            .sum()
    }
}

pub(super) static REGISTRY: OnceLock<ShardedRegistry> = OnceLock::new();

pub(super) fn registry() -> &'static ShardedRegistry {
    REGISTRY.get_or_init(ShardedRegistry::new)
}
