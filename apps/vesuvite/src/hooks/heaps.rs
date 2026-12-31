use std::sync::atomic::{AtomicUsize, Ordering};

use vesuvite_loader::PatchOp;

use super::budgets::detour_op;
use super::manifest::{self, Absent, HookState};

/// The write-combined heap's size given to the title in place of the
/// console's: the most its allocator's u32 offsets hold, on the heap's
/// 2 MiB pages.
const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's pages given to the title in place of the console's
/// (2 GiB): the title turns the count into bytes in 32 bits.
const ALIAS_PAGES: u32 = 0x8000;

/// `xmem_extheap_alloc_vfn` and `xmem_extheap_free_vfn` as they were.
static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_FREE: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_SIZE_OF: AtomicUsize = AtomicUsize::new(0);
/// The class's function that cuts a heap from its end, never detoured.
static WC_HEAP_CUT: AtomicUsize = AtomicUsize::new(0);

/// Cuts the areas' addresses (`vesuvite_gpu::areas`) from the write-combined heap's end, ahead of its first allocation: false for another allocator, or with no areas.
fn cut_areas(allocator: u64) -> bool {
    static CUT: std::sync::Once = std::sync::Once::new();
    let Some((size, align)) = vesuvite_hle::areas::to_cut(allocator as usize) else { return false };
    CUT.call_once(|| {
        // SAFETY: the title's function (its entry was compared), with the arguments its class passes it.
        let cut: extern "win64" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(WC_HEAP_CUT.load(Ordering::Acquire)) };
        vesuvite_hle::areas::cut(cut(allocator, size, align));
    });
    true
}

/// In place of `xmem_extheap_alloc_vfn(allocator, size, align)`: the
/// function as it was, then the pages of what it handed out are committed
/// if the allocator is the write-combined heap's (`vesuvite_gpu::wcdemand`).
/// A buffer whose kind is known gets its memory from an area instead.
extern "win64" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    if cut_areas(allocator)
        && let Some(at) = vesuvite_hle::areas::allocate(size, align)
    {
        return at;
    }
    // SAFETY: the function as it was, with its arguments.
    let original: extern "win64" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    vesuvite_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize);
    at
}

/// In place of `xmem_extheap_free_vfn(allocator, address)`: the pages only
/// this allocation holds are given back, then the function as it was.
extern "win64" fn wc_heap_free(allocator: u64, at: u64) -> u64 {
    if vesuvite_hle::areas::freed(at) {
        return 0;
    }
    vesuvite_hle::wcdemand::freeing(allocator as usize, at as usize);
    // SAFETY: the function as it was, with its arguments; its `rax` is passed back.
    let original: extern "win64" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_FREE.load(Ordering::Acquire)) };
    original(allocator, at)
}

/// In place of entry 9 of the class, `size_of(allocator, address)`: the
/// title's own books hold nothing of an area's buffers.
extern "win64" fn wc_heap_size_of(allocator: u64, at: u64) -> u64 {
    if let Some(size) = vesuvite_hle::areas::size_of(at) {
        return size;
    }
    // SAFETY: the function as it was, with its arguments.
    let original: extern "win64" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_SIZE_OF.load(Ordering::Acquire)) };
    original(allocator, at)
}

/// Gives the title's write-combined heap and its alias pool room past the
/// console's (`vesuvite_game::hooks::Capacities`), in the image at `base`,
/// if it is a build we have them for. Both are sized for the console's
/// memory, by the model the title sees, and the title stops at a break
/// when its render targets do not fit: at the render sizes and quality
/// options this host is given they do not (the pool's placer wanted 811
/// and 1293 MiB of its 710; the heap had no range for a target of the
/// output's size). Here neither size is memory: the heap is a reservation
/// committed as the title allocates from it (`vesuvite_gpu::wcdemand`), and
/// the pool's pages are a section never committed, its targets and buffers
/// on the card only (`vesuvite_gpu::regions`).
///
/// The pool's page numbers lie in a table in the image with room for 1 GiB
/// of pages, so the table moves to memory of ours near the image and the
/// four instructions that address it are aimed there; without that the
/// pool keeps the console's size. Call before the title runs.
pub fn capacities(blake3_hex: &str, base: usize) {
    let Some(c) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.capacities.as_ref()) else {
        tracing::warn!("hook: none for this build (capacities): the write-combined heap and the alias pool are the console's");
        manifest::record("wc_heap", HookState::Absent(Absent::NotThisBuild));
        manifest::record("alias_pool", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    vesuvite_hle::title_wc_heap(base + c.wc_heap_allocator);
    wc_heap_capacity(c, base);
    alias_pool_capacity(c, base);
}

/// The write-combined heap's three entries detoured and its size rows patched, all or none: the heap is committed as it is used, or it stays the title's own commit at the console's size.
fn wc_heap_capacity(c: &vesuvite_game::hooks::Capacities, base: usize) {
    let entries = [
        (c.wc_heap_alloc, wc_heap_alloc as *const () as usize, &WC_HEAP_ALLOC),
        (c.wc_heap_free, wc_heap_free as *const () as usize, &WC_HEAP_FREE),
        (c.wc_heap_size_of, wc_heap_size_of as *const () as usize, &WC_HEAP_SIZE_OF),
    ];
    let cut = base + c.wc_heap_cut.rva;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`.
    if unsafe { std::slice::from_raw_parts(cut as *const u8, c.wc_heap_cut.entry.len()) } != c.wc_heap_cut.entry {
        let why = format!("title+{:#x} is not the function that cuts a heap from its end", c.wc_heap_cut.rva);
        tracing::error!("hook: write-combined heap not placed: {why}; it stays the console's, and no buffer lies in an area");
        manifest::record("wc_heap", HookState::Absent(Absent::Refused(why)));
        return;
    }
    WC_HEAP_CUT.store(cut, Ordering::Release);
    let console_sizes: Vec<[u8; 8]> = c.wc_heap.iter().map(|&(_, size)| size.to_le_bytes()).collect();
    let title_size = WC_HEAP.to_le_bytes();
    let detours = entries.iter().map(|&(f, hook, original)| PatchOp::Detour {
        target: base + f.rva,
        displaced: f.entry,
        rip_relative: f.rip_relative,
        hook,
        original,
    });
    let sizes = c.wc_heap.iter().zip(&console_sizes).map(|(&(rva, _), old)| PatchOp::Patch {
        target: base + rva,
        old,
        new: &title_size,
    });
    let ops: Vec<PatchOp> = detours.chain(sizes).collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::wcdemand::arm(base + c.wc_heap_allocator);
            tracing::debug!(
                "hook: write-combined heap of {WC_HEAP:#x} bytes in {} rows of the title's sizes, committed as the title allocates from it",
                c.wc_heap.len()
            );
        }
        Err(e) => tracing::warn!("hook: write-combined heap not placed: {e}; it stays the console's"),
    }
    manifest::record_result("wc_heap", res);
}

/// The alias pool's page table moved to memory of ours and its page counts raised, all or none: the page allocation fills the table the placer reads.
fn alias_pool_capacity(c: &vesuvite_game::hooks::Capacities, base: usize) {
    let table = match vesuvite_loader::near_data(base + c.alias_page_table, ALIAS_PAGES as usize * 8) {
        Ok(table) => table,
        Err(e) => {
            tracing::warn!("hook: alias pool not enlarged: {e}");
            manifest::record("alias_pool", HookState::Absent(Absent::Refused(e.to_string())));
            return;
        }
    };
    let lea = |rva: usize, head: [u8; 3], to: usize| -> Option<[u8; 7]> {
        let disp = i32::try_from(to as i64 - (base + rva + 7) as i64).ok()?;
        let mut code = [0u8; 7];
        code[..3].copy_from_slice(&head);
        code[3..].copy_from_slice(&disp.to_le_bytes());
        Some(code)
    };
    let image = base + c.alias_page_table;
    let mut uses = Vec::with_capacity(c.alias_page_table_uses.len());
    for &(rva, head) in &c.alias_page_table_uses {
        let (Some(old), Some(new)) = (lea(rva, head, image), lea(rva, head, table)) else {
            tracing::warn!("hook: alias pool not enlarged: its page table's use at title+{rva:#x}: the table of ours is out of reach");
            manifest::record("alias_pool", HookState::Absent(Absent::Refused("the table of ours is out of reach".to_owned())));
            return;
        };
        uses.push((rva, old, new));
    }
    let code = |opcode: u8, n: u32| {
        let mut code = [opcode; 5];
        code[1..].copy_from_slice(&n.to_le_bytes());
        code
    };
    let counts: Vec<(usize, [u8; 5], [u8; 5])> =
        c.alias_pages.iter().map(|&(rva, opcode, count)| (rva, code(opcode, count), code(opcode, ALIAS_PAGES))).collect();
    let table_uses = uses.iter().map(|(rva, old, new)| PatchOp::Patch { target: base + rva, old, new });
    let page_counts = counts.iter().map(|(rva, old, new)| PatchOp::Patch { target: base + rva, old, new });
    let ops: Vec<PatchOp> = table_uses.chain(page_counts).collect();
    if ops.is_empty() {
        manifest::record("alias_pool", HookState::Absent(Absent::NotThisBuild));
        return;
    }
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            if !counts.is_empty() {
                vesuvite_hle::alias_pool_pages(ALIAS_PAGES as usize);
            }
            tracing::debug!(
                "hook: alias pool of {ALIAS_PAGES:#x} pages ({} MiB) in {} console models' counts, its page table moved to {table:#x}",
                ALIAS_PAGES as usize >> 4,
                counts.len()
            );
        }
        Err(e) => tracing::warn!("hook: alias pool not enlarged: {e}"),
    }
    manifest::record_result("alias_pool", res);
}

/// The title's functions as they were, for the write-combined heap's
/// detours below.
#[cfg(feature = "diagnostics")]
static RING_LOCK: AtomicUsize = AtomicUsize::new(0);
static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
static RING_FILL: AtomicUsize = AtomicUsize::new(0);
static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);
/// The functions that make rings whose members are taken, as they were.
static TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The functions that make rings whose members are buffer objects, as they
/// were.
static OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
/// The open-lock diagnostic's rings: where their globals are, and their
/// offsets in the image (their names).
#[cfg(feature = "diagnostics")]
static WATCHED_RINGS: [(AtomicUsize, AtomicUsize); 2] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 2];

/// A title buffer's fields the write-combined heap's events need, as
/// `vesuvite_game::hooks::WcHeapWrites` lays them out, and its bind flags
/// (+0xE, two bytes) for the diagnostics.
///
/// # Safety
/// `resource` is a resource object the title passed to one of its
/// functions, alive for the call.
pub(crate) unsafe fn resource_at(resource: *const u8) -> vesuvite_hle::wcheap::Resource {
    // SAFETY: by the contract, the object's header.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        vesuvite_hle::wcheap::Resource {
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
        }
    }
}

/// A title lock as it is now (`rage_tex_lock`).
///
/// # Safety
/// `lock` is a lock the title passed to one of its functions, alive for
/// the call; its resource, if not null, is alive too.
pub(crate) unsafe fn lock_at(lock: *const u8) -> vesuvite_hle::wcheap::Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        vesuvite_hle::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

/// In place of `gbuf_ring_lock_write(ring, lock) -> bool` (diagnostics
/// builds): the function (which ends in `tex_lock`, told above), then a
/// lock of a watched ring is told to the open-lock diagnostic.
#[cfg(feature = "diagnostics")]
extern "win64" fn ring_locked(ring: usize, lock: *mut u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "win64" fn(usize, *mut u8) -> u64 =
        unsafe { std::mem::transmute(RING_LOCK.load(Ordering::Acquire)) };
    let result = original(ring, lock);
    if result & 0xff != 0 {
        watched_ring_locked(ring, lock);
    }
    result
}

/// A ring lock that succeeded, if the ring is one the open-lock
/// diagnostic watches: its member locked, its members and its counter.
#[cfg(feature = "diagnostics")]
fn watched_ring_locked(ring: usize, lock: *const u8) {
    for (global, name) in &WATCHED_RINGS {
        let global = global.load(Ordering::Relaxed);
        // SAFETY: the title's global, eight bytes in its mapped image.
        if global == 0 || unsafe { (global as *const usize).read_volatile() } != ring {
            continue;
        }
        // SAFETY: the ring the title locked and the lock it passed, alive
        // for this call (`rage_gpu_buffer_ring`: members +0, flags +0x18,
        // counter +0x20; the lock's resource +0x30; a member's memory
        // +0x18).
        unsafe {
            let ring_at = ring as *const u8;
            let count: u8 = if ring_at.add(0x18).cast::<u32>().read_unaligned() & 2 != 0 { 3 } else { 2 };
            let resource = lock.add(0x30).cast::<usize>().read_unaligned();
            let mut members = [0usize; 3];
            let mut member = None;
            for i in 0..count as usize {
                let buffer = ring_at.add(8 * i).cast::<usize>().read_unaligned();
                if buffer != 0 {
                    members[i] = (buffer as *const u8).add(0x18).cast::<usize>().read_unaligned();
                }
                if buffer == resource {
                    member = Some(i as u8);
                }
            }
            let counter = ring_at.add(0x20).cast::<u64>().read_unaligned();
            vesuvite_hle::wcheap::watched_ring_locked(name.load(Ordering::Relaxed), ring, member, members, count, counter);
        }
        return;
    }
}

/// In place of `tex_unlock(lock)`: the end of the write window is told,
/// then the function runs with the lock's mode left for the Unmap it makes
/// (the texture events take it there: `tex_lock` never passes the mode to
/// the API), and the mode is taken back after it.
extern "win64" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` is passed back as it comes.
    let original: extern "win64" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    // SAFETY: the lock the title passed, alive for this call.
    let l = unsafe { lock_at(lock) };
    vesuvite_hle::wcheap::unlocking(l);
    vesuvite_hle::texevents::unlocking(Some(l.mode));
    let result = original(lock);
    vesuvite_hle::texevents::unlocking(None);
    result
}

/// In place of `gbuf_release(buffer)`: a buffer on borrowed memory is told
/// released (one that owns its memory is told by `gbuf_release_parts`,
/// which this calls) and a buffer over streamed memory ended, its piece
/// with it (`vesuvite_gpu::pieces`: this is where the title ends a buffer
/// object's resource, from every class's destructor and for an object it
/// makes again); then the function runs.
extern "win64" fn buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "win64" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    // SAFETY: the buffer the title passed, alive for this call.
    let resource = unsafe { resource_at(buffer) };
    vesuvite_hle::pieces::ended(buffer as usize, resource.memory);
    vesuvite_hle::wcheap::buffer_releasing(resource);
    original(buffer)
}

/// In place of `gbuf_ring_fill(ring, flags, factory) -> bool`: the buffers
/// created while it runs on this thread are ring members.
extern "win64" fn ring_filled(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: as above, three arguments; `rax` passed back.
    let original: extern "win64" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { std::mem::transmute(RING_FILL.load(Ordering::Acquire)) };
    vesuvite_hle::wcheap::ring_filling(true);
    let result = original(ring, flags, factory);
    vesuvite_hle::wcheap::ring_filling(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// taken (at most three arguments; the four argument registers are passed
/// as found): the ring members made while it runs on this thread are the
/// GPU's.
extern "win64" fn taken_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TAKEN_RINGS[N].load(Ordering::Acquire)) };
    vesuvite_hle::wcheap::taken_rings_making(true);
    let result = original(a, b, c, d);
    vesuvite_hle::wcheap::taken_rings_making(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// buffer objects despite their bind (at most three arguments; the four
/// argument registers are passed as found): the ring members made while it
/// runs on this thread are in the CPU-written class.
extern "win64" fn object_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(OBJECT_RINGS[N].load(Ordering::Acquire)) };
    vesuvite_hle::wcheap::object_rings_making(true);
    let result = original(a, b, c, d);
    vesuvite_hle::wcheap::object_rings_making(false);
    result
}

/// In place of `gbuf_release_parts(parts)`: the buffer's memory is told
/// released, then the function gives it back.
extern "win64" fn buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "win64" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    // SAFETY: the parts record the title passed, alive for this call.
    let (memory, cpu_kind) =
        unsafe { (parts.add(0x18).cast::<u64>().read_unaligned() as usize, parts.add(0x10).read()) };
    vesuvite_hle::wcheap::released(memory, cpu_kind);
    original(parts)
}

/// Detours the write-combined heap's write windows (`gbuf_ring_lock_write`,
/// `tex_unlock`) and its buffers' release in the image at `base`, if it is
/// a build we have them for, and has the replacements of `tex_lock` and
/// `gbuf_create_resource` tell their events (`crate::pieces`): what they
/// say makes buffers there final for the host copies
/// (`vesuvite_gpu::wcheap`). Call before the title runs.
pub fn wcheap_final(blake3_hex: &str, base: usize) {
    let Some(writes) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.wcheap) else {
        tracing::warn!("hook: none for this build (write-combined heap): nothing in the write-combined heap is final");
        for feature in WCHEAP_FEATURES {
            manifest::record(feature, HookState::Absent(Absent::NotThisBuild));
        }
        return;
    };
    if !wcheap_ends(&writes, base) {
        for feature in &WCHEAP_FEATURES[1..] {
            manifest::record(feature, HookState::Absent(Absent::Refused("the write windows' hooks are not placed".to_owned())));
        }
        return;
    }
    wcheap_rings(&writes, base);
    let watched = &writes.watched_rings;
    vesuvite_hle::wcheap::watch_rings(vesuvite_hle::wcheap::RingWatch {
        tls_index: vesuvite_loader::title_tls_index(),
        flags_at: watched.thread_flags,
        flags_mask: watched.thread_mask,
        live_counter: base + watched.live_counter,
        snapshot_counter: base + watched.snapshot_counter,
    });
    #[cfg(feature = "diagnostics")]
    wcheap_ring_lock(&writes, base);
    wcheap_release(&writes, base);
}

/// The features `wcheap_final` records, the write windows' ends first.
#[cfg(feature = "diagnostics")]
const WCHEAP_FEATURES: [&str; 4] = ["wcheap_final", "wcheap_rings", "wcheap_ring_lock", "wcheap_release"];
#[cfg(not(feature = "diagnostics"))]
const WCHEAP_FEATURES: [&str; 3] = ["wcheap_final", "wcheap_rings", "wcheap_release"];

/// The release (without it a range would stay final over memory handed to another owner), the unlock and the ring fill, all or none: what is placed makes nothing final without what follows it, and without the ring fill a ring member could not be told apart from a buffer the GPU is given.
fn wcheap_ends(writes: &vesuvite_game::hooks::WcHeapWrites, base: usize) -> bool {
    let detours = [
        ("gbuf_release_parts", &writes.release, buffer_parts_released as *const () as usize, &RELEASE_PARTS),
        ("tex_unlock", &writes.unlock, tex_unlocking as *const () as usize, &TEX_UNLOCK),
        ("gbuf_ring_fill", &writes.ring_fill, ring_filled as *const () as usize, &RING_FILL),
    ];
    let ops: Vec<PatchOp> = detours.iter().map(|&(_, f, hook, original)| detour_op(base, f, hook, original)).collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for (name, f, ..) in &detours {
                tracing::debug!("hook: {name} at title+{:#x} (write-combined heap)", f.rva);
            }
            crate::pieces::wcheap_hooked(true);
        }
        Err(e) => {
            let name = detours.get(e.index).map_or("?", |d| d.0);
            tracing::warn!("hook: {name} not placed: {e}; no hook of the write-combined heap is placed");
        }
    }
    manifest::record_result("wcheap_final", res)
}

/// The creations of rings whose members are taken or buffer objects, all or none: without a hook those rings' members are mirrored ring members, as every other ring's.
fn wcheap_rings(writes: &vesuvite_game::hooks::WcHeapWrites, base: usize) {
    let taken = [
        taken_rings_made::<0> as *const () as usize,
        taken_rings_made::<1> as *const () as usize,
        taken_rings_made::<2> as *const () as usize,
        taken_rings_made::<3> as *const () as usize,
    ];
    let objects = [object_rings_made::<0> as *const () as usize];
    let taken_ops = writes.taken_rings.iter().zip(taken).zip(&TAKEN_RINGS).map(|((f, hook), original)| detour_op(base, f, hook, original));
    let object_ops = writes.object_rings.iter().zip(objects).zip(&OBJECT_RINGS).map(|((f, hook), original)| detour_op(base, f, hook, original));
    let ops: Vec<PatchOp> = taken_ops.chain(object_ops).collect();
    // SAFETY: as above.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: {} creations of rings with taken or object members (write-combined heap)", ops.len()),
        Err(e) => tracing::warn!("hook: a creation of rings not placed: {e}; those rings' members are mirrored (write-combined heap)"),
    }
    manifest::record_result("wcheap_rings", res);
}

/// The open-lock diagnostic's rings and its detour of the ring lock.
#[cfg(feature = "diagnostics")]
fn wcheap_ring_lock(writes: &vesuvite_game::hooks::WcHeapWrites, base: usize) {
    let watched = &writes.watched_rings;
    for ((global, name), &rva) in WATCHED_RINGS.iter().zip(watched.rings) {
        global.store(base + rva, Ordering::Relaxed);
        name.store(rva, Ordering::Relaxed);
    }
    let f = &writes.ring_lock;
    let ops = [detour_op(base, f, ring_locked as *const () as usize, &RING_LOCK)];
    // SAFETY: as above.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: gbuf_ring_lock_write at title+{:#x} (write-combined heap, diagnostics)", f.rva),
        Err(e) => tracing::debug!(
            "hook: gbuf_ring_lock_write at title+{:#x} not placed: {e}; the watched rings' line is empty (write-combined heap, diagnostics)",
            f.rva
        ),
    }
    manifest::record_result("wcheap_ring_lock", res);
}

/// The release of a buffer on borrowed memory: without it no such buffer is registered (`vesuvite_gpu::wcheap::created_borrowed`), and a piece ends only when its object is made again or the allocator takes its memory back.
fn wcheap_release(writes: &vesuvite_game::hooks::WcHeapWrites, base: usize) {
    let f = &writes.buffer_release;
    let ops = [detour_op(base, f, buffer_released as *const () as usize, &BUFFER_RELEASE)];
    // SAFETY: as above.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::wcheap::borrowed_releases_seen();
            tracing::debug!("hook: gbuf_release at title+{:#x} (write-combined heap; a piece's end)", f.rva);
        }
        Err(e) => tracing::warn!(
            "hook: gbuf_release at title+{:#x} not placed: {e}; no buffer on borrowed memory is registered \
             (write-combined heap), and no piece ends with its buffer object",
            f.rva
        ),
    }
    manifest::record_result("wcheap_release", res);
}

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`vesuvite_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
extern "win64" fn bvh_alloc(size: u64) -> u64 {
    vesuvite_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "win64" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`vesuvite_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
extern "win64" fn bvh_freed(memory: u64) -> u64 {
    if !vesuvite_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` in the image at `base`, both or
/// neither (both entries compared first), and gives `vesuvite_gpu::bvh` the structure arena's
/// global and the allocation-failure counts. True when both are in place: only then may the
/// builder's imports be hooked (`run.rs` `bvh_builder`), so that the title's structure memory
/// is the layer's buffers exactly when the layer builds the title's structures. Until the
/// imports are hooked the detours run the functions as they were. Call before the title runs.
pub fn bvh_memory(blake3_hex: &str, base: usize) -> bool {
    let hooks = vesuvite_game::hooks::hooks(blake3_hex);
    let (Some(alloc), Some(free), Some(arena)) =
        (hooks.and_then(|h| h.bvh_alloc), hooks.and_then(|h| h.bvh_free), hooks.and_then(|h| h.bvh_arena))
    else {
        tracing::warn!("hook: none for this build (xmem_alloc_wc_256_or_break, xmem_free_bvh, g_mem_bvh_arena_q)");
        manifest::record("bvh_memory", HookState::Absent(Absent::NotThisBuild));
        return false;
    };
    let placed = [
        ("xmem_alloc_wc_256_or_break", alloc, bvh_alloc as *const () as usize, &BVH_ALLOC),
        ("xmem_free_bvh", free, bvh_freed as *const () as usize, &BVH_FREE),
    ];
    let ops: Vec<PatchOp> = placed.iter().map(|(_, f, hook, original)| detour_op(base, f, *hook, original)).collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::bvh::arena_at(base + arena, hooks.and_then(|h| h.bvh_alloc_fail).map(|rva| base + rva));
            for (name, f, ..) in &placed {
                tracing::debug!("hook: {name} at title+{:#x} (host ray tracing)", f.rva);
            }
        }
        Err(e) => tracing::warn!("hook: the structure memory's detours not placed: {e}"),
    }
    manifest::record_result("bvh_memory", res)
}

/// `desc_view_pool_free` as it was.
static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `desc_view_pool_free(slot)`: the layer is told that the
/// slot is no texture's any more; the slot's record is made to read as no
/// view and the slot is held back from the title's pool until no list in
/// flight can name it, when the function as it was pushes it
/// (`vesuvite_gpu::slotfree`). The function's `rax` was its
/// compare-and-exchange's leftover, which no caller reads:
/// `desc_view_free_slot` and `gbuf_release_parts` return nothing, and
/// `desc_view_free_slot_nocheck` leaves `rax` as it came when the view has
/// no slot.
extern "win64" fn view_pool_freed(slot: u64) -> u64 {
    vesuvite_hle::slotfree::defer(slot);
    0
}

/// Detours `desc_view_pool_free` in the image at `base`, if it is a build
/// we have it for: a view slot the title frees is told to the layer, which
/// no device call does. Call before the title runs.
pub fn view_pool_free(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a freed view slot names its old view until the title writes another there";
    let Some(f) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.view_pool_free) else {
        tracing::warn!("hook: none for this build (desc_view_pool_free): {WITHOUT}");
        manifest::record("view_pool_free", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let ops = [detour_op(base, &f, view_pool_freed as *const () as usize, &VIEW_POOL_FREE)];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
            tracing::debug!("hook: desc_view_pool_free at title+{:#x} (freed view slots, held back from the pool)", f.rva);
        }
        Err(e) => tracing::warn!("hook: desc_view_pool_free at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
    manifest::record_result("view_pool_free", res);
}

/// In place of `tex_stream_band_from_thresholds(d2, thresholds, n, scale)`:
/// the title's band (`vesuvite_game::hooks` `Hooks::stream_band` has its
/// rule), less the levels the texture detail asks for
/// (`vesuvite_hle::cardmem::texture_drop`), at least 0.
///
/// The title asks for a texture's levels by band, one mip level a band, 3
/// the finest, from its distance against thresholds four times apart (two
/// times in distance). So every band less k is every streamed texture asked
/// for k levels coarser at every distance: the finest k levels of those
/// near the camera, and as far out as their bands reach. Scaling the
/// thresholds instead (the title's free-memory scale, the view's scale
/// terms) moves the bands outward but leaves the nearest textures whole, and
/// misses paths that build thresholds without that term or shrinks the
/// range of entities streamed at all. The title drops the
/// levels through its own jobs and sets its own views; a texture whose
/// class has fewer levels is capped by the title after this, as before.
extern "win64" fn stream_band(d2: f32, thresholds: *const f32, n: u32, scale: f32) -> u32 {
    let x = d2 * scale;
    // With none the title reads nothing (the pointer need not be one).
    let i = if n == 0 {
        0
    } else {
        // SAFETY: the title's `n` thresholds, as the function it replaces
        // reads them.
        let thresholds = unsafe { std::slice::from_raw_parts(thresholds, n as usize) };
        thresholds.iter().position(|&t| t > x).unwrap_or(n as usize)
    };
    let band = 3u32.saturating_sub(i as u32);
    band.saturating_sub(vesuvite_hle::cardmem::texture_drop())
}

/// Replaces the title's band choice of streamed textures in the image at
/// `base` ([`stream_band`]), if it is a build we have it for: the texture
/// detail of the menu then takes effect. Call before the title runs.
pub fn stream_band_choice(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the texture detail option does nothing";
    let Some(f) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.stream_band) else {
        tracing::warn!("hook: none for this build (tex_stream_band_from_thresholds): {WITHOUT}");
        manifest::record("stream_band", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let ops = [PatchOp::Replace { target: base + f.rva, entry: f.entry, hook: stream_band as *const () as usize }];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`; the replacement has the function's signature and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::cardmem::texture_drop_placed();
            tracing::debug!("hook: tex_stream_band_from_thresholds at title+{:#x} replaced (texture detail)", f.rva);
        }
        Err(e) => tracing::warn!("hook: tex_stream_band_from_thresholds at title+{:#x} not replaced: {e}; {WITHOUT}", f.rva),
    }
    manifest::record_result("stream_band", res);
}
