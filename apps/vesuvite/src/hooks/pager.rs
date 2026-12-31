use std::sync::atomic::{AtomicUsize, Ordering};

use vesuvite_gpu::graphics_heap::{ROOM, TitleRange};
use vesuvite_gpu::shader_interface::StartRefused;
use vesuvite_hle::address_map::{ALIAS_POOL, BUFFER_AREAS, BUFFER_HEAP, LIST_MEMORY, PIECES, STREAMED};
use vesuvite_loader::PatchOp;

use super::budgets::detour_op;
use super::manifest::{self, Absent, HookState};
use super::*;

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
fn pager_windows() -> vesuvite_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe { (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
    vesuvite_hle::streamed::Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
            })
            .collect()
    }
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`vesuvite_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
extern "win64" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    let chunks = unsafe { physical_chunks(map) };
    vesuvite_hle::streamed::placed(pager_windows(), &chunks);
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
extern "win64" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "win64" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        vesuvite_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
            vesuvite_hle::streamed::Release::Chunk,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
extern "win64" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "win64" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call.
    let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
    let windows = pager_windows();
    for (address, size) in chunks {
        if address != 0 && (whole || size < 0x801) {
            vesuvite_hle::streamed::released(windows, address, size, vesuvite_hle::streamed::Release::InMap);
        }
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`vesuvite_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
        let buffer = if copy == 0 { 0 } else { (copy as *const u8).add(32).cast::<usize>().read_unaligned() };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    vesuvite_hle::streamed::filled(pager_windows(), memory, len);
    result
}

extern "win64" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "win64" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "win64" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Detours the streaming pager's placement and releases of chunks in the
/// image at `base`, if it is a build we have them for: what they say makes
/// physical chunks final for the host copies (`vesuvite_gpu::streamed`).
/// Call before the title runs.
pub fn streamed_final(blake3_hex: &str, base: usize) {
    let Some(chunks) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.streamed) else {
        tracing::warn!("hook: none for this build (streamed chunks): no streamed chunk is final");
        manifest::record("streamed_vertex_fills", HookState::Absent(Absent::NotThisBuild));
        manifest::record("streamed_chunks", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    for (slot, rva) in WINDOW_GLOBALS.iter().zip([chunks.window_a, chunks.window_size, chunks.window_b]) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    let fills = [
        ("gbuf_vertex_copy_fill_q", vertex_copy_filled_0 as *const () as usize),
        ("gbuf_vertex_copy_fill_from_editor_q", vertex_copy_filled_1 as *const () as usize),
        ("gbuf_vertex_copy_fill_b_q", vertex_copy_filled_2 as *const () as usize),
    ];
    let fill_ops: Vec<PatchOp> = fills
        .iter()
        .zip(&chunks.vertex_copy_fills)
        .zip(&VERTEX_FILLS)
        .map(|(((_, hook), f), original)| detour_op(base, f, *hook, original))
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&fill_ops) };
    match &res {
        Ok(()) => {
            for ((name, _), f) in fills.iter().zip(&chunks.vertex_copy_fills) {
                tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva);
            }
        }
        Err(e) => tracing::warn!("hook: the vertex copy fills not placed: {e}; vertex copies keep the bytes they were made with (streamed chunks)"),
    }
    manifest::record_result("streamed_vertex_fills", res);
    let detours = [
        ("xmem_stream_free_single_chunk_q", &chunks.release, chunk_released as *const () as usize, &RELEASE),
        ("xmem_resource_map_release_q", &chunks.release_map, map_released as *const () as usize, &RELEASE_MAP),
    ];
    let mut ops: Vec<PatchOp> = detours.iter().map(|&(_, f, hook, original)| detour_op(base, f, hook, original)).collect();
    let f = &chunks.place;
    ops.push(PatchOp::Replace { target: base + f.rva, entry: f.entry, hook: chunks_placed as *const () as usize });
    // SAFETY: as above; the function is replaced for good, and a placement without the releases would leave ranges final after their release.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: the streamed chunks' releases and placement (xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} replaced)", f.rva),
        Err(e) => tracing::warn!("hook: the streamed chunks' releases and placement not placed: {e}; no streamed chunk is final (streamed chunks)"),
    }
    manifest::record_result("streamed_chunks", res);
}

/// Where the title keeps what the replacements of its pager read: the
/// windows' bases and size, the prereserved window and its size (offsets
/// resolved to addresses), and the functions the readback's destination
/// calls.
static PAGER_GLOBALS: std::sync::OnceLock<PagerGlobals> = std::sync::OnceLock::new();

struct PagerGlobals {
    window_a: usize,
    window_size: usize,
    window_b: usize,
    prereserved: usize,
    prereserved_size: usize,
    readback: vesuvite_game::hooks::ReadbackCalls,
    base: usize,
}

fn pager_globals() -> &'static PagerGlobals {
    PAGER_GLOBALS.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), published as both windows;
/// no pool, no pool view, no queue. The arena and the pieces' addresses
/// (`vesuvite_gpu::pieces`) lie in windows reserved at start
/// ([`title_ranges`]); a size that does not fit them ends the
/// process. 0 if the windows are set already.
extern "win64" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let g = pager_globals();
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(g.window_a) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(g.prereserved), read(g.prereserved_size));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    if size as u64 > STREAMED.len {
        vesuvite_hle::modules::xmem::no_place(&format!("the title streams into a window of {size:#x} bytes, and streamed memory has addresses for {:#x} at {:#x}", STREAMED.len, STREAMED.at));
    }
    let arena = STREAMED.at;
    vesuvite_hle::pager::open(arena as usize, size);
    // Fewer addresses than the arena has: the streaming budget fills a part of either.
    vesuvite_hle::pieces::open(PIECES.at as usize, PIECES.len as usize);
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (g.window_size as *mut u64).write_volatile(size as u64);
        (g.window_b as *mut u64).write_volatile(arena);
        (g.window_a as *mut u64).write_volatile(arena);
    }
    1
}

/// Reserves `window` for the title's `what` as ordinary addresses, whose pages can be given memory one by one; a placeholder's cannot on Windows.
fn window(window: TitleRange, what: &str) -> Result<(), String> {
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    let at = vesuvite_hle::modules::xmem::XMemVirtualAlloc(window.at as *mut _, window.len as usize, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if at as u64 != window.at {
        return Err(format!("the addresses of {what}, {:#x}+{:#x}, are taken in this process", window.at, window.len));
    }
    Ok(())
}

fn list_memory() -> Result<(), String> {
    window(LIST_MEMORY, "list memory")
}

type Keep = fn() -> Result<(), String>;

/// The ranges of the title's that must be ours before a driver is loaded, each with what reserves it, in order. List memory is one of them on Windows, where a driver may lie anywhere; on Linux [`list_memory_at_start`] takes it.
pub fn title_ranges() -> impl Iterator<Item = (TitleRange, Keep)> {
    use vesuvite_hle::modules::xmem::{reserve_alias_pool, reserve_buffer_areas, reserve_buffer_heap, reserve_graphics_heap};
    let before_the_areas = TitleRange { at: BUFFER_HEAP.at, len: BUFFER_AREAS.at - BUFFER_HEAP.at };
    let ranges: [(TitleRange, Keep); 6] = [
        (ROOM, reserve_graphics_heap),
        (ALIAS_POOL, reserve_alias_pool),
        (BUFFER_AREAS, reserve_buffer_areas),
        (before_the_areas, reserve_buffer_heap),
        (STREAMED, || window(STREAMED, "streamed memory")),
        // Never backed for the CPU where the card has the memory.
        (PIECES, || window(PIECES, "geometry pieces")),
    ];
    ranges.into_iter().chain(cfg!(windows).then_some((LIST_MEMORY, list_memory as Keep)))
}

/// Takes the memory command lists hand out (`vesuvite_gpu::listmem`): its address range, where [`title_ranges`] has not, and its first segment. Right after the backend is made, while the card still has memory the CPU can map.
pub fn list_memory_at_start() -> Result<(), StartRefused> {
    use vesuvite_hle::listmem;
    #[cfg(target_os = "linux")]
    list_memory().map_err(|why| {
        listmem::not_reserved();
        crate::ending::taken(why)
    })?;
    listmem::open(listmem::AT).map_err(crate::ending::no_title_memory)
}

/// For the start where the driver maps no card memory at the title's addresses, as every one on Windows.
#[cfg(windows)]
pub fn in_ram_line() -> Option<&'static str> {
    vesuvite_gpu::fixed::ram_is_the_way().then_some("title memory   the buffers and command lists the title writes lie in RAM, which the card reads over the bus: slower than card memory")
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
extern "win64" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { vesuvite_hle::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
extern "win64" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { vesuvite_hle::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
extern "win64" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (0x1409799E0, read
/// in its disassembly): it sizes the item and says where the CPU reads the
/// texture, as the title's does with three differences. The copy into a
/// block of the general heap is made whenever `tex_readback_copy_wanted_q`
/// says so (the title's test that window A is not window B is gone: the
/// card's memory is apart from the processor's here, always); the
/// texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows); and an item over
/// a texture the card writes reads a block of the layer's (below).
///
/// The item (`rage_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`rage_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "win64" fn readback_dest(item: *mut u8) -> u64 {
    let g = pager_globals();
    let calls = &g.readback;
    let at = |rva: usize| g.base + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(at(calls.substitute)),
            std::mem::transmute::<usize, extern "win64" fn(u32, u32, u32) -> u32>(at(calls.blocks)),
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(at(calls.bits)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8) -> usize>(at(calls.getter)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8, usize)>(at(calls.set_getter)),
            std::mem::transmute::<usize, extern "win64" fn(usize, u8) -> u64>(at(calls.copy_wanted)),
            std::mem::transmute::<usize, extern "win64" fn(u64) -> u64>(at(calls.new16)),
            std::mem::transmute::<usize, extern "win64" fn(*mut u8) -> u32>(at(calls.plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // A texture the card writes: the console's reader read its memory
        // in place, through a layout of the texture's. Here the item reads
        // a block of the layer's holding the item's level, rows in order at
        // the item's pitch (`crate::copyback::item_block`), through the
        // layout of the item's description (its level the first) in the
        // plain layout: swizzle mode (byte 8) 0 and flags byte 0xC without
        // 0x10, which would force a tiled mode (`tex_desc_to_d3d_desc`).
        let resource = texture.add(0x20).cast::<usize>().read_unaligned();
        if crate::copyback::card_written(resource) {
            let mut block = [0u64; 4];
            let b = block.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(item.add(8).cast_const(), b, 14);
            b.add(8).write(0);
            b.add(0xC).write(b.add(0xC).read() & !0x10);
            b.add(0xE).write(texture.add(0x10).read() & 3);
            b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
            b.add(0x1C).write(item.add(0x48).read());
            let layout = getter(b);
            set_getter(item, layout);
            return crate::copyback::item_block(item as usize, resource, layout);
        }
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "win64" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

static PRESSURE_UPDATE: AtomicUsize = AtomicUsize::new(0);

/// Ahead of the title's look at whether its streaming was refused memory, in which it may end the game.
extern "win64" fn pressure_update(manager: usize) {
    vesuvite_hle::pager::pressure_update();
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "win64" fn(usize) = unsafe { std::mem::transmute(PRESSURE_UPDATE.load(Ordering::Acquire)) };
    original(manager);
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator (`vesuvite_gpu::pager`). All or none: every entry
/// is compared before the first is written. The layer serves streamed
/// memory only through the allocator, so a build with no table, or an
/// image whose entries are not the code the table names, is an error that
/// stops the run. Call before the title runs, and before
/// [`streamed_final`], which follows it.
/// `budget`: the pool budget the launch asked for in the title's place, in
/// bytes (`vesuvite_gpu::pager`, `lower_budget`).
pub fn stream_pager(blake3_hex: &str, base: usize, budget: Option<u64>) -> Result<(), String> {
    let Some(p) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.stream_pager) else {
        manifest::record("stream_pager", HookState::Absent(Absent::NotThisBuild));
        return Err("no table of the streaming pager's entry points for this build (stream pager): the layer serves \
                    streamed memory only through its allocator in the pager's place"
            .into());
    };
    let replacements = [
        ("xmem_pager_init", p.init, pager_init as *const () as usize),
        ("xmem_pager_alloc_resource_map", p.alloc_map, pager_alloc_map as *const () as usize),
        ("xmem_pager_free_resource_map", p.free_map, pager_free_map as *const () as usize),
        ("xmem_pager_span_encode", p.span_encode, pager_span_encode as *const () as usize),
        ("xmem_readback_item_alloc_dest_q", p.readback_dest, readback_dest as *const () as usize),
    ];
    let ops: Vec<PatchOp> = replacements
        .iter()
        .map(|&(_, f, hook)| PatchOp::Replace { target: base + f.rva, entry: f.entry, hook })
        .chain([detour_op(base, &p.pressure_update, pressure_update as *const () as usize, &PRESSURE_UPDATE)])
        .collect();
    let _ = PAGER_GLOBALS.set(PagerGlobals {
        window_a: base + p.window_a,
        window_size: base + p.window_size,
        window_b: base + p.window_b,
        prereserved: base + p.prereserved,
        prereserved_size: base + p.prereserved_size,
        readback: p.readback_calls,
        base,
    });
    vesuvite_hle::pager::install(
        vesuvite_hle::pager::Title {
            lock: base + p.lock,
            lock_fn: base + p.lock_fn,
            unlock_fn: base + p.unlock_fn,
            used: base + p.used,
            budget: base + p.budget,
            starved: base + p.starved,
            peak: base + p.peak,
            pressure: base + p.pressure,
            nothing_left_at: p.nothing_left_at,
            ends_state: base + p.ends_state,
            ends_load: base + p.ends_load,
            categories: base + p.categories,
        },
        vesuvite_hle::modules::dstorage::destination_in_flight,
        budget,
    );
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet; every entry is compared before the first is written, so the pager is never half replaced.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    if let Err(e) = &res {
        let name = replacements.get(e.index).map_or("xmem_stream_pressure_frame_update_q", |r| r.0);
        let refused = format!(
            "{name} (stream pager): {e}; the layer serves streamed memory only through its allocator in the pager's place"
        );
        manifest::record("stream_pager", HookState::Absent(Absent::Refused(refused.clone())));
        return Err(refused);
    }
    for (name, f, _) in &replacements {
        tracing::debug!("hook: {name} at title+{:#x} replaced (stream pager)", f.rva);
    }
    manifest::record("stream_pager", HookState::Armed);
    Ok(())
}

/// The title's function that calls a render phase, as it was; the offset
/// of the phase's number in its record; and for each number the names of
/// its zone on the card's rows and of its zone on the recording thread.
static PHASE_INVOKE: AtomicUsize = AtomicUsize::new(0);
static PHASE_ID: AtomicUsize = AtomicUsize::new(0);
static PHASE_NAMES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();

/// In place of the title's call of a render phase: the same call, with the
/// phase named to the layer for as long as it records
/// (`vesuvite_hle::cardzones::title_records`), and a zone on this thread.
extern "win64" fn phase_invoke(phase: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(PHASE_INVOKE.load(Ordering::Acquire)) };
    // SAFETY: the title's record of the phase, which it is about to read.
    let id = unsafe { ((phase + PHASE_ID.load(Ordering::Relaxed)) as *const u32).read_unaligned() };
    let names = PHASE_NAMES.get().and_then(|names| names.get(id as usize)).copied();
    let _zone = vesuvite_tracy::Zone::named(names.map_or("title records a phase", |n| n.1));
    let before = vesuvite_hle::cardzones::title_records(names.map(|n| n.0));
    let result = original(phase);
    vesuvite_hle::cardzones::title_records(before);
    result
}

/// In a build that is a profiler's client: detours the title's call of a
/// render phase in the image at `base`, if it is a build we have it for,
/// so the zones of the card's time are grouped by the phase whose work
/// they are. Call before the title runs.
pub fn render_phases(blake3_hex: &str, base: usize) {
    if !vesuvite_tracy::ON {
        manifest::record("render_phases", HookState::Absent(Absent::Disabled("not a profiler build")));
        return;
    }
    const WITHOUT: &str = "the zones of the card's time are not grouped by the title's phases";
    let Some(phases) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases) else {
        tracing::warn!("hook: none for this build (render phases): {WITHOUT}");
        manifest::record("render_phases", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    PHASE_ID.store(phases.id, Ordering::Relaxed);
    let _ = PHASE_NAMES.set(
        (0..256u32)
            .map(|id| -> (&'static str, &'static str) {
                let text = match phases.names.iter().find(|(n, _)| *n == id) {
                    Some((_, name)) => format!("phase {id}: {name}"),
                    None => format!("phase {id}"),
                };
                let recorded = format!("title records {text}");
                (Box::leak(text.into_boxed_str()), Box::leak(recorded.into_boxed_str()))
            })
            .collect(),
    );
    let f = phases.invoke;
    let ops = [detour_op(base, &f, phase_invoke as *const () as usize, &PHASE_INVOKE)];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: frame_render_phase_invoke at title+{:#x} (render phases)", f.rva),
        Err(e) => tracing::warn!("hook: frame_render_phase_invoke at title+{:#x} not placed: {e}; {WITHOUT} (render phases)", f.rva),
    }
    manifest::record_result("render_phases", res);
}

/// `frame_render_phases_create` as it was.
static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_render_phases_create()`: the function, which ends
/// with the title's own wait for all its pipeline jobs, then the layer's
/// wait for the host pipelines of what it created
/// (`vesuvite_gpu::pipeline`, `make::wait_until_all_made`).
extern "win64" fn phases_created() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    let result = original();
    vesuvite_hle::modules::d3d12x::wait_until_all_made();
    result
}

/// Detours the routine that builds the title's render phases in the image
/// at `base`, if it is a build we have it for: the title then waits there
/// for the host pipelines too, and its world does not start before they
/// are made. Call before the title runs.
pub fn render_phases_create(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a first run's world starts while its pipelines are still being made";
    let Some(f) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases_create) else {
        tracing::warn!("hook: none for this build (frame_render_phases_create): {WITHOUT}");
        manifest::record("render_phases_create", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let ops = [detour_op(base, &f, phases_created as *const () as usize, &PHASES_CREATE)];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: frame_render_phases_create at title+{:#x} (held until every pipeline is made)", f.rva),
        Err(e) => tracing::warn!("hook: frame_render_phases_create at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
    manifest::record_result("render_phases_create", res);
}

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`vesuvite_game::hooks::VideoPlanes`).
static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`vesuvite_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
extern "win64" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    use vesuvite_hle::texevents::VideoSkip;
    // SAFETY: the function as it was.
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WRITEBACK.load(Ordering::Acquire)) };
    let result = original(player, b, c, d);
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        vesuvite_hle::texevents::video_skipped(VideoSkip::NoTextures);
        return result;
    }
    if usize::from(state) != playing {
        vesuvite_hle::texevents::video_skipped(VideoSkip::NotPlaying);
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        vesuvite_hle::texevents::video_skipped(VideoSkip::SetIndex);
        return result;
    }
    let mut present = Vec::with_capacity(planes);
    for plane in 0..planes {
        // SAFETY: as above: the set's planes, 16 bytes each.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
        };
        if allocate != 0 && buffer != 0 {
            present.push((plane as u32, buffer as usize));
        }
    }
    vesuvite_hle::texevents::video_written(pager_windows(), player as usize, set, &present);
    result
}

/// Detours the video player's write-back of a decoded frame's planes in
/// the image at `base`, if it is a build we have it for and the pager's
/// windows are known (`streamed_final` placed its detours: the plane
/// pointers are window-A addresses): each plane of the set just decoded
/// goes up whole into the host textures at its window-B address
/// (`vesuvite_gpu::texevents`). Call after `streamed_final`, before the
/// title runs.
pub fn video_planes(blake3_hex: &str, base: usize) {
    let Some(v) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.video_planes) else {
        tracing::warn!("hook: none for this build (video planes): video planes get no statement of their write-back (texture events)");
        manifest::record("video_planes", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    if WINDOW_GLOBALS[0].load(Ordering::Relaxed) == 0 {
        tracing::warn!(
            "hook: tex_bink_writeback_frame_planes not placed: the pager's windows are not known; video \
             planes get no statement of their write-back (texture events)"
        );
        manifest::record("video_planes", HookState::Absent(Absent::Refused("the pager's windows are not known".to_owned())));
        return;
    }
    let fields = [
        v.no_textures_at,
        v.state_at,
        usize::from(v.playing),
        v.set_at,
        v.sets_at,
        v.set_stride,
        v.plane_stride,
        v.sets as usize,
        v.planes as usize,
    ];
    for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
        slot.store(value, Ordering::Relaxed);
    }
    let f = &v.writeback;
    let ops = [detour_op(base, f, planes_written_back as *const () as usize, &WRITEBACK)];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: tex_bink_writeback_frame_planes at title+{:#x} (texture events)", f.rva),
        Err(e) => tracing::warn!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} not placed: {e}; video planes get no \
             statement of their write-back (texture events)",
            f.rva
        ),
    }
    manifest::record_result("video_planes", res);
}
