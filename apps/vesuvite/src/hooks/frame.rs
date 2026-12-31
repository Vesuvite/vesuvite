use std::sync::atomic::{AtomicUsize, Ordering};

use vesuvite_loader::PatchOp;

use super::manifest::{self, Absent, HookState};

pub(super) fn hook_detour<'a>(base: usize, f: &'a vesuvite_game::hooks::Function, hook: usize, original: &'a AtomicUsize) -> PatchOp<'a> {
    PatchOp::Detour { target: base + f.rva, displaced: f.entry, rip_relative: f.rip_relative, hook, original }
}

/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`vesuvite_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`vesuvite_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn constant_uploads(blake3_hex: &str, base: usize) {
    const OLD: [u8; 6] = [0x41, 0xB8, 0x10, 0, 0, 0];
    const NEW: [u8; 6] = [0x41, 0xB8, 0, 1, 0, 0];
    let Some(hooks) = vesuvite_game::hooks::hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty()) else {
        tracing::warn!("hook: none for this build (constant buffer uploads): tables' constant views are copied");
        manifest::record("constant_uploads", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let ops: Vec<PatchOp<'_>> = hooks
        .constant_alignments
        .iter()
        .map(|&rva| PatchOp::Patch { target: base + rva, old: &OLD, new: &NEW })
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, no title code runs yet; `mov r8d, 10h` becomes `mov r8d, 100h`.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!(
            "hook: {} constant buffer uploads allocate on 256 bytes of the transient pool (bound in place)",
            ops.len()
        ),
        Err(e) => tracing::warn!("hook: constant buffer uploads not patched: {e}; tables' constant views are copied"),
    }
    manifest::record_result("constant_uploads", res);
}

/// Whether the title is in its mode without an audio output, as the last
/// [`audio_output_mode`] saw it.
static AUDIO_NO_OUTPUT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Entered at `aud_engine_set_no_output_q(engine, on)`: says when the title
/// gives up on an audio output, and when it has one again after that.
unsafe extern "C" fn audio_output_mode(regs: *mut vesuvite_loader::callhook::Regs) {
    // SAFETY: the thunk passes its saved registers.
    let on = unsafe { (*regs).rdx } & 0xFF != 0;
    let was = AUDIO_NO_OUTPUT.swap(on, Ordering::Relaxed);
    if on && !was {
        tracing::warn!(
            "audio: the title found no audio output it could use and runs without sound (it may stay silent until the playback device changes or the game restarts)"
        );
    } else if !on && was {
        tracing::info!("audio: the title has an output again");
    }
}

/// Points the early return of the title's audio mix, taken when it has no
/// output stream, at the function's own exit that gives the stream
/// manager's lock back, and says when the title runs without an output
/// (`vesuvite_game::hooks::AudioMixUnlock`), if it is a build we have them
/// for. Without the first, once the title's setup of the playback device
/// has failed the audio thread waits for the lock forever and the title
/// breaks when an effect command buffer is full. Call before the title
/// runs.
pub fn audio_mix_unlock(blake3_hex: &str, base: usize) {
    let Some(p) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.audio_mix_unlock.as_ref()) else {
        tracing::warn!(
            "hook: none for this build (audio mix lock): without a playback device the title's audio stalls and it breaks"
        );
        manifest::record("audio_output_mode", HookState::Absent(Absent::NotThisBuild));
        manifest::record("audio_mix_unlock", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let f = &p.no_output;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, no title code runs yet; `hook_entry` checks the prologue.
    let watched = unsafe { vesuvite_loader::callhook::hook_entry(base + f.rva, f.entry, audio_output_mode) };
    if let Err(e) = &watched {
        tracing::warn!("hook: audio output mode not watched: {e}");
    }
    manifest::record_result("audio_output_mode", watched);
    // SAFETY: the table is for this exact image (its hash), mapped at `base`; a read of its code.
    let tail = unsafe { std::slice::from_raw_parts((base + p.tail) as *const u8, p.tail_bytes.len()) };
    if tail != p.tail_bytes {
        let why = format!(
            "the unlocking exit at title+{:#x} is {tail:02x?}, expected {:02x?}",
            p.tail, p.tail_bytes
        );
        tracing::warn!("hook: audio mix lock not patched: {why}");
        manifest::record("audio_mix_unlock", HookState::Absent(Absent::Refused(why)));
        return;
    }
    let Some(new) = p.patched() else {
        tracing::warn!("hook: audio mix lock not patched: the unlocking exit is out of a jump's reach");
        manifest::record(
            "audio_mix_unlock",
            HookState::Absent(Absent::Refused("the unlocking exit is out of a jump's reach".to_owned())),
        );
        return;
    };
    let ops = [PatchOp::Patch { target: base + p.rva, old: &p.bytes, new: &new }];
    // SAFETY: as above, no title code runs yet; a `je rel32` becomes one of the same length to another exit of the same function.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: the audio mix gives the stream lock back when it has no output stream"),
        Err(e) => tracing::warn!("hook: audio mix lock at title+{:#x} not patched: {e}", p.rva),
    }
    manifest::record_result("audio_mix_unlock", res);
}

/// `frame_game_state_ingame_tick_q` as it was.
static INGAME_TICK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_game_state_ingame_tick_q(state)`: the function,
/// between the driver's sleep with the start of a frame's simulation and
/// that simulation's end (`vesuvite_gpu::reflex`).
extern "win64" fn ingame_ticking(state: usize) -> usize {
    // SAFETY: the function as it was; its caller passes the state alone.
    let original: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(INGAME_TICK.load(Ordering::Acquire)) };
    vesuvite_hle::reflex::tick_begin();
    let result = original(state);
    vesuvite_hle::reflex::tick_end();
    result
}

/// `frame_post_frame_token` as it was.
pub(super) static POST_FRAME_TOKEN: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_post_frame_token(token)`, which the render thread
/// calls as it begins a frame: the frame takes its number
/// (`vesuvite_gpu::reflex`), a change of upscaler not yet taken asks for the
/// title's frame reset (`vesuvite_gpu::dlss` `render_frame_begins`), then
/// the function, which posts the item the submit thread runs.
extern "win64" fn frame_token_posting(token: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(POST_FRAME_TOKEN.load(Ordering::Acquire)) };
    vesuvite_gpu::ccd::roles::noticed(vesuvite_gpu::ccd::roles::Role::Render);
    vesuvite_hle::reflex::frame_posted(token);
    vesuvite_hle::dlss::render_frame_begins();
    crate::hud_virtual::frame_begins();
    original(token)
}

/// Detours the title's in-game tick and its render thread's posting of a
/// frame's token item in the image at `base`, if it is a build we have them
/// for: the driver's low latency mode then decides when a frame's
/// simulation starts, the frame's number goes with it to its present, and
/// the render thread's frame begin is where the upscaler asks for a frame reset
/// (the third place, the frame heaps' flip, is a heap event's hook). Call
/// before the title runs.
pub fn reflex(blake3_hex: &str, base: usize) {
    let hooks = vesuvite_game::hooks::hooks(blake3_hex);
    const NO_TICK: &str = "Reflex's markers have no simulation and its sleep is not called";
    const NO_POST: &str = "no present carries its tick's frame number, and a change of upscaler waits for the next start";
    let places = [
        ("frame_game_state_ingame_tick_q", hooks.and_then(|h| h.ingame_tick), ingame_ticking as *const () as usize, &INGAME_TICK, NO_TICK),
        ("frame_post_frame_token", hooks.and_then(|h| h.post_frame_token), frame_token_posting as *const () as usize, &POST_FRAME_TOKEN, NO_POST),
    ];
    let mut ops = Vec::new();
    let mut placed = Vec::new();
    for (name, function, replacement, original, without) in &places {
        let Some(f) = function else {
            tracing::warn!("hook: none for this build ({name}): {without}");
            continue;
        };
        ops.push(hook_detour(base, f, *replacement, original));
        placed.push((*name, f.rva, std::ptr::eq(*original, &POST_FRAME_TOKEN)));
    }
    if ops.is_empty() {
        manifest::record("reflex", HookState::Absent(Absent::NotThisBuild));
        return;
    }
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for (name, rva, posts) in placed {
                tracing::debug!("hook: {name} at title+{rva:#x} (Reflex)");
                if posts {
                    vesuvite_hle::dlss::render_thread_hooked();
                }
            }
        }
        Err(e) => tracing::warn!("hook: Reflex's detours not placed: {e}; {NO_TICK}; {NO_POST}"),
    }
    manifest::record_result("reflex", res);
}

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are;
/// the lock one thread holds while a block's table is rewritten; first
/// binds that took the lock, and those of them that found another thread
/// holding it.
static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static GLOBAL_TABLE_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
thread_local! {
    /// This thread is inside a bind that holds the lock (a block's setter
    /// may bind another block).
    static GLOBAL_TABLE_INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one thread at a time in it while the block's byte says its table is not
/// written this frame. The first thread rewrites the table and sets the
/// byte; the others wait, find the byte set and bind the address alone, so
/// no thread rewrites a table that another already records draws from
/// (`vesuvite_game::hooks::GlobalTables`). A bind that finds the byte set
/// takes no lock: the byte is set after the last entry is written.
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// (`vesuvite_gpu` `table_lists`), where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "win64" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let written = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
        // SAFETY: the title's array of a byte per block, in its image.
        && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0;
    if !written {
        super::boot_order::rewrite_bind(N, block, GLOBAL_TABLE_INSIDE.get());
    }
    if written || GLOBAL_TABLE_INSIDE.get() {
        return original(context, block);
    }
    let held = match GLOBAL_TABLE_LOCK.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
            if waited.is_power_of_two() {
                tracing::debug!(
                    "global tables: a frame's first bind found another thread in one {waited} times so far, of {} \
                     first binds",
                    GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
                );
            }
            GLOBAL_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    GLOBAL_TABLE_INSIDE.set(true);
    let result = original(context, block);
    GLOBAL_TABLE_INSIDE.set(false);
    drop(held);
    result
}

extern "win64" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "win64" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// Detours the two functions that bind a global block's shared table in
/// the image at `base`, if it is a build we have them for, so that one
/// thread rewrites a block's table in a frame and no other thread records
/// from it meanwhile. Call before the title runs.
pub fn global_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "threads that record may rewrite a shared table of views while another reads it";
    let Some(tables) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.global_tables) else {
        tracing::warn!("hook: none for this build (global tables): {WITHOUT}");
        manifest::record("global_tables", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Ordering::Relaxed);
    let binds = [
        ("desc_global_table_bind_gfx_q", global_table_bound_gfx as *const () as usize),
        ("desc_global_table_bind_compute_q", global_table_bound_compute as *const () as usize),
    ];
    let ops: Vec<PatchOp<'_>> = binds
        .iter()
        .zip(&tables.binds)
        .zip(&GLOBAL_TABLE_BINDS)
        .map(|(((_, hook), f), original)| hook_detour(base, f, *hook, original))
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for ((name, _), f) in binds.iter().zip(&tables.binds) {
                tracing::debug!("hook: {name} at title+{:#x} (global tables)", f.rva);
            }
        }
        Err(e) => tracing::warn!("hook: global table binds not placed: {e}; {WITHOUT} (global tables)"),
    }
    manifest::record_result("global_tables", res);
}

/// The two fill functions as they were (graphics, async compute).
static TABLE_FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// In place of a descriptor table fill `fn(binding block, layout, table)`:
/// the function fills the table, then the layer is told the table and its
/// layout, for the bind that follows on this thread
/// (`vesuvite_gpu::tablefill`).
fn table_filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes.
    let original: extern "win64" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TABLE_FILLS[N].load(Ordering::Acquire)) };
    vesuvite_hle::tablefill::filling(table, layout);
    let result = original(block, layout, table);
    vesuvite_hle::tablefill::filled(table, layout);
    result
}

extern "win64" fn table_filled_gfx(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<0>(block, layout, table)
}

extern "win64" fn table_filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<1>(block, layout, table)
}

/// Detours the two functions that fill a transient descriptor table in the
/// image at `base`, and places the title's array of persistent tables, so
/// that the layer is told what each table a draw binds holds. Without them
/// (another build, or a detour not placed) no transient table is described
/// and every draw or dispatch that reads one is dropped: the layer has no
/// other way to a table's contents. Call before the title runs.
pub fn descriptor_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "every draw or dispatch that reads a transient descriptor table is dropped";
    let Some(tables) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.descriptor_tables) else {
        tracing::error!("hook: none for this build (descriptor table fills): {WITHOUT}");
        manifest::record("descriptor_tables", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    vesuvite_hle::tablefill::persistent_tables(
        base + tables.objects,
        tables.count,
        base + tables.made,
        tables.layout_at,
        tables.table_at,
    );
    let fills = [
        ("descriptor_table_fill", table_filled_gfx as *const () as usize),
        ("cctx_descriptor_table_fill_impl", table_filled_compute as *const () as usize),
    ];
    let ops: Vec<PatchOp<'_>> = fills
        .iter()
        .zip(&tables.fills)
        .zip(&TABLE_FILLS)
        .map(|(((_, hook), f), original)| hook_detour(base, f, *hook, original))
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for ((name, _), f) in fills.iter().zip(&tables.fills) {
                tracing::debug!("hook: {name} at title+{:#x} (descriptor tables)", f.rva);
            }
        }
        Err(e) => tracing::error!("hook: descriptor table fills not placed: {e}; {WITHOUT}"),
    }
    manifest::record_result("descriptor_tables", res);
}

/// `pass_rain_collision_render_prepare_q` as it was.
static RAIN_PREPARE: AtomicUsize = AtomicUsize::new(0);

/// In place of `pass_rain_collision_render_prepare_q(phase)`: the function
/// copies the phase's view for its depth draws, then the layer copies the
/// height range that goes with that view (`vesuvite_hle::rainrange`).
extern "win64" fn rain_collision_prepared(phase: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let original: extern "win64" fn(usize) -> u64 = unsafe { std::mem::transmute(RAIN_PREPARE.load(Ordering::Acquire)) };
    let result = original(phase);
    // SAFETY: the rain collision phase object, whose prepare this is.
    unsafe { vesuvite_hle::rainrange::prepared(phase) };
    result
}

/// In place of `pass_rain_collision_phase_get()` at the height map build's
/// two calls: the load after each reads the copy's top or bottom.
extern "win64" fn rain_height_range_read() -> usize {
    vesuvite_hle::rainrange::read()
}

/// Detours the rain collision phase's prepare and retargets the height
/// map build's two reads of the phase's height range in the image at
/// `base`, if it is a build we have them for: the build then turns a
/// frame's depth into heights with the range that depth was drawn with,
/// not with what the next tick has made of it (`vesuvite_hle::rainrange`).
/// Call before the title runs.
pub fn rain_height_range(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the height map's build reads the range as the tick leaves it (heights off for a frame when it changes)";
    let Some(r) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.rain_height_range.as_ref()) else {
        tracing::warn!("hook: none for this build (rain height range): {WITHOUT}");
        manifest::record("rain_height_range", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    for site in &r.reads {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`.
        if unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) } != site.bytes {
            tracing::warn!("hook: the height map build's call at title+{:#x} is not the code the table names: {WITHOUT}", site.rva);
            let why = format!("the height map build's call at title+{:#x} is not the code the table names", site.rva);
            manifest::record("rain_height_range", HookState::Absent(Absent::Refused(why)));
            return;
        }
    }
    let mut ops = vec![hook_detour(base, &r.prepare, rain_collision_prepared as *const () as usize, &RAIN_PREPARE)];
    let read = rain_height_range_read as *const () as usize;
    ops.extend(r.reads.iter().map(|site| PatchOp::CallSite { target: base + site.rva, old: &site.bytes, hook: read }));
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet; the reads are direct calls compared above, the hook has the called function's signature.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            vesuvite_hle::rainrange::hooked(r);
            tracing::debug!("hook: pass_rain_collision_render_prepare_q at title+{:#x} (the height range copied with the view)", r.prepare.rva);
            for site in &r.reads {
                tracing::debug!("hook: the height map build's call at title+{:#x} reads the copied height range", site.rva);
            }
        }
        Err(e) => tracing::warn!("hook: rain height range not placed: {e}; {WITHOUT}"),
    }
    manifest::record_result("rain_height_range", res);
}

/// The title's camera selector as it was, the accessor of the object that
/// holds the view mode, and the mode's offset in it
/// (`vesuvite_game::hooks::FirstPerson`).
static FIRST_PERSON_SELECT: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_STATE: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_MODE_AT: AtomicUsize = AtomicUsize::new(0);

/// At the entry of the title's camera selector, on its camera thread: the
/// view mode is held at first person or given back
/// (`vesuvite_hle::firstperson`).
extern "win64" fn first_person_selecting() {
    // SAFETY: the title's own accessor, which takes no arguments, called on the camera thread
    // as the title calls it.
    let state = unsafe { std::mem::transmute::<usize, extern "win64" fn() -> usize>(FIRST_PERSON_STATE.load(Ordering::Acquire)) }();
    if state != 0 {
        // SAFETY: the live object whose view mode the title's own test reads.
        unsafe { vesuvite_hle::firstperson::selecting((state + FIRST_PERSON_MODE_AT.load(Ordering::Acquire)) as *mut u32) };
    }
}

/// In place of the camera selector, whose arguments are not known: the
/// flags and every register a caller may pass something in are kept over
/// [`first_person_selecting`] (called with its shadow space, the stack on
/// 16 bytes), then the selector as it was runs with them.
#[unsafe(naked)]
extern "C" fn first_person_select() {
    core::arch::naked_asm!(
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "call {selecting}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "jmp qword ptr [rip + {original}]",
        selecting = sym first_person_selecting,
        original = sym FIRST_PERSON_SELECT,
    )
}

/// Detours the title's camera selector in the image at `base`, if it is a
/// build we have it for: the `first_person` option (the settings file, the
/// menu's row, F7) then switches the title's first-person view. Call
/// before the title runs.
pub fn first_person(blake3_hex: &str, base: usize) {
    let Some(p) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.first_person.as_ref()) else {
        tracing::warn!("hook: none for this build (camera selector): the first-person option does nothing");
        manifest::record("first_person", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    FIRST_PERSON_STATE.store(base + p.view_state, Ordering::Release);
    FIRST_PERSON_MODE_AT.store(p.view_mode_at, Ordering::Release);
    let f = &p.select;
    let ops = [hook_detour(base, f, first_person_select as *const () as usize, &FIRST_PERSON_SELECT)];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet; the hook keeps the selector's registers and stack.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => tracing::debug!("hook: the camera selector at title+{:#x} (first-person view, F7 or the menu)", f.rva),
        Err(e) => tracing::warn!("hook: the camera selector at title+{:#x} not placed: {e}; the first-person option does nothing", f.rva),
    }
    manifest::record_result("first_person", res);
}

/// Mip streaming's decisions as they were, for the diagnostics counts
/// (`vesuvite_gpu::texevents::mips`): add entry, eligible, lower caps,
/// records' expiry, handle release, record init, owner band (the swap-in's
/// count is taken by its replacement, `crate::mips`).
#[cfg(feature = "diagnostics")]
static MIP_COUNTS: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

/// # Safety
/// Slot `i` of [`MIP_COUNTS`] holds the function as it was, of type `F`.
#[cfg(feature = "diagnostics")]
unsafe fn mip_original<F: Copy>(i: usize) -> F {
    let at = MIP_COUNTS[i].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// In place of `tex_mip_job_add_entry_q(job, texinfo, target, prio)`:
/// four register arguments, nothing read above its return address; `rax`
/// (0 added, 1 the job's pages, 2 its ring) passed back.
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_add_entry(job: u64, texinfo: u64, target: u64, prio: u64) -> u64 {
    use vesuvite_hle::texevents::mips;
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(0) };
    let queued = mips::queued(texinfo as usize);
    let outcome = original(job, texinfo, target, prio);
    mips::asked(texinfo as usize, target as u8, queued, outcome as u32);
    outcome
}

/// In place of `tex_mip_request_eligible_q(class, slot, job, target,
/// force)`: the fifth argument is on the stack and is passed on there;
/// the result is al.
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_eligible(class: u64, slot: u64, job: u64, target: u64, force: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(1) };
    let result = original(class, slot, job, target, force);
    vesuvite_hle::texevents::mips::eligible(
        class as u32,
        slot as u16,
        job as usize,
        target as u8,
        force as u8 != 0,
        result as u8 != 0,
    );
    result
}

/// In place of `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`.
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_lower_caps(saved: u64, shortfall: u64, lo: u64, hi: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(2) };
    let read = || {
        if saved == 0 {
            return 0;
        }
        // SAFETY: the title's i64 the function adds to, alive through its call.
        unsafe { (saved as *const i64).read_unaligned() }
    };
    let before = read();
    let result = original(saved, shortfall, lo, hi);
    vesuvite_hle::texevents::mips::lowered(shortfall as i64, read().wrapping_sub(before));
    result
}

/// In place of `tex_stream_records_expire_q(map)`: the thread marked while
/// it runs.
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_expire(map: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64) -> u64 = unsafe { mip_original(3) };
    vesuvite_hle::texevents::mips::expiring(true);
    let result = original(map);
    vesuvite_hle::texevents::mips::expiring(false);
    result
}

/// In place of `tex_stream_handle_release(&handle)`: a live handle counted
/// before the call (which clears it).
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_release(handle: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64) -> u64 = unsafe { mip_original(4) };
    // SAFETY: the title's handle dword, alive through its own call.
    if handle != 0 && unsafe { (handle as *const u32).read_unaligned() } & 0x1FFF_FFFF != 0 {
        vesuvite_hle::texevents::mips::released();
    }
    original(handle)
}

/// In place of `tex_stream_record_init_q`: seven arguments, the last three
/// on the stack (the sixth a float, passed on by its bits).
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_record_init(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(5) };
    vesuvite_hle::texevents::mips::record_made();
    original(a, b, c, d, e, f, g)
}

/// In place of `tex_stream_owner_set_band(owner, band)`: the owner's band
/// (+13 bits 4-6) read before the call.
#[cfg(feature = "diagnostics")]
extern "win64" fn mip_set_band(owner: u64, band: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "win64" fn(u64, u64) -> u64 = unsafe { mip_original(6) };
    // SAFETY: the title's owner, alive through its own call.
    let old = if owner != 0 { (unsafe { (owner as *const u8).add(13).read() } >> 4) & 7 } else { 4 };
    vesuvite_hle::texevents::mips::band_set(old, band as u8);
    original(owner, band)
}

/// Diagnostics builds: detours mip streaming's decisions and the stream
/// records' life in the image at `base`, if it is a build we have them
/// for, for the counts that follow each mip slot and the stream memory's
/// state (`vesuvite_gpu::texevents::mips`). Call before the title runs.
#[cfg(feature = "diagnostics")]
pub fn mip_counts(blake3_hex: &str, base: usize) {
    let Some(m) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.mip_counts) else {
        tracing::debug!("hook: none for this build (mip counts): mip slots are not followed");
        manifest::record("mip_counts", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    vesuvite_hle::texevents::mips::hooked(vesuvite_hle::texevents::mips::Globals {
        slots: base + m.slots,
        classes: base + m.classes,
        limits: base + m.limits,
        starved: base + m.starved,
        pressure: base + m.pressure,
        reserve: base + m.reserve,
        used: base + m.used,
        budget: base + m.budget,
        step: base + m.step,
        view: base + m.view,
        scales: base + m.scales,
        mip_bias: base + m.mip_bias,
        motion: base + m.motion,
    });
    let detours: [(&str, &vesuvite_game::hooks::Function, usize); 7] = [
        ("tex_mip_job_add_entry_q", &m.add_entry, mip_add_entry as *const () as usize),
        ("tex_mip_request_eligible_q", &m.eligible, mip_eligible as *const () as usize),
        ("tex_stream_budget_lower_caps", &m.lower_caps, mip_lower_caps as *const () as usize),
        ("tex_stream_records_expire_q", &m.expire, mip_expire as *const () as usize),
        ("tex_stream_handle_release", &m.release, mip_release as *const () as usize),
        ("tex_stream_record_init_q", &m.record_init, mip_record_init as *const () as usize),
        ("tex_stream_owner_set_band", &m.set_band, mip_set_band as *const () as usize),
    ];
    let ops: Vec<PatchOp<'_>> = detours
        .iter()
        .enumerate()
        .map(|(i, (_, f, hook))| hook_detour(base, f, *hook, &MIP_COUNTS[i]))
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for (name, f, _) in &detours {
                tracing::debug!("hook: {name} at title+{:#x} (mip counts)", f.rva);
            }
        }
        Err(e) => tracing::debug!("hook: mip counts' detours not placed: {e}"),
    }
    manifest::record_result("mip_counts", res);
}

/// TEMPORARY (phone audio): `aud_speech_line_play_q` and the two speech
/// prepares as they were.
#[cfg(feature = "diagnostics")]
static LINE_PLAY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_SOUND: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_WITH_DSP: AtomicUsize = AtomicUsize::new(0);

/// A title string of at most 96 bytes, or `-` for a null pointer.
#[cfg(feature = "diagnostics")]
fn title_str(at: usize) -> String {
    if at == 0 {
        return "-".into();
    }
    // SAFETY: a string the title reads in the same function.
    let bytes = (0..96).map(|i| unsafe { ((at + i) as *const u8).read() }).take_while(|&b| b != 0);
    String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned()
}

/// In place of `aud_speech_line_play_q(line, params)`: the function, and a
/// line naming the line, its volume type and route, the player index the
/// route set, the result and the speech sound and owner it made, which the
/// prepare lines name.
#[cfg(feature = "diagnostics")]
extern "win64" fn speech_line_play(line: usize, params: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(LINE_PLAY.load(Ordering::Acquire)) };
    // SAFETY: the title's line and its sound parameters, which the function reads.
    let ((context, other, kind), route, player) = unsafe {
        let desc = ((line + 48) as *const usize).read();
        let names = if desc == 0 {
            ("-".to_string(), "-".to_string(), u32::MAX)
        } else {
            (
                title_str((desc as *const usize).read()),
                title_str(((desc + 8) as *const usize).read()),
                ((desc + 16) as *const u32).read(),
            )
        };
        (names, ((params + 96) as *const u32).read(), ((params + 404) as *const u8).read())
    };
    let result = original(line, params);
    // SAFETY: as above; the sound the function stored, live unless its state is 6.
    let (sound, owner) = unsafe {
        let sound = ((line + 24) as *const usize).read();
        let live = sound != 0 && ((sound + 532) as *const u32).read() != 6;
        (sound, if live { ((sound + 456) as *const usize).read() } else { 0 })
    };
    tracing::debug!(
        %context,
        %other,
        volume_type = kind,
        route = format_args!("{route:#010x}"),
        player,
        played = result as u8,
        sound = format_args!("{sound:#x}"),
        owner = format_args!("{owner:#x}"),
        "speech line"
    );
    result
}

/// The last result each speech owner's prepare gave, by function.
#[cfg(feature = "diagnostics")]
fn speech_prepared(which: &'static str, owner: usize, slot: usize, result: u32) {
    static LAST: std::sync::Mutex<Option<std::collections::HashMap<(&'static str, usize), u32>>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let before = last.get_or_insert_with(Default::default).insert((which, owner), result);
    if before != Some(result) {
        tracing::debug!(
            owner = format_args!("{owner:#x}"),
            slot = format_args!("{slot:#x}"),
            before = ?before,
            result,
            "speech {which}: result changed (0 ready, 1 pending, 2 failed)"
        );
    }
}

#[cfg(feature = "diagnostics")]
extern "win64" fn speech_prepare_sound(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_SOUND.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare", owner, slot, result as u32);
    result
}

#[cfg(feature = "diagnostics")]
extern "win64" fn speech_prepare_with_dsp(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_WITH_DSP.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare with DSP presets", owner, slot, result as u32);
    result
}

/// TEMPORARY (phone audio): detours the title's speech line play and its
/// speech prepares, in a diagnostics build, to log what each line does.
/// Call before the title runs.
#[cfg(feature = "diagnostics")]
pub fn speech(blake3_hex: &str, base: usize) {
    let Some(s) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.speech) else {
        tracing::warn!("hook: none for this build (speech): no speech lines are logged");
        manifest::record("speech", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let hooks: [(&str, vesuvite_game::hooks::Function, usize, &AtomicUsize); 3] = [
        ("aud_speech_line_play_q", s.line_play, speech_line_play as *const () as usize, &LINE_PLAY),
        ("aud_speech_prepare_sound_q", s.prepare_sound, speech_prepare_sound as *const () as usize, &PREPARE_SOUND),
        ("aud_speech_prepare_with_dsp_q", s.prepare_with_dsp, speech_prepare_with_dsp as *const () as usize, &PREPARE_WITH_DSP),
    ];
    let ops: Vec<PatchOp<'_>> = hooks.iter().map(|(_, f, hook, original)| hook_detour(base, f, *hook, original)).collect();
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    match &res {
        Ok(()) => {
            for (name, f, ..) in &hooks {
                tracing::debug!("hook: {name} at title+{:#x} (speech lines)", f.rva);
            }
        }
        Err(e) => tracing::warn!("hook: speech detours not placed: {e}"),
    }
    manifest::record_result("speech", res);
}
