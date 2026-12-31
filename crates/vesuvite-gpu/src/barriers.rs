//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). What the backend's own clamp writes, the backend orders.
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
#[allow(dead_code)]
const SYNC_VERTEX_SHADING: u32 = 0x8;
#[allow(dead_code)]
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
#[allow(dead_code)]
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_COMPUTE_UNORDERED_ACCESS: u32 = 26;

fn is_uav_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS)
}
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
const LAYOUT_DIRECT_COPY_DEST: u32 = 23;
const LAYOUT_COMPUTE_GENERIC_READ: u32 = 25;
const LAYOUT_COMPUTE_SHADER_RESOURCE: u32 = 27;
const LAYOUT_COMPUTE_COPY_SOURCE: u32 = 28;
const LAYOUT_COMPUTE_COPY_DEST: u32 = 29;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping (`gctx_state_code_to_barrier_sync` 0x144E3A780) gives, ORed by its global barrier.
const SYNC_IMAGE: u32 =
    0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | SYNC_NON_PIXEL_SHADING;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    pub(crate) image: vesuvite_gpu_abi::ImageId,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23 | 26 | 29)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        layout if is_uav_layout(layout) && depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    }
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    match side(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(
    texture: &std::sync::Arc<crate::resource::HostTexture>,
    access: u32,
    txn: &mut crate::resource::LayoutTxn,
    phase: u32,
) -> (Vec<Texture>, Vec<Texture>) {
    #[cfg(test)]
    crate::host::test_gate::pause(crate::host::test_gate::Site::StagingBracket);
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts_in(Some(txn)) {
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(texture.image, sub, layout, access);
        if layout == LAYOUT_UNDEFINED {
            texture.stage(txn, phase, sub, LAYOUT_COMMON);
        }
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

fn layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS => {
            (SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS)
        }
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE | LAYOUT_COMPUTE_SHADER_RESOURCE => {
            (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE)
        }
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => {
            (SYNC_COPY, ACCESS_COPY_SOURCE)
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => {
            (SYNC_COPY, ACCESS_COPY_DEST)
        }
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        LAYOUT_SHADING_RATE_SOURCE => (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => (
            SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_RESOLVE,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_DEPTH_STENCIL_READ | ACCESS_RESOLVE_SOURCE,
        ),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

fn state_sync_access(state: u32) -> (u32, u32) {
    const KNOWN: u32 = 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x100_0000;
    let s = crate::host::texture_state(state);
    if s == 0 || (s & !KNOWN) != 0 {
        return (SYNC_ALL, ACCESS_COMMON);
    }
    let mut sync = SYNC_NONE;
    let mut access = 0u32;
    if s & 0x4 != 0 {
        sync |= SYNC_RENDER_TARGET;
        access |= ACCESS_RENDER_TARGET;
    }
    if s & 0x8 != 0 {
        sync |= SYNC_ALL_SHADING;
        access |= ACCESS_UNORDERED_ACCESS;
    }
    if s & 0x10 != 0 {
        sync |= SYNC_DEPTH_STENCIL;
        access |= ACCESS_DEPTH_STENCIL_WRITE;
    }
    if s & 0x20 != 0 {
        sync |= SYNC_DEPTH_STENCIL;
        access |= ACCESS_DEPTH_STENCIL_READ;
    }
    if s & 0x40 != 0 {
        sync |= SYNC_NON_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
    }
    if s & 0x80 != 0 {
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
    }
    if s & 0x400 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_DEST;
    }
    if s & 0x800 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_SOURCE;
    }
    if s & 0x1000 != 0 {
        sync |= SYNC_RESOLVE;
        access |= ACCESS_RESOLVE_DEST;
    }
    if s & 0x2000 != 0 {
        sync |= SYNC_RESOLVE;
        access |= ACCESS_RESOLVE_SOURCE;
    }
    if s & 0x100_0000 != 0 {
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADING_RATE_SOURCE;
    }
    (sync, access)
}

pub(crate) fn around(image: vesuvite_gpu_abi::ImageId, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let (sync, held) = layout_sync_access(layout);
    let return_layout = if layout == LAYOUT_UNDEFINED { LAYOUT_COMMON } else { layout };
    let (ret_sync, ret_access) = layout_sync_access(return_layout);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], image, sub, flags: 0 },
        Texture { sync: [used, ret_sync], access: [access, ret_access], layout: [to, return_layout], image, sub, flags: 0 },
    ]
}

#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(image: vesuvite_gpu_abi::ImageId, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(image, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

pub(crate) fn record_textures(cmd: vesuvite_gpu_abi::CmdListHandle, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    record(cmd, &[], barriers);
}

pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    let image = texture.image;
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            image,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            image,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// The resources the title's barrier groups name, for `crate::frameorder`.
pub(crate) fn named(count: u32, groups: *const u8) -> Vec<crate::frameorder::Touch> {
    use crate::frameorder::{Images, Touch, Via, image_place, of_buffer};
    let mut found = Vec::new();
    if groups.is_null() || count > MOST_GROUPS {
        return found;
    }
    // SAFETY: the title passes `count` groups.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for group in groups.iter().filter(|g| !g.records.is_null() && g.count <= MOST_RECORDS) {
        let n = group.count as usize;
        let places: Vec<_> = match group.kind {
            // SAFETY: the group holds `count` buffer barriers.
            GROUP_BUFFER => unsafe { std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), n) }
                .iter()
                .map(|r| of_buffer(r.resource as crate::object::This, r.offset, r.size))
                .collect(),
            // SAFETY: the group holds `count` texture barriers.
            GROUP_TEXTURE => unsafe { std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), n) }
                .iter()
                .map(|r| {
                    let [mip, mips, slice, slices, plane, planes] = r.sub;
                    let part = if mip == ALL_SUBRESOURCES || mips == 0 { Images::WHOLE } else { Images { mips: (mip, mips), slices: (slice, slices), planes: (plane, planes) } };
                    image_place(r.resource as crate::object::This, part)
                })
                .collect(),
            _ => Vec::new(),
        };
        found.extend(places.into_iter().flatten().map(|place| Touch::new(place, Via::Barrier, true, true)));
    }
    found
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_COMMON || after == ACCESS_COMMON {
            return after == ACCESS_COMMON && before != ACCESS_NO_ACCESS;
        }
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        let textures = (before | after) & LAYOUTS.iter().fold(0, |all, l| all | l);
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether both syncs are shader stages and both accesses are CBV, SRV or UAV bits.
    #[allow(dead_code)]
    pub(crate) fn shader_only(&self) -> bool {
        const SYNCS: u32 = SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_NON_PIXEL_SHADING
            | SYNC_ALL_SHADING;
        const ACCESSES: u32 = ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS;
        self.sync.iter().all(|&s| s != SYNC_NONE && s & !SYNCS == 0)
            && self.access.iter().all(|&a| a != ACCESS_COMMON && a & !ACCESSES == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

mod reads;
#[allow(unused_imports)]
pub use reads::*;

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    let _asker = crate::frameorder::asking("wait around a copy or query");
    record(list.unnamed(), &[wait.global()], &[]);
}

fn compact_globals(globals: &[Global]) -> Vec<Global> {
    let mut out = Vec::with_capacity(globals.len());
    for &g in globals {
        if g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE {
            continue;
        }
        if !out.contains(&g) {
            out.push(g);
        }
    }
    out
}

fn record(cmd: vesuvite_gpu_abi::CmdListHandle, globals: &[Global], textures: &[Texture]) {
    let compacted = compact_globals(globals);
    if compacted.is_empty() && textures.is_empty() {
        return;
    }
    let g: Vec<vesuvite_gpu_abi::GlobalBarrier> = compacted
        .iter()
        .map(|b| vesuvite_gpu_abi::GlobalBarrier { sync: b.sync, access: b.access })
        .collect();
    let t: Vec<vesuvite_gpu_abi::TextureBarrier> = textures
        .iter()
        .map(|b| vesuvite_gpu_abi::TextureBarrier {
            sync: b.sync,
            access: b.access,
            layout: b.layout,
            image: b.image,
            sub: b.sub,
            discard: (b.flags & 1) != 0,
        })
        .collect();
    crate::backend::require_backend().cmd_barrier(cmd, &g, &t, &[]);
}

/// Records the wait `wait` of the layer's own onto `cmd`, with no site stats.
pub(crate) fn wait_cmd(cmd: vesuvite_gpu_abi::CmdListHandle, wait: Wait) {
    record(cmd, &[wait.global()], &[]);
}

/// `VSV_VK_UAV_NARROW=1`, off unless set.
pub(crate) fn uav_narrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_uav_narrow(std::env::var("VSV_VK_UAV_NARROW").ok().as_deref()))
}

fn parse_uav_narrow(val: Option<&str>) -> bool {
    val == Some("1")
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        for (texture, &(at, says)) in read.textures.iter().zip(&read.says) {
            list.stated(&read.copies[at], texture.sub, texture.layout[1], says);
        }
        let into_shaders = |how: &crate::host::StencilMove| matches!(how, crate::host::StencilMove::IntoShaders { .. });
        for (at, twin, how) in read.stencils.iter().filter(|s| !into_shaders(&s.2)) {
            list.stencil_moved(&read.copies[*at], twin, *how);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
            list.twin_out(&read.copies[*at], twin, *sub);
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            record(
                if read.textures.is_empty() { list.unnamed() } else { list.recording().cmd() },
                &read.kept,
                &read.textures,
            );
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
            list.twin_in(&read.copies[*at], twin, *sub);
        }
        for (at, twin, how) in read.stencils.iter().filter(|s| into_shaders(&s.2)) {
            list.stencil_moved(&read.copies[*at], twin, *how);
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.stencils.clear();
        read.orders_indirect
    })
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    title_transitions(list, &[(resource, subresource, before, after)]);
}

pub(crate) fn title_transitions(list: &HostList, items: &[(usize, u32, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let records: Vec<TextureRecord> = items
        .iter()
        .map(|&(resource, subresource, before, after)| {
            let (before_sync, before_access) = state_sync_access(before);
            let (after_sync, after_access) = state_sync_access(after);
            TextureRecord {
                sync: [before_sync, after_sync],
                access: [before_access, after_access],
                layout: [state_layout(before), state_layout(after)],
                resource,
                sub: [subresource, 0, 0, 0, 0, 0],
                flags: 0,
                _pad: 0,
            }
        })
        .collect();
    let group = Group { kind: GROUP_TEXTURE, count: records.len() as u32, records: records.as_ptr().cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    crate::frameorder::barrier(list, Vec::new);
    let _asker = crate::frameorder::asking(crate::frameorder::TITLE);
    record(list.unnamed(), &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

mod track;
#[allow(unused_imports)]
pub use track::*;

#[cfg(test)]
mod narrow_tests;

#[cfg(test)]
mod barrier_narrow_elision_tests {
    use super::*;

    #[test]
    fn around_narrows_known_layouts_and_fails_closed_for_common_and_undefined_return() {
        let img = vesuvite_gpu_abi::ImageId::from_parts(7, 1);
        let [to_copy, from_copy] = around(img, WHOLE, LAYOUT_RENDER_TARGET, ACCESS_COPY_SOURCE);
        assert_eq!(to_copy.sync, [SYNC_RENDER_TARGET, SYNC_COPY]);
        assert_eq!(to_copy.access, [ACCESS_RENDER_TARGET, ACCESS_COPY_SOURCE]);
        assert_eq!(from_copy.sync, [SYNC_COPY, SYNC_RENDER_TARGET]);
        assert_eq!(from_copy.access, [ACCESS_COPY_SOURCE, ACCESS_RENDER_TARGET]);
        assert_eq!(to_copy.layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
        assert_eq!(from_copy.layout, [LAYOUT_COPY_SOURCE, LAYOUT_RENDER_TARGET]);

        let [to_srv, from_srv] = around(img, WHOLE, LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE);
        assert_eq!(to_srv.sync, [SYNC_DEPTH_STENCIL, SYNC_ALL_SHADING]);
        assert_eq!(to_srv.access, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE]);
        assert_eq!(from_srv.sync, [SYNC_ALL_SHADING, SYNC_DEPTH_STENCIL]);
        assert_eq!(from_srv.access, [ACCESS_SHADER_RESOURCE, ACCESS_DEPTH_STENCIL_WRITE]);

        let [common_to, common_from] = around(img, WHOLE, LAYOUT_COMMON, ACCESS_COPY_DEST);
        assert_eq!(common_to.sync, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(common_to.access, [ACCESS_COMMON, ACCESS_COPY_DEST]);
        assert_eq!(common_from.sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(common_from.access, [ACCESS_COPY_DEST, ACCESS_COMMON]);

        let [undef_to, undef_from] = around(img, WHOLE, LAYOUT_UNDEFINED, ACCESS_COPY_DEST);
        assert_eq!(undef_to.sync, [SYNC_NONE, SYNC_COPY]);
        assert_eq!(undef_to.access, [ACCESS_NO_ACCESS, ACCESS_COPY_DEST]);
        assert_eq!(undef_from.sync, [SYNC_COPY, SYNC_ALL]);
        assert_eq!(undef_from.access, [ACCESS_COPY_DEST, ACCESS_COMMON]);
        assert_eq!(undef_from.layout, [LAYOUT_COPY_DEST, LAYOUT_COMMON]);
    }

    #[test]
    fn state_sync_access_narrows_known_legacy_states_and_fails_closed_for_common_or_unknown() {
        assert_eq!(state_sync_access(0), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(state_sync_access(0x4), (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET));
        assert_eq!(state_sync_access(0x8), (SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS));
        assert_eq!(state_sync_access(0x10), (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE));
        assert_eq!(state_sync_access(0x20), (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ));
        assert_eq!(state_sync_access(0x40), (SYNC_NON_PIXEL_SHADING, ACCESS_SHADER_RESOURCE));
        assert_eq!(state_sync_access(0x80), (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE));
        assert_eq!(
            state_sync_access(0x40 | 0x80),
            (SYNC_NON_PIXEL_SHADING | SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE)
        );
        assert_eq!(state_sync_access(0x400), (SYNC_COPY, ACCESS_COPY_DEST));
        assert_eq!(state_sync_access(0x800), (SYNC_COPY, ACCESS_COPY_SOURCE));
        assert_eq!(state_sync_access(0x1000), (SYNC_RESOLVE, ACCESS_RESOLVE_DEST));
        assert_eq!(state_sync_access(0x2000), (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE));
        assert_eq!(state_sync_access(0x100_0000), (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE));
        assert_eq!(state_sync_access(0x40_0000), (SYNC_ALL, ACCESS_COMMON));
    }

    #[test]
    fn layout_sync_access_fails_closed_for_displayed_common_and_unknown() {
        assert_eq!(layout_sync_access(LAYOUT_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(LAYOUT_DISPLAYED), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(999), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(LAYOUT_UNORDERED_ACCESS), (SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS));
        assert_eq!(layout_sync_access(LAYOUT_COPY_SOURCE), (SYNC_COPY, ACCESS_COPY_SOURCE));
    }

    #[test]
    fn compact_globals_drops_sync_none_dedups_and_preserves_read_to_read_chains() {
        let none_before = Global { sync: [SYNC_NONE, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] };
        let none_after = Global { sync: [SYNC_COPY, SYNC_NONE], access: [ACCESS_COPY_DEST, ACCESS_NO_ACCESS] };
        let non_pixel_to_pixel = Global {
            sync: [SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let pixel_to_compute = Global {
            sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let raw = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let war = Global {
            sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        };
        let exec_only = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
        };
        let compacted = compact_globals(&[
            none_before,
            non_pixel_to_pixel,
            non_pixel_to_pixel,
            pixel_to_compute,
            raw,
            raw,
            war,
            none_after,
            FULL,
            FULL,
            exec_only,
        ]);
        assert_eq!(compacted, vec![non_pixel_to_pixel, pixel_to_compute, raw, war, FULL, exec_only]);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats;
