//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! A method does what must be done in the title's call and appends a packet
//! of its arguments (`crate::packets`); the packets run in order into a host
//! command list (decision 0007, [`run`]), with list workers from the time enough of them wait, at the latest at the list's submission.
//! Draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::packets::kinds as packet;
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: the memory [`allocate_upload`] hands
    /// out from (`crate::listmem`), the list's until it is reset.
    memory: std::sync::Mutex<Vec<crate::listmem::Chunk>>,
    /// A submission took the host side since the title last reset the
    /// list ([`taking`]).
    taken: std::sync::atomic::AtomicBool,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    syncs: std::sync::atomic::AtomicU32,
    /// What the calls record into, which other threads reach too.
    work: std::sync::Arc<Work>,
}

impl Drop for List {
    fn drop(&mut self) {
        self.memory.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        self.work.abandon();
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
struct Part {
    waits: Vec<ValueWait>,
    host: Box<crate::host::HostList>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, behind everything the title recorded so far: for the upscaler, whose
/// answer the title waits for.
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    settle_for(this, Cause::Upscaler);
    let Some(mut rec) = locked(this) else { return };
    let Recording { host: Some(host), state, .. } = &mut *rec else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    f(host, state);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    locked(this).map_or_else(Vec::new, |rec| rec.hosts().map(|h| h.unnamed().raw() as usize).collect())
}

/// The host list a title list records into, as the report's lines name it.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_named(this: This) -> String {
    match locked(this).as_ref().and_then(|rec| rec.host_list()) {
        Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
        None => format!("title {this:?}"),
    }
}

/// Whether the command list `this` of the title's is one of ours.
fn is_ours(this: This) -> bool {
    // SAFETY: the title passes a command list, ours or not: an object whose first field is its function table.
    !this.is_null() && [LIST_FUNCTIONS.0.as_ptr(), NEWER_LIST_FUNCTIONS.0.as_ptr()].map(|table| table.cast()).contains(&unsafe { this.cast::<*const ()>().read() })
}

/// Runs `f` on the host list and draw state of the title's list `this`, if it is one of
/// ours (its function table is ours) and has a host list: for work of the layer's that a
/// hooked call of the title records in the middle of the list (`crate::rt`), behind
/// everything the title recorded so far. The caller holds no lock that a run of packets takes.
pub(crate) fn with_recording<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    if !is_ours(this) {
        return None;
    }
    settle_for(this, Cause::Rays);
    let mut rec = locked(this)?;
    let Recording { host, state, .. } = &mut *rec;
    let host = host.as_ref()?;
    let _ = host.recording();
    Some(f(host, state))
}

pub(crate) mod asof;

pub(crate) mod named;

mod count;
pub(crate) use count::{packets_line, placed_evicted};

mod run;
pub(crate) use run::running;

mod waiting;

mod work;
#[allow(unused_imports)]
pub(crate) use work::*;

mod pagerheld;
#[cfg(test)]
pub(crate) use pagerheld::test_counted;
pub(crate) use pagerheld::{Lay, pager_released};

pub(crate) mod releases;
pub(crate) use releases::waits_at;

mod timeline;
pub(crate) use timeline::waits_lines;

mod job;
#[cfg(test)]
pub(crate) use job::settle;
pub(crate) use job::settle_submitted;

mod detach;
#[allow(unused_imports)]
pub use detach::*;

mod create;
#[allow(unused_imports)]
pub use create::*;

mod barriers;
#[allow(unused_imports)]
pub use barriers::*;

mod copy;
#[allow(unused_imports)]
pub use copy::*;

mod clear;
#[allow(unused_imports)]
pub use clear::*;

/// `DispatchX` calls since the last report line, by the value of their
/// flags.
#[cfg(feature = "diagnostics")]
static DISPATCH_X: std::sync::Mutex<std::collections::BTreeMap<u32, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`USE_THREAD_DIMENSIONS`] that reached the
/// host since the last report line: the threads they asked for and the
/// groups dispatched for them.
#[cfg(feature = "diagnostics")]
static DISPATCH_X_RUN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    DISPATCH_X_RUN[0].fetch_add(threads, std::sync::atomic::Ordering::Relaxed);
    DISPATCH_X_RUN[1].fetch_add(groups, std::sync::atomic::Ordering::Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    let by = std::mem::take(&mut *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()));
    let by: Vec<String> = by.iter().map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames)).collect();
    let [threads, groups] =
        [0, 1].map(|k| DISPATCH_X_RUN[k].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` in `DispatchX`'s
/// flags: x, y and z count threads, not thread groups; such a dispatch
/// runs the groups that hold the threads it counts.
const USE_THREAD_DIMENSIONS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`: a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags` (the ray-tracing builder
/// dispatches this way). Of them [`USE_THREAD_DIMENSIONS`] is followed;
/// bit 15, waves of 32 lanes, is the program's own.
extern "win64" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    #[cfg(feature = "diagnostics")]
    {
        *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()).entry(flags).or_default() += 1;
    }
    state::dispatch_x(this, x, y, z, flags & USE_THREAD_DIMENSIONS != 0);
}

/// `BeginQuery(heap, type, index)`: an occlusion query runs on the host
/// (`crate::query`).
extern "win64" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    push(this, packet::BeginQuery { heap, kind, index });
}

/// `EndQuery(heap, type, index)`, likewise.
extern "win64" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    push(this, packet::EndQuery { heap, kind, index });
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run ([`run`]).
extern "win64" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    crate::query::resolving(kind, count);
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        crate::query::resolve_refused();
        return;
    };
    push(this, packet::ResolveQueries { heap, kind, first, count, data: data as u64, size, offset });
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "win64" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    push(this, packet::Pipeline { pipeline });
}

/// Pipeline syncs `(flags, control, address, size)`: the cache
/// write-back or invalidate (vt+0x418 on newer lists) and the wait for
/// earlier work (vt+0x420) of the title's setup lists, and one cache action
/// a list after a texture is created.
extern "win64" fn sync_cache(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    push(this, packet::SyncCache { flags, control });
}

/// The wait for earlier work of the pipeline syncs ([`sync_cache`]); the submission asks how many a list has ([`taking`]).
extern "win64" fn sync_wait(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    if let Some(list) = list_of(this) {
        list.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    push(this, packet::SyncWait { flags, control });
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "win64" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions and its per-geometry records there and binds
/// them as root views (and wrote through our old `E_NOTIMPL` as a
/// pointer). It is card memory at its own address (`crate::listmem`): the
/// title writes where the card reads, and a root view bound inside it needs
/// nothing told.
extern "win64" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _zone = vesuvite_tracy::zone_fine!("list: allocate upload");
    let Some(list) = list_of(this) else {
        return std::ptr::null_mut();
    };
    let mut chunks = list.memory.lock().unwrap_or_else(|e| e.into_inner());
    // (both 32 bits wide: the upper halves of their registers are not the title's)
    crate::listmem::allocate(&mut chunks, size as usize, alignment as usize).map_or(std::ptr::null_mut(), |at| at as *mut u8)
}

/// The `count` items the title passes at `items`; `None` for a null array.
///
/// # Safety
/// `items` is null or points to `count` items that live through the call.
unsafe fn array<'a, T>(items: *const T, count: u32) -> Option<&'a [T]> {
    if count == 0 {
        return (!items.is_null()).then_some(&[]);
    }
    // SAFETY: the caller's promise.
    unsafe { crate::packets::given(items, count) }
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "win64" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
mod state;

fn count_draw() {
    crate::ccd::roles::recorded();
    // Only the debug report of attempted commands reads these counters.
    // Leave the native-frame and optional card timing measurements alone.
    if cfg!(feature = "diagnostics") { DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    crate::framewaits::happened(crate::framewaits::Then::Draw);
}

/// D3D12 indirect argument types, and the console's single-pass dispatch.
mod argument {
    pub(super) const DRAW: u32 = 0;
    pub(super) const DRAW_INDEXED: u32 = 1;
    pub(super) const DISPATCH: u32 = 2;
    pub(super) const ROOT_FIRST: u32 = 3;
    pub(super) const ROOT_LAST: u32 = 8;
    pub(super) const DISPATCH_MESH: u32 = 10;
    pub(super) const DISPATCH_SINGLE: u32 = 105;
}

/// Why a list-level `ExecuteIndirect` or indirect `DispatchMeshX` did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectRefusal {
    NoSignature,
    RootArguments,
    UnsupportedArguments,
    Operands,
    NotRun,
    MeshX,
}

impl IndirectRefusal {
    pub(crate) const ALL: [Self; 6] = [
        Self::NoSignature,
        Self::RootArguments,
        Self::UnsupportedArguments,
        Self::Operands,
        Self::NotRun,
        Self::MeshX,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::NoSignature => "no_signature",
            Self::RootArguments => "root_arguments",
            Self::UnsupportedArguments => "unsupported_arguments",
            Self::Operands => "operands",
            Self::NotRun => "not_run",
            Self::MeshX => "mesh_x",
        }
    }
}

#[cfg(test)]
pub(crate) static COUNTER_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

static INDIRECT_BY: [std::sync::atomic::AtomicU64; IndirectRefusal::ALL.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; IndirectRefusal::ALL.len()];

/// Counts one indirect execution that did not run.
pub(crate) fn count_indirect_refused(why: IndirectRefusal) {
    INDIRECT_BY[why as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    take_indirect_by_reason().iter().sum()
}

/// Per-reason indirect refusals since the last call, in [`IndirectRefusal::ALL`] order.
pub(crate) fn take_indirect_by_reason() -> [u64; IndirectRefusal::ALL.len()] {
    std::array::from_fn(|i| INDIRECT_BY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The record kind a signature's arguments run as; root arguments (constants, views) change state per record, which the host cannot replay from GPU-written records.
fn signature_kind(args: &[[u32; 4]]) -> Result<u32, IndirectRefusal> {
    use argument::*;
    if args.iter().any(|a| (ROOT_FIRST..=ROOT_LAST).contains(&a[0])) {
        return Err(IndirectRefusal::RootArguments);
    }
    match args {
        [[DRAW | DRAW_INDEXED | DISPATCH | DISPATCH_MESH, ..]] => Ok(args[0][0]),
        [[DISPATCH_SINGLE, ..]] => Ok(DISPATCH),
        _ => Err(IndirectRefusal::UnsupportedArguments),
    }
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset)`: the signature and both buffers are resolved here.
extern "win64" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        count_indirect_refused(IndirectRefusal::NoSignature);
        return;
    };
    let within = |buffer: This, offset: u64| crate::resource::buffer_bytes(buffer).map(|(p, _)| p as u64 + offset);
    push(
        this,
        packet::ExecuteIndirect {
            signature,
            kind: signature_kind(args),
            stride,
            max,
            address: within(arguments, offset),
            counted: !count.is_null(),
            counter: within(count, count_offset),
        },
    );
}

fn count_dispatch() {
    crate::ccd::roles::recorded();
    if cfg!(feature = "diagnostics") { DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

mod order;

mod waits;
#[allow(unused_imports)]
pub use waits::*;

mod tables;
#[allow(unused_imports)]
pub use tables::*;

/// An allocator and an open list on it, made as a newer title makes them.
#[cfg(test)]
pub(crate) fn test_newer_list() -> (This, This) {
    crate::device::newer_for_test();
    let (mut allocator, mut list): (This, This) = (std::ptr::null(), std::ptr::null());
    assert_eq!(create_allocator(std::ptr::null(), 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
    assert_eq!(create_list(std::ptr::null(), 0, 0, allocator, std::ptr::null(), &LIST_IIDS[0], &mut list), S_OK);
    (allocator, list)
}

/// What the title's `list` goes by: the number of its recording's job, and the commands of its host list.
#[cfg(test)]
pub(crate) fn test_names(list: This) -> (u64, vesuvite_gpu_abi::CmdListHandle) {
    let work = &list_of(list).expect("a list of ours").work;
    (work.serial(), work.lock().host_list().expect("a host list").unnamed())
}

#[cfg(all(test, target_os = "linux"))]
mod stencil_card;

#[cfg(test)]
mod tests {
    use super::{IndirectRefusal, argument, count_indirect_refused, signature_kind, take_indirect, take_indirect_by_reason};

    fn arg(kind: u32) -> [u32; 4] {
        [kind, 0, 0, 0]
    }

    #[test]
    fn single_argument_signatures_run_as_their_record_kind() {
        assert_eq!(signature_kind(&[arg(argument::DRAW)]), Ok(0));
        assert_eq!(signature_kind(&[arg(argument::DRAW_INDEXED)]), Ok(1));
        assert_eq!(signature_kind(&[arg(argument::DISPATCH)]), Ok(2));
        assert_eq!(signature_kind(&[arg(argument::DISPATCH_MESH)]), Ok(10));
        assert_eq!(signature_kind(&[arg(argument::DISPATCH_SINGLE)]), Ok(argument::DISPATCH));
    }

    #[test]
    fn every_root_argument_type_is_refused_as_root_arguments() {
        for root in argument::ROOT_FIRST..=argument::ROOT_LAST {
            assert_eq!(signature_kind(&[arg(root)]), Err(IndirectRefusal::RootArguments), "type {root}");
            assert_eq!(signature_kind(&[[root, 1, 0, 4], arg(argument::DRAW)]), Err(IndirectRefusal::RootArguments), "type {root} before a draw");
            assert_eq!(signature_kind(&[arg(argument::DISPATCH), [root, 2, 0, 0]]), Err(IndirectRefusal::RootArguments), "type {root} after a dispatch");
        }
    }

    #[test]
    fn empty_rays_and_multiple_action_signatures_are_unsupported() {
        assert_eq!(signature_kind(&[]), Err(IndirectRefusal::UnsupportedArguments));
        assert_eq!(signature_kind(&[arg(9)]), Err(IndirectRefusal::UnsupportedArguments));
        assert_eq!(signature_kind(&[arg(argument::DRAW), arg(argument::DISPATCH)]), Err(IndirectRefusal::UnsupportedArguments));
    }

    #[test]
    fn refusals_are_counted_per_reason_and_drained() {
        let _guard = super::COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_indirect_by_reason();
        count_indirect_refused(IndirectRefusal::MeshX);
        count_indirect_refused(IndirectRefusal::MeshX);
        count_indirect_refused(IndirectRefusal::RootArguments);
        let by = take_indirect_by_reason();
        for (i, why) in IndirectRefusal::ALL.iter().enumerate() {
            let want = match why {
                IndirectRefusal::MeshX => 2,
                IndirectRefusal::RootArguments => 1,
                _ => 0,
            };
            assert_eq!(by[i], want, "{}", why.name());
        }
        assert_eq!(take_indirect_by_reason(), [0; IndirectRefusal::ALL.len()]);
        count_indirect_refused(IndirectRefusal::Operands);
        count_indirect_refused(IndirectRefusal::NotRun);
        assert_eq!(take_indirect(), 2);
        assert_eq!(take_indirect(), 0);
    }
}
