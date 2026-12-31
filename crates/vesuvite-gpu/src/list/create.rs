#[allow(unused_imports)]
use super::*;

pub(crate) extern "win64" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "win64" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) nodes: u32,
    pub(super) barrier_batch: u32,
}

pub(crate) extern "win64" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
pub(super) fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    let host = crate::host::host().and_then(|h| match h.new_list() {
        Ok(list) => Some(list),
        Err(e) => {
            tracing::warn!(error = %e, "command lists: no host command list");
            None
        }
    });
    object::hand_out(LIST, Box::new(List::new(kind, host, pipeline)), iid, &LIST_IIDS, out)
}

impl List {
    /// An open list that records into `host`, live from here on.
    pub(super) fn new(kind: u32, host: Option<crate::host::HostList>, pipeline: This) -> Self {
        if let Some(host) = &host {
            host.open_live();
        }
        let mut state = crate::draw::State::default();
        state.set_pipeline(pipeline);
        Self {
            object: if crate::device::newer() {
                Object::new(&NEWER_LIST_FUNCTIONS)
            } else {
                Object::new(&LIST_FUNCTIONS)
            },
            kind,
            put: [0; 5],
            reserved: [0; 64],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            memory: Default::default(),
            taken: std::sync::atomic::AtomicBool::new(false),
            syncs: std::sync::atomic::AtomicU32::new(0),
            work: Work::new(Recording::new(host, state)),
        }
    }
}

pub(super) extern "win64" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
pub(super) extern "win64" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
pub(super) extern "win64" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

pub(super) extern "win64" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
pub(super) extern "win64" fn list_release(this: This) -> u32 {
    let left = object::release_boxed::<List>(this);
    releases::empty();
    left
}
pub(super) extern "win64" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
/// What the title's thread must do itself is done here, then the list goes to the workers; nothing of that changes the answer.
pub(super) extern "win64" fn close(this: This) -> HRESULT {
    let _zone = vesuvite_tracy::zone!("list: close");
    crate::ccd::roles::closed_list();
    let Some(list) = list_of(this) else { return S_OK };
    crate::descriptor::cardrec::list_closed();
    crate::listmem::written(&list.memory.lock().unwrap_or_else(|e| e.into_inner()));
    count::closed();
    push(this, crate::packets::kinds::Close {});
    if list.work.closed() {
        job::run_closed(list);
    }
    S_OK
}
pub(super) extern "win64" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    vesuvite_tracy::title_thread_name("title: records lists");
    let _zone = vesuvite_tracy::zone!("list: reset");
    let Some(list) = list_of(this) else { return S_OK };
    let mut rec = list.work.restart();
    // A recording that was never sent gives its memory back; what a submission took goes with that (`detach`).
    let memory = std::mem::take(&mut *list.memory.lock().unwrap_or_else(|e| e.into_inner()));
    drop(memory);
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    rec.earlier.clear();
    rec.gate.clear();
    rec.worked = false;
    rec.phase = None;
    rec.tally = Default::default();
    list.taken.store(false, std::sync::atomic::Ordering::Relaxed);
    list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
    if let Recording { host: Some(host), state, .. } = &mut *rec {
        host.reset();
        host.open_live();
        crate::cardzones::own(host, crate::cardzones::START);
        state.reset(pipeline);
    }
    list.work.opened(&rec);
    drop(rec);
    releases::empty();
    S_OK
}
