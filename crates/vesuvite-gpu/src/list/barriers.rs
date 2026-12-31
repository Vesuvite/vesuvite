use vesuvite_core::faults::{FaultCounter, FaultKind};

#[allow(unused_imports)]
use super::*;

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    pub(super) kind: u32,
    pub(super) flags: u32,
    pub(super) first: This,
    pub(super) second: u64,
    pub(super) last: u64,
}

impl Barrier {
    /// The resources it names, null where it names none: a second one only between two that share memory.
    pub(crate) fn names(&self) -> [This; 2] {
        [self.first, if self.kind == 1 { self.second as usize as This } else { std::ptr::null() }]
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
pub(super) const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};
pub(super) struct SmallBuf<T: Copy + Default, const N: usize> {
    pub(super) inline: [T; N],
    pub(super) len: usize,
    pub(super) heap: Vec<T>,
}
impl<T: Copy + Default, const N: usize> SmallBuf<T, N> {
    pub(super) fn new() -> Self {
        Self { inline: [T::default(); N], len: 0, heap: Vec::new() }
    }

    pub(super) fn push(&mut self, value: T) {
        if !self.heap.is_empty() {
            self.heap.push(value);
        } else if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            self.heap.reserve(N + 1);
            self.heap.extend_from_slice(&self.inline[..self.len]);
            self.heap.push(value);
        }
    }

    pub(super) fn as_slice(&self) -> &[T] {
        if self.heap.is_empty() { &self.inline[..self.len] } else { self.heap.as_slice() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.len == 0 && self.heap.is_empty()
    }
}

/// The unordered access barriers a run of the title's barriers stands for: one global barrier, or one per buffer named.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct UavPlan {
    global: bool,
    buffers: Vec<vesuvite_gpu_abi::BufferId>,
    #[cfg(feature = "diagnostics")]
    named_buffer: bool,
}
impl UavPlan {
    /// A barrier on every resource.
    pub(super) fn global(&mut self) {
        self.global = true;
    }

    /// A barrier on a title buffer: scoped to `host`, or global if the buffer has no host buffer.
    pub(super) fn buffer(&mut self, host: Option<vesuvite_gpu_abi::BufferId>) {
        #[cfg(feature = "diagnostics")]
        {
            self.named_buffer = true;
        }
        match host {
            Some(id) if !self.buffers.contains(&id) => self.buffers.push(id),
            Some(_) => {}
            None => self.global = true,
        }
    }

    /// Whether the barriers name buffers the host resolved: they are recorded through the live recording.
    pub(super) fn names_resources(&self) -> bool {
        !self.global && !self.buffers.is_empty()
    }

    /// The backend barriers: a global one covers every scoped one.
    pub(super) fn into_barriers(self) -> Vec<vesuvite_gpu_abi::LegacyBarrier> {
        use vesuvite_gpu_abi::LegacyBarrier::Uav;
        if self.global {
            return vec![Uav { buffer: None }];
        }
        self.buffers.into_iter().map(|id| Uav { buffer: Some(id) }).collect()
    }
}

/// The host buffer behind a title buffer: the shadow that holds all of its bytes, or `None` if it has none or is split across several.
fn host_buffer_of(resource: This) -> Option<vesuvite_gpu_abi::BufferId> {
    let (bytes, width) = crate::resource::buffer_bytes(resource)?;
    crate::shadow::find(bytes as u64, width).map(|shadow| shadow.buffer)
}

/// What an aliasing barrier's side names on the host: a buffer's shadow or a texture's image already made, nothing for null or unknown.
fn aliased_resource(resource: This) -> Option<vesuvite_gpu_abi::AliasedResource> {
    use vesuvite_gpu_abi::AliasedResource;
    if resource.is_null() {
        return None;
    }
    if crate::resource::buffer_bytes(resource).is_some() {
        return host_buffer_of(resource).map(AliasedResource::Buffer);
    }
    crate::resource::host_copy_made(resource).map(|texture| AliasedResource::Image(texture.image))
}

/// An aliasing barrier is on both its resources, either of which may be null for any resource.
fn aliasing_barrier(b: &Barrier) -> vesuvite_gpu_abi::LegacyBarrier {
    vesuvite_gpu_abi::LegacyBarrier::Aliasing { before: aliased_resource(b.first), after: aliased_resource(b.second as This) }
}
pub(super) fn collect_barrier_linux(
    list: &crate::host::HostList,
    b: &Barrier,
    transitions: &mut SmallBuf<(usize, u32, u32, u32), 8>,
    uav: &mut UavPlan,
) {
    let buffer = !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some();
    if buffer {
        let _ = list.recording();
    }
    match b.kind {
        0 => {
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY == 0 && crate::resource::host_exists(b.first) {
                let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
                transitions.push((b.first as usize, subresource, before, b.last as u32));
            }
        }
        2 if !buffer => uav.global(),
        _ => {}
    }
    if buffer {
        uav.buffer(host_buffer_of(b.first));
    }
}

/// Records what the title's barriers so far stand for, in the order it gave them.
fn flush_linux(list: &crate::host::HostList, transitions: &mut SmallBuf<(usize, u32, u32, u32), 8>, uav: &mut UavPlan) {
    if !transitions.is_empty() {
        let _ = list.recording();
        crate::barriers::title_transitions(list, transitions.as_slice());
        *transitions = SmallBuf::new();
    }
    let uav = std::mem::take(uav);
    #[cfg(feature = "diagnostics")]
    if uav.named_buffer {
        crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
    }
    let named = uav.names_resources();
    let barriers = uav.into_barriers();
    if barriers.is_empty() {
        return;
    }
    if let Some(backend) = crate::backend::backend() {
        let cmd = if named { list.recording().cmd() } else { list.unnamed() };
        backend.cmd_legacy_barriers(cmd, &barriers);
    }
}

/// Records an aliasing barrier alone: through the live recording if it names a resource the host has, else on the list only.
fn record_aliasing_linux(list: &crate::host::HostList, b: &Barrier) {
    let Some(backend) = crate::backend::backend() else { return };
    let names_nothing = b.first.is_null() && b.second == 0;
    let recording = (!names_nothing).then(|| list.recording());
    let barrier = aliasing_barrier(b);
    let cmd = match (&recording, barrier) {
        (Some(recording), vesuvite_gpu_abi::LegacyBarrier::Aliasing { before, after }) if before.is_some() || after.is_some() => recording.cmd(),
        _ => list.unnamed(),
    };
    backend.cmd_legacy_barriers(cmd, &[barrier]);
}

static TITLE_ALIASING: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.lists", "legacy_aliasing_barriers")
    .what("legacy aliasing barriers in the title's calls: each claims an image's first use while it is recorded, whatever the lists' order");

pub(super) extern "win64" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    // SAFETY: the title passes `count` barriers or null.
    if let Some(barriers) = unsafe { array(barriers, count) } {
        let aliasing = barriers.iter().filter(|b| b.kind == 1).count() as u64;
        if aliasing != 0 {
            TITLE_ALIASING.add(aliasing);
        }
        append(this, |stream| stream.barriers(Some(barriers)));
    }
    0
}

pub(super) fn run_barriers(rec: &Recording, barriers: &[Barrier]) {
    let _zone = vesuvite_tracy::zone_fine!("list: barrier");
    let Some(list) = rec.host_list() else { return };
    order::barriers(list, barriers);
    let _asker = crate::frameorder::asking(crate::frameorder::TITLE);
    let mut transitions: SmallBuf<(usize, u32, u32, u32), 8> = SmallBuf::new();
    let mut uav = UavPlan::default();
    for b in barriers {
        if b.kind == 1 {
            flush_linux(list, &mut transitions, &mut uav);
            record_aliasing_linux(list, b);
        } else {
            collect_barrier_linux(list, b, &mut transitions, &mut uav);
        }
    }
    flush_linux(list, &mut transitions, &mut uav);
}

#[cfg(test)]
mod uav_plan_tests {
    use super::UavPlan;
    use vesuvite_gpu_abi::{BufferId, LegacyBarrier};

    const A: BufferId = BufferId::from_parts(1, 1);
    const B: BufferId = BufferId::from_parts(2, 1);

    #[test]
    fn no_barrier_names_nothing_to_record() {
        assert!(UavPlan::default().into_barriers().is_empty());
    }

    #[test]
    fn a_resolved_buffer_is_scoped_to_its_host_buffer() {
        let mut plan = UavPlan::default();
        plan.buffer(Some(A));
        assert!(plan.names_resources());
        assert_eq!(plan.into_barriers(), vec![LegacyBarrier::Uav { buffer: Some(A) }]);
    }

    #[test]
    fn buffers_of_one_host_buffer_are_recorded_once_and_others_each() {
        let mut plan = UavPlan::default();
        for host in [A, B, A] {
            plan.buffer(Some(host));
        }
        assert_eq!(
            plan.into_barriers(),
            vec![LegacyBarrier::Uav { buffer: Some(A) }, LegacyBarrier::Uav { buffer: Some(B) }]
        );
    }

    #[test]
    fn a_buffer_with_no_host_buffer_is_global() {
        let mut plan = UavPlan::default();
        plan.buffer(None);
        assert!(!plan.names_resources());
        assert_eq!(plan.into_barriers(), vec![LegacyBarrier::Uav { buffer: None }]);
    }

    #[test]
    fn a_global_barrier_covers_the_scoped_ones() {
        let mut plan = UavPlan::default();
        plan.buffer(Some(A));
        plan.global();
        assert!(!plan.names_resources());
        assert_eq!(plan.into_barriers(), vec![LegacyBarrier::Uav { buffer: None }]);
    }
}

#[cfg(test)]
mod aliasing_tests {
    use super::{Barrier, TITLE_ALIASING, UAV_BARRIER, barrier};
    use crate::list::work::tests::{TitleList, global};

    #[test]
    fn the_titles_aliasing_barriers_are_counted_at_the_call() {
        let _global = global();
        let list = TitleList::new();
        let aliasing = Barrier { kind: 1, ..UAV_BARRIER };
        let before = TITLE_ALIASING.get();
        barrier(list.0, 3, [aliasing, UAV_BARRIER, aliasing].as_ptr());
        barrier(list.0, 1, &UAV_BARRIER);
        assert_eq!(TITLE_ALIASING.get(), before + 2);
        assert!(list.work().holds(), "none has run");
    }
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    let _ = list.recording();
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        list.uses(resource, &copy, state);
    }
}
