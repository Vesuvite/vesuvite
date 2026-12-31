use super::{This, append, array, checked, push};
use crate::descriptor::{TargetRef, cardrec};
use crate::draw::{IndexView, VertexView};
use crate::packets::check::views::Use;
use crate::packets::kinds as packet;
use vesuvite_gpu_abi::{Rect as RECT, Viewport as D3D12_VIEWPORT};

pub(super) extern "win64" fn topology(this: This, topology: u32) {
    push(this, packet::Topology { topology });
}
pub(super) extern "win64" fn viewports(
    this: This,
    count: u32,
    viewports: *const D3D12_VIEWPORT,
) {
    // SAFETY: the title passes `count` viewports or null.
    append(this, |stream| stream.viewports(unsafe { array(viewports, count) }));
}
pub(super) extern "win64" fn scissors(this: This, count: u32, rects: *const RECT) {
    // SAFETY: the title passes `count` rectangles or null.
    append(this, |stream| stream.scissors(unsafe { array(rects, count) }));
}
pub(super) extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
    // SAFETY: the title passes four floats or null.
    push(this, packet::BlendFactor { factor: unsafe { factor.as_ref() }.copied() });
}
pub(super) extern "win64" fn stencil_ref(this: This, reference: u32) {
    push(this, packet::StencilRef { reference });
}
pub(super) extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
    push(this, packet::DepthBounds { min, max });
}
pub(super) extern "win64" fn quad_mask(this: This, mask: u64) {
    push(this, packet::QuadMask { mask });
}
/// A list has two heaps at most; more are ignored.
pub(super) extern "win64" fn heaps(this: This, count: u32, heaps: *const This) {
    // SAFETY: the title passes `count` heaps or null.
    append(this, |stream| stream.heaps(unsafe { array(heaps, count.min(2)) }));
}
pub(super) extern "win64" fn compute_table(this: This, slot: u32, handle: u64) {
    table(this, true, slot, handle);
}
pub(super) extern "win64" fn graphics_table(this: This, slot: u32, handle: u64) {
    table(this, false, slot, handle);
}
/// The thread's note of the fill is taken here, on the thread that filled; the count of writes shows whoever runs the bind whether a persistent table changed since.
fn table(this: This, compute: bool, slot: u32, handle: u64) {
    let note = cardrec::bound(handle, super::work::live_of(this));
    let writes = match note {
        // The binds of slot lists read the title's own table, version or not.
        cardrec::TableNote::Version(_) | cardrec::TableNote::Nothing => persistent_writes(handle),
        cardrec::TableNote::Fill(_) => None,
    };
    checked(this, |sheet| sheet.table(compute, slot, handle, &note));
    append(this, |stream| stream.table(compute, slot, handle, note, writes));
}
/// The writes so far into the persistent table at `handle`, if one is there.
pub(super) fn persistent_writes(handle: u64) -> Option<u64> {
    match crate::tablefill::unfilled(handle) {
        crate::tablefill::Described::Persistent(i) => Some(crate::tablefill::writes(i)),
        _ => None,
    }
}
pub(super) extern "win64" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
    append(this, |stream| stream.constants(true, slot, offset, Some(&[value])));
}
pub(super) extern "win64" fn graphics_constant(
    this: This,
    slot: u32,
    value: u32,
    offset: u32,
) {
    append(this, |stream| stream.constants(false, slot, offset, Some(&[value])));
}
pub(super) extern "win64" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    // SAFETY: the title passes `count` values or null.
    append(this, |stream| stream.constants(true, slot, offset, unsafe { array(values, count) }));
}
pub(super) extern "win64" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    // SAFETY: the title passes `count` values or null.
    append(this, |stream| stream.constants(false, slot, offset, unsafe { array(values, count) }));
}
fn root_view(this: This, view: packet::RootView) {
    checked(this, |sheet| sheet.views(Use::Root, [(view.address, 1)]));
    push(this, view);
}
/// Root constant buffer, shader resource and unordered access views.
pub(super) extern "win64" fn compute_view(this: This, slot: u32, address: u64) {
    #[cfg(feature = "diagnostics")]
    crate::writers::view(true, slot, address, false);
    root_view(this, packet::RootView { compute: true, slot, address, size: 0 });
}
pub(super) extern "win64" fn graphics_view(this: This, slot: u32, address: u64) {
    #[cfg(feature = "diagnostics")]
    crate::writers::view(false, slot, address, false);
    root_view(this, packet::RootView { compute: false, slot, address, size: 0 });
}
/// The size the engine's setter stored for a root view bound now on
/// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
/// build without the hooks): it goes with the view to the draws that
/// use it. Diagnostics: the bind is counted, and with
/// `VSV_WRITERS=1` its binder noted, apart if the hooks are in and
/// gave no size.
fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
    let size = crate::rootsize::bound(compute, uav, slot, address);
    #[cfg(feature = "diagnostics")]
    {
        let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
        crate::writers::view(compute, slot, address, sizeless);
    }
    size.unwrap_or(0)
}
/// Root shader resource and unordered access views have entries of
/// their own: bound as the views above, with the size the engine has
/// for a shader resource view (`crate::rootsize`).
pub(super) extern "win64" fn compute_srv(this: This, slot: u32, address: u64) {
    let size = root_size(true, false, slot, address);
    root_view(this, packet::RootView { compute: true, slot, address, size });
}
pub(super) extern "win64" fn graphics_srv(this: This, slot: u32, address: u64) {
    let size = root_size(false, false, slot, address);
    root_view(this, packet::RootView { compute: false, slot, address, size });
}
pub(super) extern "win64" fn compute_uav(this: This, slot: u32, address: u64) {
    let size = root_size(true, true, slot, address);
    root_view(this, packet::RootView { compute: true, slot, address, size });
}
pub(super) extern "win64" fn graphics_uav(this: This, slot: u32, address: u64) {
    let size = root_size(false, true, slot, address);
    root_view(this, packet::RootView { compute: false, slot, address, size });
}
pub(super) extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    // SAFETY: the title passes a view or null.
    let view = unsafe { view.as_ref() }.copied();
    checked(this, |sheet| sheet.views(Use::Input, view.map(|view| (view.address, u64::from(view.size)))));
    push(this, packet::IndexBuffer { view });
}
pub(super) extern "win64" fn vertex_buffers(
    this: This,
    start: u32,
    count: u32,
    views: *const VertexView,
) {
    // SAFETY: the title passes `count` views or null.
    match unsafe { array(views, count) } {
        Some(views) => {
            checked(this, |sheet| sheet.views(Use::Input, views.iter().map(|view| (view.address, u64::from(view.size)))));
            append(this, |stream| stream.vertex_buffers(start, views));
        }
        None => push(this, packet::VertexBuffersCleared { start, count }),
    }
}
/// `(count, handles, one range, depth)`: with one range, the handles
/// follow the first at the render target view size (128 bytes). The views are read here, as recorded now: the title writes over their handles freely.
pub(super) extern "win64" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    let target = |i: usize| {
        // SAFETY: the title passes `count` handles, or the first of one range.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        TargetRef::rtv(handle)
    };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.map(|&handle| TargetRef::dsv(handle));
    if handles.is_null() {
        checked(this, |sheet| sheet.targets(&depth));
        append(this, |stream| stream.targets(None, depth));
        return;
    }
    let count = count as usize;
    // On the stack up to the eight targets a list sets at most.
    let mut fixed = [TargetRef::default(); 8];
    let more: Vec<TargetRef>;
    let targets: &[TargetRef] = match fixed.get_mut(..count) {
        Some(fixed) => {
            for (i, t) in fixed.iter_mut().enumerate() {
                *t = target(i);
            }
            fixed
        }
        None => {
            more = (0..count).map(target).collect();
            &more
        }
    };
    checked(this, |sheet| sheet.targets(targets.iter().chain(&depth)));
    append(this, |stream| stream.targets(Some(targets), depth));
}
pub(super) extern "win64" fn draw(
    this: This,
    vertices: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    super::count_draw();
    push(this, packet::Draw { vertices, instances, first, first_instance });
}
pub(super) extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    dispatch_x(this, x, y, z, false);
}
/// `DispatchX`; `threads`: x, y and z count threads.
pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
    super::count_dispatch();
    push(this, packet::Dispatch { x, y, z, threads });
}
/// `DispatchMesh(x, y, z)` (the PC method of List6).
pub(super) extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    super::count_draw();
    let [x, y, z] = mesh_groups([x, y, z]);
    push(this, packet::DispatchMesh { x, y, z });
}
/// Groups a direct mesh dispatch runs: each dimension cut to 65,535, empty past 2^22 in all (D3D12's limits).
fn mesh_groups(asked: [u32; 3]) -> [u32; 3] {
    const MOST: u32 = 65_535;
    const MOST_IN_ALL: u64 = 1 << 22;
    let cut = asked.map(|n| n.min(MOST));
    if cut != asked {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?asked, "a mesh dispatch over 65,535 groups in a dimension is cut to 65,535"));
    }
    if cut.iter().map(|&n| u64::from(n)).product::<u64>() > MOST_IN_ALL {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(?asked, "a mesh dispatch over 2^22 groups in all runs empty"));
        return [0; 3];
    }
    cut
}
/// `DispatchMeshX(x, flags, indirect arguments, payload)`; indirect ones run as [`MESH_X_INDIRECT`].
pub(super) extern "win64" fn dispatch_mesh_x(
    this: This,
    x: u32,
    _flags: u64,
    indirect: u64,
    _payload: u64,
) {
    super::count_draw();
    if indirect != 0 {
        push(this, packet::DispatchMeshIndirect { address: indirect });
        return;
    }
    let [x, y, z] = mesh_groups([x, 1, 1]);
    push(this, packet::DispatchMesh { x, y, z });
}
/// Counts an indirect `DispatchMeshX` that did not run (`indirect_refused` `mesh_x`) and says so once.
pub(super) fn note_mesh_x_ran(ran: bool) {
    if ran {
        return;
    }
    super::count_indirect_refused(super::IndirectRefusal::MeshX);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one could not run (said once, counted per reason)"));
}
/// (kind, stride, records) of `DispatchMeshX`'s indirect arguments: one mesh record of three group counts.
pub(super) const MESH_X_INDIRECT: (u32, u32, u32) = (10, 12, 1);
pub(super) extern "win64" fn draw_indexed(
    this: This,
    indices: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    super::count_draw();
    push(this, packet::DrawIndexed { indices, instances, first, base, first_instance });
}

#[cfg(test)]
mod tests {
    use super::{MESH_X_INDIRECT, mesh_groups, note_mesh_x_ran};

    #[test]
    fn mesh_dispatch_keeps_y_and_z() {
        assert_eq!(mesh_groups([7, 3, 2]), [7, 3, 2]);
        assert_eq!(mesh_groups([1, 65_535, 1]), [1, 65_535, 1]);
        assert_eq!(mesh_groups([1, 1, 64]), [1, 1, 64]);
        assert_eq!(mesh_groups([5, 1, 1]), [5, 1, 1]);
        assert_eq!(mesh_groups([0, 4, 4]), [0, 4, 4]);
    }

    #[test]
    fn mesh_dispatch_cuts_each_dimension_and_the_total() {
        assert_eq!(mesh_groups([70_000, 1, 1]), [65_535, 1, 1]);
        assert_eq!(mesh_groups([1, u32::MAX, 2]), [1, 65_535, 2]);
        assert_eq!(mesh_groups([64, 64, 1024]), [64, 64, 1024]);
        assert_eq!(mesh_groups([64, 64, 1025]), [0, 0, 0]);
        assert_eq!(mesh_groups([u32::MAX; 3]), [0, 0, 0]);
    }

    #[test]
    fn indirect_dispatch_mesh_x_is_one_mesh_record_of_three_counts() {
        assert_eq!(MESH_X_INDIRECT, (10, 12, 1));
    }

    #[test]
    fn an_indirect_mesh_x_that_did_not_run_is_counted_and_one_that_ran_is_not() {
        use crate::list::{IndirectRefusal, take_indirect_by_reason};
        let _guard = crate::list::COUNTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_indirect_by_reason();
        note_mesh_x_ran(true);
        assert_eq!(take_indirect_by_reason(), [0; IndirectRefusal::ALL.len()]);
        note_mesh_x_ran(false);
        note_mesh_x_ran(false);
        let by = take_indirect_by_reason();
        let at = IndirectRefusal::ALL.iter().position(|r| *r == IndirectRefusal::MeshX).unwrap();
        assert_eq!(by[at], 2);
        assert_eq!(by.iter().sum::<u64>(), 2);
    }
}
