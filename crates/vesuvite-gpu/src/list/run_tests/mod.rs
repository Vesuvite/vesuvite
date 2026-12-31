//! Every method against the body it stands for: the title's call, whose arguments are written over at once and whose packet runs later, must record what the body records when given the arguments directly. On a backend that notes its commands ([`log::Log`]), each test in a process of its own.

mod check;
mod frame_generation;
mod log;
mod pieces;
mod sizes;
mod stage;
mod title_copy;
mod workers;

use vesuvite_gpu_abi::{CmdListHandle, Rect as Area, Viewport};

use self::log::Log;
use super::*;
use crate::descriptor::cardrec::TableNote;
use crate::descriptor::{TargetRef, create_dsv, create_rtv};
use crate::draw::{IndexView, VertexView};
use crate::list::work::tests::TitleList;
use crate::packets::kinds::BarrierGroup;
use crate::resource::test_committed_texture;

/// The backend, in the child of the test `name`; the parent runs that child.
fn isolated(name: &str) -> Option<Log> {
    isolated_with(name, |_| ())
}

/// [`isolated`], the child's environment changed by `setup`.
fn isolated_with(name: &str, setup: impl FnOnce(&mut std::process::Command)) -> Option<Log> {
    let test = format!("list::run::tests::{name}");
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_LIST_RUN", &test, setup) {
        return None;
    }
    let log = Log::new();
    crate::backend::install_backend(Box::new(log));
    crate::host::host().expect("a host");
    Some(log)
}

fn leaked<T>(value: T) -> &'static mut T {
    Box::leak(Box::new(value))
}

fn texture(format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, 64, 64);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    test_committed_texture(&desc)
}

fn buffer(bytes: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7], desc[9], desc[11]) = (1, bytes, 1, 1 | 1 << 16, 1, 1);
    test_committed_texture(&desc)
}

/// Two target descriptor slots that follow each other, as the title lays out a range.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Slots([[u64; 16]; 2]);

impl Slots {
    fn colors(first: This, second: This) -> Self {
        let mut slots = Self([[0; 16]; 2]);
        for (i, resource) in [first, second].into_iter().enumerate() {
            create_rtv(std::ptr::null(), resource, &[RGBA8, 4, 0, 0, 0, 0], slots.at(i));
        }
        slots
    }

    fn depth(resource: This) -> Self {
        let mut slots = Self([[0; 16]; 2]);
        create_dsv(std::ptr::null(), resource, &[D32, 3, 0, 0, 0, 0], slots.at(0));
        slots
    }

    fn at(&mut self, i: usize) -> u64 {
        self.0[i].as_mut_ptr() as u64
    }
}

const RGBA8: u32 = 28;
const D32: u32 = 40;
const PLACED: u32 = 1;

/// The title's objects the steps name.
#[derive(Clone, Copy)]
struct Title {
    colors: [This; 2],
    depth: This,
    buffers: [This; 2],
    /// Command signatures: one draw a record, and one with a root constant.
    draws: This,
    roots: This,
    word: u64,
}

const BYTES: u32 = 0x1_0000;

impl Title {
    fn new() -> Self {
        let made = Self {
            colors: [texture(RGBA8, 1), texture(RGBA8, 1)],
            depth: texture(D32, 2),
            buffers: [buffer(BYTES), buffer(BYTES)],
            draws: signature(16, &[[argument::DRAW, 0, 0, 0]]),
            roots: signature(20, &[[argument::ROOT_FIRST, 1, 0, 1], [argument::DRAW, 0, 0, 0]]),
            word: std::ptr::from_mut(leaked(0u64)) as u64,
        };
        for texture in [made.colors[0], made.colors[1], made.depth] {
            assert!(crate::resource::host_resource(texture).is_some());
        }
        // The card's copies of both buffers too, so that neither side of a comparison makes them.
        for i in 0..2 {
            assert!(crate::shadow::find(made.address(i), u64::from(BYTES)).is_some());
        }
        made
    }

    fn address(&self, i: usize) -> u64 {
        crate::resource::buffer_bytes(self.buffers[i]).expect("a buffer").0 as u64
    }
}

fn signature(stride: u32, arguments: &[[u32; 4]]) -> This {
    #[repr(C)]
    struct Desc(u32, u32, *const [u32; 4], u32);
    let desc = Desc(stride, arguments.len() as u32, arguments.as_ptr(), 0);
    let iid = crate::object::guid(0xc36a797c, 0xec80, 0x4f0a, [0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1]);
    let mut out: This = std::ptr::null();
    assert_eq!(crate::signature::create(std::ptr::null(), (&raw const desc).cast(), std::ptr::null(), &raw const iid, &raw mut out), S_OK);
    out
}

/// A copy location: a subresource of a texture, or 16x16 RGBA8 texels at an offset of a buffer.
fn location(resource: This, kind: u32, at: u64) -> CopyLocation {
    let words = [resource as u64, u64::from(kind), at, u64::from(RGBA8) | 16 << 32, 16 | 1 << 32, 256];
    // SAFETY: a location's 48 bytes: resource, kind, and the footprint of 28 bytes.
    unsafe { std::mem::transmute::<[u64; 6], CopyLocation>(words) }
}

fn transition(resource: This, before: u64, after: u64) -> Barrier {
    Barrier { kind: 0, flags: 0, first: resource, second: u64::from(u32::MAX) | before << 32, last: after }
}

/// One call of the title's: as the title makes it, writing over what it passed right after, and as its body is run with the same arguments.
struct Step {
    name: &'static str,
    title: Box<dyn Fn(This)>,
    direct: Box<dyn Fn(&mut Recording)>,
}

fn step(name: &'static str, title: impl Fn(This) + 'static, direct: impl Fn(&mut Recording) + 'static) -> Step {
    Step { name, title: Box::new(title), direct: Box::new(direct) }
}

/// A step whose body is a call on the draw state.
fn on_state(name: &'static str, title: impl Fn(This) + 'static, direct: impl Fn(&HostList, &mut State) + 'static) -> Step {
    step(name, title, move |rec| super::state(rec, |list, s| direct(list, s)))
}

const VIEWPORTS: [Viewport; 2] = [
    Viewport { top_left_x: 1.0, top_left_y: 2.0, width: 64.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 },
    Viewport { top_left_x: 3.0, top_left_y: 4.0, width: 16.0, height: 8.0, min_depth: 0.25, max_depth: 0.5 },
];
const AREAS: [Area; 2] = [Area { left: 1, top: 2, right: 30, bottom: 40 }, Area { left: 5, top: 6, right: 7, bottom: 8 }];
const NO_AREA: Area = Area { left: -9, top: -9, right: -9, bottom: -9 };
const VERTICES: [VertexView; 2] = [VertexView { address: 0x10_0000, size: 256, stride: 16 }, VertexView { address: 0x20_0000, size: 512, stride: 32 }];
const INDICES: IndexView = IndexView { address: 0x30_0000, size: 600, format: 57 };

/// The calls that set state and work on it.
fn state_steps(t: Title) -> Vec<Step> {
    let fake = |at: usize| at as This;
    let layouts = leaked([[0u64; 8]; 2]).each_ref().map(|layout| layout.as_ptr() as u64);
    vec![
        on_state("topology", |l| state::topology(l, 4), |list, s| s.set_topology(list, 4)),
        on_state(
            "viewports",
            |l| {
                let mut given = VIEWPORTS;
                state::viewports(l, 2, given.as_ptr());
                given.fill(Viewport::default());
                std::hint::black_box(&given);
            },
            |list, s| s.set_viewports(list, &VIEWPORTS),
        ),
        on_state("no viewports", |l| state::viewports(l, 2, std::ptr::null()), |list, s| s.set_viewports(list, &[])),
        on_state(
            "scissors",
            |l| {
                let mut given = AREAS;
                state::scissors(l, 2, given.as_ptr());
                given.fill(NO_AREA);
                std::hint::black_box(&given);
            },
            |list, s| s.set_scissors(list, &AREAS),
        ),
        on_state(
            "blend factor",
            |l| {
                let mut given = [0.25f32, 0.5, 0.75, 1.0];
                state::blend_factor(l, &raw const given);
                given.fill(9.0);
                std::hint::black_box(&given);
            },
            |list, s| s.set_blend_factor(list, Some(&[0.25, 0.5, 0.75, 1.0])),
        ),
        on_state("no blend factor", |l| state::blend_factor(l, std::ptr::null()), |list, s| s.set_blend_factor(list, None)),
        on_state("stencil reference", |l| state::stencil_ref(l, 0x81), |list, s| s.set_stencil_ref(list, 0x81)),
        on_state("depth bounds", |l| state::depth_bounds(l, 0.25, 0.75), |list, s| s.set_depth_bounds(list, 0.25, 0.75)),
        on_state("quad mask", |l| state::quad_mask(l, 0x1234_5678_9ABC_DEF0), |_, s| s.set_quad_mask(0x1234_5678_9ABC_DEF0)),
        on_state(
            "a pipeline ends the quad mask",
            |l| {
                state::quad_mask(l, 5);
                set_pipeline(l, std::ptr::null());
            },
            |_, s| {
                s.set_quad_mask(5);
                s.set_pipeline(std::ptr::null());
            },
        ),
        on_state(
            "heaps, a third ignored",
            move |l| {
                let mut given = [fake(0x1000), fake(0x2000), fake(0x3000)];
                state::heaps(l, 3, given.as_ptr());
                given.fill(fake(0x9000));
                std::hint::black_box(&given);
            },
            move |_, s| s.set_heaps(&[fake(0x1000), fake(0x2000)]),
        ),
        on_state("no heaps", |l| state::heaps(l, 1, std::ptr::null()), |_, s| s.set_heaps(&[])),
        on_state(
            "tables, each with the note of its own fill",
            move |l| {
                crate::tablefill::filled(0x5000, layouts[0]);
                state::compute_table(l, 3, 0x5000);
                crate::tablefill::filled(0x6000, layouts[1]);
                state::graphics_table(l, 1, 0x6000);
                state::graphics_table(l, 2, 0x5000);
                // A fill whose bind is on another list.
                crate::tablefill::filled(0x5000, layouts[1]);
            },
            move |_, s| {
                s.set_table(true, 3, 0x5000, TableNote::Fill(crate::tablefill::Filled::by(layouts[0])));
                s.set_table(false, 1, 0x6000, TableNote::Fill(crate::tablefill::Filled::by(layouts[1])));
                s.set_table(false, 2, 0x5000, TableNote::Nothing);
            },
        ),
        on_state(
            "constants",
            |l| {
                let mut given = [1u32, 2, 3];
                state::compute_constants(l, 4, 3, given.as_ptr(), 1);
                state::graphics_constants(l, 5, 2, given.as_ptr(), 0);
                given.fill(99);
                std::hint::black_box(&given);
                state::compute_constant(l, 4, 7, 2);
                state::graphics_constant(l, 5, 8, 9);
                state::graphics_constants(l, 6, 4, std::ptr::null(), 2);
            },
            |_, s| {
                s.set_constants(true, 4, &[1, 2, 3], 1);
                s.set_constants(false, 5, &[1, 2], 0);
                s.set_constants(true, 4, &[7], 2);
                s.set_constants(false, 5, &[8], 9);
                s.set_constants(false, 6, &[], 2);
            },
        ),
        on_state(
            "root views, a size going only with the bind that follows it",
            |l| {
                state::compute_view(l, 0, 0x100);
                state::graphics_view(l, 1, 0x200);
                crate::rootsize::learned(true, 0x300, 48);
                state::compute_srv(l, 2, 0x300);
                crate::rootsize::learned(false, 0x400, 64);
                state::graphics_srv(l, 3, 0x400);
                state::graphics_srv(l, 4, 0x400);
                state::compute_uav(l, 5, 0x500);
                state::graphics_uav(l, 6, 0x600);
                crate::rootsize::learned(true, 0x300, 4096);
            },
            |_, s| {
                for (compute, slot, address, size) in
                    [(true, 0, 0x100, 0), (false, 1, 0x200, 0), (true, 2, 0x300, 48), (false, 3, 0x400, 64), (false, 4, 0x400, 0), (true, 5, 0x500, 0), (false, 6, 0x600, 0)]
                {
                    s.set_view(compute, slot, address, size);
                }
            },
        ),
        on_state(
            "index buffer",
            |l| {
                let mut given = INDICES;
                state::index_buffer(l, &raw const given);
                given = IndexView { address: 9, size: 9, format: 9 };
                std::hint::black_box(&given);
            },
            |_, s| s.set_index_buffer(Some(&INDICES)),
        ),
        on_state("no index buffer", |l| state::index_buffer(l, std::ptr::null()), |_, s| s.set_index_buffer(None)),
        on_state(
            "vertex buffers",
            |l| {
                let mut given = VERTICES;
                state::vertex_buffers(l, 1, 2, given.as_ptr());
                given.fill(VertexView { address: 9, size: 9, stride: 9 });
                std::hint::black_box(&given);
            },
            |_, s| s.set_vertex_buffers(1, &VERTICES),
        ),
        on_state("vertex buffers cleared", |l| state::vertex_buffers(l, 2, 1, std::ptr::null()), |_, s| s.clear_vertex_buffers(2, 1)),
        on_state(
            "targets by their handles",
            move |l| {
                let (mut slots, mut depth) = (Slots::colors(t.colors[0], t.colors[1]), Slots::depth(t.depth));
                let (mut handles, dsv) = ([slots.at(1), slots.at(0)], depth.at(0));
                state::targets(l, 2, handles.as_ptr(), 0, &raw const dsv);
                handles.fill(0);
                (slots, depth) = (Slots([[!0; 16]; 2]), Slots([[!0; 16]; 2]));
                std::hint::black_box((&handles, &slots, &depth));
            },
            move |list, s| {
                let slots = leaked(Slots::colors(t.colors[0], t.colors[1]));
                let targets = [TargetRef::rtv(slots.at(1)), TargetRef::rtv(slots.at(0))];
                s.set_targets(list, &targets, TargetRef::dsv(leaked(Slots::depth(t.depth)).at(0)));
            },
        ),
        on_state(
            "targets by a range",
            move |l| {
                let mut slots = Slots::colors(t.colors[0], t.colors[1]);
                let first = slots.at(0);
                state::targets(l, 2, &raw const first, 1, std::ptr::null());
                slots = Slots([[!0; 16]; 2]);
                std::hint::black_box(&slots);
            },
            move |list, s| {
                let slots = leaked(Slots::colors(t.colors[0], t.colors[1]));
                s.set_targets(list, &[TargetRef::rtv(slots.at(0)), TargetRef::rtv(slots.at(1))], TargetRef::default());
            },
        ),
        on_state("no targets", |l| state::targets(l, 2, std::ptr::null(), 0, std::ptr::null()), |list, s| s.set_targets(list, &[], TargetRef::default())),
        on_state(
            "a handle with no view in it is a fault",
            |l| {
                let handle = leaked(Slots([[0; 16]; 2])).at(0);
                state::targets(l, 1, &raw const handle, 0, std::ptr::null());
            },
            |list, s| s.set_targets(list, &[TargetRef::rtv(leaked(Slots([[0; 16]; 2])).at(0))], TargetRef::default()),
        ),
        on_state("draw", |l| state::draw(l, 3, 2, 1, 4), |list, s| s.draw(list, 3, 2, 1, 4)),
        on_state("indexed draw", |l| state::draw_indexed(l, 6, 2, 1, -4, 5), |list, s| s.draw_indexed(list, 6, 2, 1, -4, 5)),
        on_state("dispatch", |l| state::dispatch(l, 1, 2, 3), |list, s| s.dispatch(list, 1, 2, 3, false)),
        on_state("dispatch by threads", |l| dispatch_x(l, 4, 5, 6, USE_THREAD_DIMENSIONS), |list, s| s.dispatch(list, 4, 5, 6, true)),
        on_state("mesh dispatch", |l| state::dispatch_mesh(l, 7, 8, 9), |list, s| s.dispatch_mesh(list, 7, 8, 9)),
        on_state("mesh dispatch of the console", |l| state::dispatch_mesh_x(l, 70_000, 0, 0, 0), |list, s| s.dispatch_mesh(list, 65_535, 1, 1)),
    ]
}

/// The calls that record at once.
fn work_steps(t: Title) -> Vec<Step> {
    let (to, from) = (t.address(0), t.address(1));
    vec![
        step(
            "buffer copy",
            move |l| copy_buffer_region(l, t.buffers[0], 64, t.buffers[1], 128, 256),
            move |rec| run_copy_buffer(rec, packet::CopyBuffer { to: to + 64, from: from + 128, bytes: 256 }),
        ),
        step(
            "buffer copy past the end",
            move |l| copy_buffer_region(l, t.buffers[0], 0, t.buffers[1], u64::from(BYTES) - 16, 32),
            |rec| rec.recording_list().expect("a list").fail(crate::host::RecordFault::CopyRange),
        ),
        step(
            "buffer copy without a source",
            move |l| copy_buffer_region(l, t.buffers[0], 0, std::ptr::null(), 0, 32),
            |rec| rec.recording_list().expect("a list").fail(crate::host::RecordFault::MissingResource),
        ),
        step(
            "memory copy",
            move |l| copy_memory(l, to + 4096, from + 4096, 512, 0),
            move |rec| run_copy_memory(rec, packet::CopyMemory { to: to + 4096, from: from + 4096, bytes: 512 }),
        ),
        step(
            "texture copy with a box",
            move |l| {
                let (mut dst, mut src, mut area) = (location(t.colors[0], 0, 0), location(t.colors[1], 0, 0), [1u32, 2, 0, 9, 10, 1]);
                copy_texture_region(l, &raw const dst, 3, 4, 0, &raw const src, &raw const area);
                (dst, src) = (location(std::ptr::null(), 7, 7), location(std::ptr::null(), 7, 7));
                area.fill(77);
                std::hint::black_box((&dst, &src, &area));
            },
            move |rec| {
                let (to, from) = (Some(location(t.colors[0], 0, 0)), Some(location(t.colors[1], 0, 0)));
                run_copy_texture(rec, packet::CopyTexture { to, at: [3, 4, 0], from, source_box: Some([1, 2, 0, 9, 10, 1]) });
            },
        ),
        step(
            "texture filled from a buffer",
            move |l| {
                let (dst, src) = (location(t.colors[0], 0, 0), location(t.buffers[1], PLACED, 512));
                copy_texture_region_x(l, &raw const dst, 0, 0, 0, &raw const src, std::ptr::null(), 0);
            },
            move |rec| {
                let (to, from) = (Some(location(t.colors[0], 0, 0)), Some(location(t.buffers[1], PLACED, 512)));
                run_copy_texture(rec, packet::CopyTexture { to, at: [0; 3], from, source_box: None });
            },
        ),
        step(
            "texture read back into a buffer",
            move |l| {
                let (dst, src, area) = (location(t.buffers[0], PLACED, 1024), location(t.colors[1], 0, 0), [0u32, 0, 0, 16, 16, 1]);
                copy_texture_region(l, &raw const dst, 0, 0, 0, &raw const src, &raw const area);
            },
            move |rec| {
                let (to, from) = (Some(location(t.buffers[0], PLACED, 1024)), Some(location(t.colors[1], 0, 0)));
                run_copy_texture(rec, packet::CopyTexture { to, at: [0; 3], from, source_box: Some([0, 0, 0, 16, 16, 1]) });
            },
        ),
        step(
            "texture copy without a source is a fault",
            move |l| copy_texture_region(l, &raw const *leaked(location(t.colors[0], 0, 0)), 0, 0, 0, std::ptr::null(), std::ptr::null()),
            move |rec| run_copy_texture(rec, packet::CopyTexture { to: Some(location(t.colors[0], 0, 0)), at: [0; 3], from: None, source_box: None }),
        ),
        step(
            "whole copies",
            move |l| {
                copy_resource(l, t.colors[0], t.colors[1]);
                copy_resource_x(l, t.buffers[0], t.buffers[1], 0);
            },
            move |rec| {
                run_copy_resource(rec, packet::CopyResource { to: t.colors[0], from: t.colors[1] });
                run_copy_resource(rec, packet::CopyResource { to: t.buffers[0], from: t.buffers[1] });
            },
        ),
        step(
            "whole copy of unlike resources is a fault",
            move |l| copy_resource(l, t.colors[0], t.buffers[1]),
            move |rec| run_copy_resource(rec, packet::CopyResource { to: t.colors[0], from: t.buffers[1] }),
        ),
        step(
            "resolve",
            move |l| resolve(l, t.colors[0], 0, t.colors[1], 0, RGBA8),
            move |rec| run_resolve(rec, packet::Resolve { to: t.colors[0], to_sub: 0, from: t.colors[1], from_sub: 0, format: RGBA8 }),
        ),
        step(
            "colour clear with rectangles",
            move |l| {
                let (mut slots, mut color, mut areas) = (Slots::colors(t.colors[0], t.colors[1]), [0.1f32, 0.2, 0.3, 0.4], AREAS);
                clear_rtv(l, slots.at(1), &raw const color, 2, areas.as_ptr().cast());
                slots = Slots([[!0; 16]; 2]);
                color.fill(9.0);
                areas.fill(NO_AREA);
                std::hint::black_box((&slots, &color, &areas));
            },
            move |rec| run_clear_color(rec, &TargetRef::rtv(leaked(Slots::colors(t.colors[0], t.colors[1])).at(1)), [0.1, 0.2, 0.3, 0.4], &AREAS),
        ),
        step(
            "depth clear",
            move |l| {
                let mut slots = Slots::depth(t.depth);
                clear_dsv(l, slots.at(0), 1, 0.5, 7, 0, std::ptr::null());
                slots = Slots([[!0; 16]; 2]);
                std::hint::black_box(&slots);
            },
            move |rec| run_clear_depth(rec, &TargetRef::dsv(leaked(Slots::depth(t.depth)).at(0)), 1, 0.5, 7, &[]),
        ),
        step(
            "barriers",
            move |l| {
                let mut given = [transition(t.colors[0], 0x4, 0x40), UAV_BARRIER, transition(t.colors[1], 0x400, 0x4)];
                assert_eq!(barrier(l, 3, given.as_ptr()), 0);
                given.fill(transition(t.depth, 1, 2));
                std::hint::black_box(&given);
            },
            move |rec| run_barriers(rec, &[transition(t.colors[0], 0x4, 0x40), UAV_BARRIER, transition(t.colors[1], 0x400, 0x4)]),
        ),
        step(
            "barrier groups with their records",
            move |l| {
                let (mut buffers, mut textures) = (buffer_records(t), texture_records(t));
                let mut groups = groups(&buffers, &textures);
                barrier_groups(l, 2, groups.as_ptr().cast());
                buffers.as_flattened_mut().fill(!0);
                textures.as_flattened_mut().fill(!0);
                groups.fill(BarrierGroup { kind: 9, count: 9, records: std::ptr::null() });
                std::hint::black_box((&buffers, &textures, &groups));
            },
            move |rec| {
                let (buffers, textures) = (buffer_records(t), texture_records(t));
                run_barrier_groups(rec, 2, Some(&groups(&buffers, &textures)));
            },
        ),
        step(
            "indirect draws that cannot run",
            move |l| {
                execute_indirect(l, t.draws, 5, t.buffers[0], 16, std::ptr::null(), 0);
                execute_indirect(l, t.roots, 5, t.buffers[0], 16, std::ptr::null(), 0);
                execute_indirect(l, t.draws, 5, std::ptr::null(), 16, std::ptr::null(), 0);
                execute_indirect(l, t.draws, 5, t.buffers[0], 16, t.colors[0], 0);
                state::dispatch_mesh_x(l, 0, 0, to, 0);
            },
            move |rec| {
                let asked = |signature, kind, address, counted| packet::ExecuteIndirect { signature, kind, stride: 16, max: 5, address, counted, counter: None };
                run_execute_indirect(rec, asked(t.draws, Ok(argument::DRAW), Some(to + 16), false));
                run_execute_indirect(rec, asked(t.roots, Err(IndirectRefusal::RootArguments), Some(to + 16), false));
                run_execute_indirect(rec, asked(t.draws, Ok(argument::DRAW), None, false));
                run_execute_indirect(rec, asked(t.draws, Ok(argument::DRAW), Some(to + 16), true));
                super::state(rec, |list, s| {
                    let ran = s.execute_indirect(list, state::MESH_X_INDIRECT, to, None);
                    s.queried(list, ran);
                    state::note_mesh_x_ran(ran);
                });
            },
        ),
        step(
            "clocks and visibilities resolved",
            move |l| {
                resolve_queries(l, std::ptr::null(), crate::query::TIMESTAMP, 0, 3, t.buffers[0], 32);
                resolve_queries(l, std::ptr::null(), crate::query::BINARY_OCCLUSION, 1, 2, t.buffers[1], 0);
                resolve_queries(l, std::ptr::null(), crate::query::TIMESTAMP, 0, 3, t.buffers[0], u64::from(BYTES) - 8);
            },
            move |rec| {
                let asked = |kind, count, data, offset| packet::ResolveQueries { heap: std::ptr::null(), kind, first: 0, count, data, size: u64::from(BYTES), offset };
                run_resolve_queries(rec, asked(crate::query::TIMESTAMP, 3, to, 32));
                run_resolve_queries(rec, asked(crate::query::BINARY_OCCLUSION, 2, from, 0));
                run_resolve_queries(rec, asked(crate::query::TIMESTAMP, 3, to, u64::from(BYTES) - 8));
            },
        ),
        step(
            "value writes",
            move |l| {
                write32(l, t.word, 5, 0, 0);
                write64(l, t.word, 6, 0, 1);
            },
            move |rec| {
                run_write32(rec, packet::WriteValue32 { address: t.word, value: 5 });
                run_write64(rec, packet::WriteValue64 { address: t.word, value: 6, flags: 1 });
            },
        ),
        step(
            "syncs",
            |l| {
                sync_cache(l, 1, 2, 3, 4);
                sync_wait(l, 1, 2, 3, 4);
            },
            |rec| {
                run_sync_cache(rec, packet::SyncCache { flags: 1, control: 2 });
                run_sync_wait(rec, packet::SyncWait { flags: 1, control: 2 });
            },
        ),
    ]
}

/// Copies between compute writes of the first buffer and copies out of it.
fn buffer_records(t: Title) -> [[u64; 5]; 2] {
    let pair = |[a, b]: [u32; 2]| u64::from(a) | u64::from(b) << 32;
    use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, SYNC_ALL_SHADING, SYNC_COPY};
    let record = |sync, resource: This| [pair(sync), pair([ACCESS_COPY_DEST, ACCESS_COPY_SOURCE]), resource as u64, 0, u64::MAX];
    [record([SYNC_COPY, SYNC_COPY], t.buffers[0]), record([SYNC_COPY, SYNC_ALL_SHADING], t.buffers[1])]
}

fn texture_records(t: Title) -> [[u64; 8]; 1] {
    use crate::barriers::{ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, SYNC_COPY};
    let pair = |[a, b]: [u32; 2]| u64::from(a) | u64::from(b) << 32;
    const COPY_LAYOUTS: [u32; 2] = [8, 7];
    [[pair([SYNC_COPY; 2]), pair([ACCESS_COPY_DEST, ACCESS_COPY_SOURCE]), pair(COPY_LAYOUTS), t.colors[0] as u64, u64::from(u32::MAX), 0, 0, 0]]
}

fn groups(buffers: &[[u64; 5]; 2], textures: &[[u64; 8]; 1]) -> [BarrierGroup; 2] {
    [BarrierGroup { kind: 2, count: 2, records: buffers.as_ptr().cast() }, BarrierGroup { kind: 1, count: 1, records: textures.as_ptr().cast() }]
}

/// What a recording holds, part by part, and the state and counts it leaves.
#[derive(Debug, PartialEq)]
struct Said {
    commands: Vec<Vec<String>>,
    /// Of each part: its fault, whether it did nothing, whether it ends at a write, its copies in title memory and the values it writes.
    parts: Vec<String>,
    waits: Vec<String>,
    state: String,
    refused: Vec<u64>,
}

fn said(log: Log, rec: &Recording) -> Said {
    let part = |host: &HostList| {
        let (copies, writes) = (crate::host::deferred_copies_for_test(host), crate::host::deferred_writes_for_test(host));
        format!("{:?} {} {} {copies:?} {writes:?}", host.fault(), host.untouched(), host.ends_at_write())
    };
    let waits = rec.earlier.iter().map(|part| &part.waits).chain([&rec.gate]);
    Said {
        commands: rec.hosts().map(|host| log.take(host.unnamed())).collect(),
        parts: rec.hosts().map(part).collect(),
        waits: waits.map(|waits| format!("{waits:?}")).collect(),
        state: rec.state.test_set_by_title(),
        refused: take_indirect_by_reason().to_vec(),
    }
}

/// Runs `steps` as the title does, then their bodies, each side with the same numbers for what it makes; both must say the same.
#[track_caller]
fn same(log: Log, what: &str, steps: &[&Step]) -> Said {
    const FIRST: u32 = 5_000;
    let (list, twin) = (TitleList::new(), TitleList::new());
    let cmd: CmdListHandle = list.work().lock().host_list().expect("a host list").unnamed();
    log.number_from(FIRST);
    let _ = take_indirect_by_reason();
    for step in steps {
        (step.title)(list.0);
        assert!(log.take(cmd).is_empty(), "{what}: {} recorded in the title's call", step.name);
    }
    assert!(list.work().holds(), "{what}");
    settle(list.0);
    let title = said(log, &list.work().lock());
    log.number_from(FIRST);
    let mut rec = twin.work().lock();
    for step in steps {
        (step.direct)(&mut rec);
    }
    let direct = said(log, &rec);
    drop(rec);
    assert_eq!(title, direct, "{what}");
    title
}

#[test]
fn each_method_records_what_its_body_does_though_its_arguments_are_written_over() {
    let Some(log) = isolated("each_method_records_what_its_body_does_though_its_arguments_are_written_over") else { return };
    crate::rootsize::hooked();
    let title = Title::new();
    let (state, work) = (state_steps(title), work_steps(title));
    for step in state.iter().chain(&work) {
        let said = same(log, step.name, &[step]);
        println!("{}: {:?} {:?}", step.name, said.commands, said.parts);
    }
    println!("methods compared: {}", state.len() + work.len());
}

#[test]
fn calls_run_in_the_order_the_title_made_them_across_waits_and_ended_parts() {
    let Some(log) = isolated("calls_run_in_the_order_the_title_made_them_across_waits_and_ended_parts") else { return };
    crate::rootsize::hooked();
    let title = Title::new();
    // As every step before it left the state: a call out of its place changes a command or the state behind it.
    let wait = step(
        "wait",
        move |l| waits::wait_value(l, title.word, 7, 3, 0xFF, 0),
        move |rec| run_wait(rec, packet::WaitValue { address: title.word, comparison: 7, reference: 3, mask: Some(0xFF) }),
    );
    let write = step(
        "write a wait has named",
        move |l| write64(l, title.word, 9, 0, 0),
        move |rec| run_write64(rec, packet::WriteValue64 { address: title.word, value: 9, flags: 0 }),
    );
    let (state, work) = (state_steps(title), work_steps(title));
    let mut mixed: Vec<&Step> = Vec::new();
    for i in 0..state.len().max(work.len()) {
        mixed.extend(state.get(i));
        mixed.extend(work.get(i));
        match i {
            4 | 5 => mixed.push(&wait),
            9 => mixed.push(&write),
            _ => {}
        }
    }
    let said = same(log, "all calls in one list", &mixed);
    assert!(said.commands.len() > 3, "{} parts: the waits and the write cut the list", said.commands.len());
    let back: Vec<&Step> = mixed.iter().rev().copied().collect();
    assert_ne!(same(log, "the calls backwards", &back).commands, said.commands, "the comparison sees the order");
    println!("calls in one list: {}, parts: {}", mixed.len(), said.commands.len());
}

#[test]
fn a_copys_target_is_known_as_written_by_the_host_when_its_call_returns() {
    let Some(_log) = isolated("a_copys_target_is_known_as_written_by_the_host_when_its_call_returns") else { return };
    let wrote = |texture: This| crate::texture::host_wrote(texture as usize);
    let list = TitleList::new();
    let source = texture(RGBA8, 1);
    let calls: [(&str, fn(This, This, This)); 3] = [
        ("copy", |l, to, from| copy_resource(l, to, from)),
        ("resolve", |l, to, from| resolve(l, to, 0, from, 0, RGBA8)),
        ("region", |l, to, from| {
            let (to, from) = (location(to, 0, 0), location(from, 0, 0));
            copy_texture_region(l, &raw const to, 0, 0, 0, &raw const from, std::ptr::null());
        }),
    ];
    for (what, call) in calls {
        let target = texture(RGBA8, 1);
        assert!(!wrote(target) && crate::resource::host_copy_made(target).is_none(), "{what}");
        call(list.0, target, source);
        assert!(list.work().holds(), "{what}");
        assert!(wrote(target) && crate::resource::host_copy_made(target).is_some(), "{what}: its host copy is made before the mark");
        let missing = texture(RGBA8, 1);
        call(list.0, missing, std::ptr::null());
        assert!(!wrote(missing), "{what}: a copy that cannot be recorded writes nothing");
    }
    let target = texture(RGBA8, 1);
    let (to, from) = (location(target, 0, 0), location(buffer(BYTES), PLACED, 0));
    copy_texture_region(list.0, &raw const to, 0, 0, 0, &raw const from, std::ptr::null());
    assert!(wrote(target), "a fill from a buffer");
}

#[test]
fn a_reset_drops_the_calls_before_it_and_a_close_ends_the_recording_behind_them() {
    let Some(log) = isolated("a_reset_drops_the_calls_before_it_and_a_close_ends_the_recording_behind_them") else { return };
    let list = TitleList::new();
    let cmd = list.work().lock().host_list().expect("a host list").unnamed();
    state::topology(list.0, 4);
    state::stencil_ref(list.0, 7);
    list.reset();
    settle(list.0);
    assert!(log.take(cmd).is_empty() && !list.work().holds());
    state::topology(list.0, 5);
    list.close();
    assert_eq!(log.take(cmd), ["set_primitive_topology (5,)", "close ()"], "nothing of the calls before the reset");
    assert_eq!(list.work().stage(), Stage::Done);
    // A call on a closed list goes where it went before there were packets: into the closed host list, at the latest at the submission.
    state::topology(list.0, 1);
    assert!(log.take(cmd).is_empty());
    settle(list.0);
    assert_eq!(log.take(cmd), ["set_primitive_topology (1,)"]);
    // Likewise one the title never closes.
    list.reset();
    let _ = log.take(cmd);
    state::topology(list.0, 2);
    settle(list.0);
    assert_eq!((log.take(cmd), list.work().stage()), (vec!["set_primitive_topology (2,)".to_owned()], Stage::Open));
}

#[test]
fn a_list_sent_twice_without_a_reset_runs_its_calls_once_and_keeps_its_syncs() {
    let Some(log) = isolated("a_list_sent_twice_without_a_reset_runs_its_calls_once_and_keeps_its_syncs") else { return };
    let list = TitleList::new();
    let cmd = list.work().lock().host_list().expect("a host list").unnamed();
    sync_wait(list.0, 0, 0, 0, 0);
    list.close();
    assert_eq!(log.take(cmd).len(), 2, "a barrier and the close");
    crate::list::work::tests::idle(3);
    let marks = |taken: &[Detached]| (taken[0].host().repeat().syncs, taken[0].host().repeat().again);
    let (first, _) = detach(&[list.0]);
    assert_eq!((marks(&first), first[0].host().unnamed()), ((true, false), cmd));
    settle(list.0);
    let (second, _) = detach(&[list.0]);
    assert_eq!(marks(&second), (true, true));
    assert!(log.take(cmd).is_empty() && log.take(second[0].host().unnamed()).is_empty());
    list.reset();
    list.close();
    let (third, _) = detach(&[list.0]);
    assert_eq!(marks(&third), (false, false), "a reset starts over");
}

#[test]
fn a_layers_own_work_in_a_list_comes_behind_the_titles_calls() {
    let Some(log) = isolated("a_layers_own_work_in_a_list_comes_behind_the_titles_calls") else { return };
    let title = Title::new();
    let list = TitleList::new();
    let cmd = list.work().lock().host_list().expect("a host list").unnamed();
    let backend = crate::backend::require_backend();
    state::topology(list.0, 4);
    with_recording(list.0, |host, _| backend.cmd_set_stencil_ref(host.unnamed(), 1)).expect("one of our lists");
    state::topology(list.0, 5);
    with_state(list.0, |host, _| backend.cmd_set_stencil_ref(host.unnamed(), 2));
    state::topology(list.0, 1);
    let buffer = backend.create_buffer(vesuvite_gpu_abi::MemoryKind::ReadBack, vesuvite_gpu_abi::MemoryPool::ReadBack, 0x4000, false, false).expect("a buffer");
    assert!(copy_into_block(list.0, title.colors[0], 0, buffer, Default::default()));
    state::topology(list.0, 2);
    list.close();
    let said: Vec<String> = log.take(cmd).into_iter().map(|line| line.split(", ").next().unwrap_or_default().to_owned()).collect();
    let places = ["set_primitive_topology (4", "set_stencil_ref (1", "set_primitive_topology (5", "set_stencil_ref (2", "set_primitive_topology (1", "copy_texture_region", "set_primitive_topology (2", "close"]
        .map(|start| said.iter().position(|line| line.starts_with(start)).unwrap_or_else(|| panic!("no {start} in {said:?}")));
    assert!(places.is_sorted(), "{said:?}");
}

#[test]
fn the_name_of_what_the_title_records_goes_with_its_calls() {
    let _global = crate::list::work::tests::global();
    let list = TitleList::new();
    let mut before = crate::cardzones::title_records(Some("shadows"));
    state::quad_mask(list.0, 1);
    crate::cardzones::title_records(Some("sky"));
    settle(list.0);
    assert_eq!(list.work().lock().phase, Some("shadows"), "the name at the call");
    assert_eq!(crate::cardzones::title_phase(), Some("sky"), "the thread keeps its own");
    state::quad_mask(list.0, 2);
    before = crate::cardzones::title_records(before);
    assert_eq!(before, Some("sky"));
    state::quad_mask(list.0, 3);
    settle(list.0);
    assert_eq!(list.work().lock().phase, None);
}

#[test]
fn a_long_list_ends_the_same_run_whole_and_in_pieces() {
    // Workers would cut the whole one too.
    let Some(log) = isolated_with("a_long_list_ends_the_same_run_whole_and_in_pieces", |child| {
        child.env_remove("VSV_LIST_WORKERS");
    }) else {
        return;
    };
    const CALLS: u32 = 2_400;
    let made = |calls: u32, piece: u32| {
        let list = TitleList::new();
        let cmd = list.work().lock().host_list().expect("a host list").unnamed();
        let mut runs = 0;
        for i in 0..calls / 2 {
            state::compute_table(list.0, i % 4, 0x5000 + u64::from(i));
            state::compute_constant(list.0, 5, i, i % 8);
            if i % piece == piece - 1 {
                assert!(list.work().holds());
                settle(list.0);
                runs += 1;
            }
        }
        state::blend_factor(list.0, &[0.5, 0.25, 1.0, 0.0]);
        state::dispatch(list.0, 1, 1, 1);
        settle(list.0);
        let open = list.work().lock().state.test_set_by_title();
        list.close();
        let rec = list.work().lock();
        (runs, (open, rec.state.test_set_by_title(), rec.tally.reached(), log.take(cmd)))
    };
    let (whole, pieces) = (made(CALLS, CALLS), made(CALLS, 100));
    assert_eq!((whole.0, pieces.0), (0, 12));
    assert!(whole.1.2.0 > u64::from(CALLS) && !whole.1.3.is_empty(), "{:?}", whole.1);
    assert_eq!(whole.1, pieces.1);
    assert_ne!(whole.1.0, made(CALLS - 2, CALLS).1.0, "the state tells a list that lacks its last two calls");
}
