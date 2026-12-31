//! What `State::order` says of a dispatch and a draw, with the title's real calls behind it.

use std::sync::Arc;

use vesuvite_gpu_abi::push_plan::{PushPlan, RootKind, Side, StagePlan, place_roots};
use vesuvite_gpu_abi::{DxgiFormat, QueueKind};
use vesuvite_shader::emit::UserData;
use vesuvite_shader::emit_spirv::{RootBinding, RootDescKind};
use vesuvite_shader::{ResourceType, RootType, UsedResource};

use super::draw::micro_capture_tests::{BackendAdapter, RecordingMicroCaptureBackend, make_compute_pipeline, real_graphics_pipeline};
use super::*;
use crate::frameorder::{Entry, Op, Place, Reach, Touch, Via};
use crate::object::guid;
use crate::pipeline::host::TablePlan;
use crate::pipeline::interface::PipelineLayout;

const HEAP_SLOTS: u32 = 1024;
const FIRST_SLOT: u32 = 64;

/// Runs `body` in a process of its own, with a backend and the recording started as in the game.
fn recorded(name: &str, body: impl FnOnce()) {
    let folder = std::env::temp_dir().join(format!("vesuvite-order-{name}"));
    let test = format!("draw::linux::order_tests::{name}");
    let ran = crate::test_child::run_in_isolated_child_with("VSV_TEST_ORDER", &test, |child| {
        child.env(crate::frameorder::ENV, "1@1").env("VSV_DUMP_DIR", &folder);
    });
    if !ran {
        let _ = std::fs::remove_dir_all(&folder);
        return;
    }
    crate::backend::install_backend(Box::new(BackendAdapter(RecordingMicroCaptureBackend::new(65535))));
    crate::host::host().expect("a host");
    assert!(crate::cardzones::times(), "the recording turns the card's times on");
    crate::frameorder::presented();
    assert!(crate::frameorder::on());
    body();
}

fn list() -> (HostList, CmdListHandle) {
    let cmd = crate::backend::backend().expect("backend").create_cmd_list(QueueKind::Graphics, true).expect("list");
    (HostList::new(cmd), cmd)
}

fn ops(list: &HostList) -> Vec<Op> {
    let log = list.zones.order().take().expect("a list made during the recording has a log");
    log.entries.into_iter().filter_map(|e| if let Entry::Op(op) = e { Some(op) } else { None }).collect()
}

fn memory(resource: usize, len: usize) -> u64 {
    let at = Box::leak(vec![0u128; len / 16].into_boxed_slice()).as_ptr() as u64;
    crate::shadow::register(resource, at, len as u64);
    at
}

fn find(op: &Op, via: Via) -> &Touch {
    let mut found = op.touches.iter().filter(|t| t.via == via);
    let touch = found.next().unwrap_or_else(|| panic!("no {via:?} in {op:?}"));
    assert!(found.next().is_none(), "one {via:?}");
    touch
}

#[test]
fn a_dispatch_names_its_root_views_and_what_it_may_write() {
    recorded("a_dispatch_names_its_root_views_and_what_it_may_write", || {
        let (written, read) = (memory(0x5001, 256), memory(0x5002, 512));
        let mut pipe = make_compute_pipeline(
            "order",
            101,
            vec![UserData { index: 0, root: RootType::Constants, slot: 2, dword: 0 }],
            4,
            false,
            vec![RootBinding { slot: 0, kind: RootDescKind::Uav }, RootBinding { slot: 1, kind: RootDescKind::Srv }],
            &[],
        );
        let roots = place_roots([(0, RootKind::View), (1, RootKind::View), (2, RootKind::Constants(1))]).unwrap();
        pipe.layout = PipelineLayout(PushPlan::join(Some(StagePlan::seal(Side::Compute, roots, vec![], None, 0).unwrap()), None).unwrap());
        let stores = pipe.stages[0].translated().stores;
        let mut state = State::default();
        state.set_view(true, 0, written, 256);
        // The title gives this one no length.
        state.set_view(true, 1, read + 64, 0);
        let backend = crate::backend::backend().expect("backend");
        let mut seen = Vec::new();
        for constant in [7, 7, 8] {
            let (list, cmd) = list();
            state.set_constants(true, 2, &[constant], 0);
            state.dispatch_pipeline(backend, &list, cmd, &pipe, 2, 3, 1, false);
            seen.extend(ops(&list));
        }
        assert_eq!(seen.len(), 3);
        let op = &seen[0];
        assert_eq!((op.kind, &op.args[..], op.indirect), ("dispatch", &[2, 3, 1][..], false));
        let program = op.program.as_ref().expect("a program");
        assert_eq!((program.name.as_str(), &program.stages[0].hash), ("order", &pipe.stages[0].shader.hash));
        let uav = find(op, Via::Unordered);
        assert_eq!((&uav.place, uav.reads, uav.writes, uav.open), (&Place::Buffer { at: written, len: 256 }, true, stores, false));
        let srv = find(op, Via::Read);
        assert_eq!((&srv.place, srv.writes, srv.open), (&Place::Buffer { at: read + 64, len: 448 }, false, true), "to the buffer's end, and said so");
        assert_eq!(seen[0].constants, seen[1].constants);
        assert_ne!(seen[0].constants, seen[2].constants);
    });
}

fn view_heap() -> This {
    let desc = [0u32, HEAP_SLOTS, 1, 0, 0, 0, 0, 0];
    let iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut heap: This = std::ptr::null_mut();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null_mut(), desc.as_ptr().cast(), &raw const iid, &raw mut heap), 0);
    heap
}

fn put_view(heap: This, slot: u32, address: u64, len: u32) {
    let handle = crate::descriptor::heap(heap).handle(slot).expect("slot");
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (1, len);
    let mut view = [0u32; 16];
    (view[0], view[1], view[6]) = (DxgiFormat::R32_UINT.0, 1, len / 4);
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw const resource, &raw const view, handle);
}

fn used(entry: u32, root: RootType) -> UsedResource {
    UsedResource { kind: ResourceType::Srv, root, table_offset_dwords: entry * 8, lower_bound: 0, stride: 0, dwords: 8, user_data: 0, slot: 0 }
}

#[test]
fn a_table_names_the_entries_used_and_an_unknown_one_is_said() {
    recorded("a_table_names_the_entries_used_and_an_unknown_one_is_said", || {
        let heap = view_heap();
        let (a, b) = (memory(0x6001, 256), memory(0x6002, 256));
        put_view(heap, FIRST_SLOT + 1, a, 256);
        put_view(heap, FIRST_SLOT + 5, b, 128);
        let mut pipe = make_compute_pipeline("table", 102, Vec::new(), 0, false, Vec::new(), &[]);
        let table = |every_slot| TablePlan {
            slot: 0,
            used: vec![used(5, RootType::Table)],
            named: Vec::new(),
            named_bits: Vec::new(),
            indexed: Vec::new(),
            halves: Vec::new(),
            half_dwords: Vec::new(),
            slot_bits: vec![1 << 1],
            every_slot,
            #[cfg(feature = "diagnostics")]
            constant_reads: Vec::new(),
        };
        let mut state = State::default();
        state.heaps = [heap as usize, 0];
        let base = crate::descriptor::heap(heap).handle(FIRST_SLOT).expect("slot");
        state.compute_roots = vec![Root::Table(base)];
        let mut order = |state: &State, plan| {
            pipe.stages[0].plan.tables = vec![plan];
            let (list, _) = list();
            state.order(&list, &pipe, "dispatch", &[1, 1, 1]);
            ops(&list).remove(0)
        };
        let op = order(&state, table(false));
        let mut places: Vec<_> = op.touches.iter().map(|t| t.place.clone()).collect();
        places.sort_by_key(|p| if let Place::Buffer { len, .. } = p { *len } else { 0 });
        assert_eq!(places, [Place::Buffer { at: b, len: 128 }, Place::Buffer { at: a, len: 256 }], "a view is as long as it says");
        assert!(op.unknown.iter().all(|u| u.why != Reach::Table));
        // The shader picks an entry by an index, and nothing says what the table holds.
        let op = order(&state, table(true));
        let reach = op.unknown.iter().find(|u| u.why == Reach::Table).expect("said, not guessed");
        assert_eq!((reach.at, reach.reads_buffers, reach.reads_images), (base, true, true));
    });
}

#[test]
fn a_shader_that_goes_to_computed_addresses_reaches_everything() {
    recorded("a_shader_that_goes_to_computed_addresses_reaches_everything", || {
        let mut pipe = make_compute_pipeline("address", 103, Vec::new(), 0, false, Vec::new(), &[]);
        let writes = pipe.stages[0].translated().stores_by_address;
        pipe.stages[0].plan.memory = true;
        let (list, _) = list();
        State::default().order(&list, &pipe, "dispatch", &[1, 1, 1]);
        let op = ops(&list).remove(0);
        let reach = op.unknown.iter().find(|u| u.why == Reach::Address).expect("said");
        assert_eq!((reach.reads_buffers, reach.writes_buffers), (true, writes));
    });
}

#[test]
fn a_draw_names_its_buffers_and_depth() {
    recorded("a_draw_names_its_buffers_and_depth", || {
        let (vertices, indices) = (memory(0x7001, 64), memory(0x7002, 32));
        let (_, pipe) = real_graphics_pipeline();
        let mut title = [0u32; 14];
        (title[0], title[2], title[4], title[6], title[7], title[8], title[9], title[12]) = (3, 0x1_0000, 64, 32, 1 | 1 << 16, 19, 1, 2);
        let texture = crate::resource::test_hosted_texture(0x9200_0000, &title, vesuvite_gpu_abi::ImageId::from_parts(88, 1));
        let handle: &'static [u64; 16] = Box::leak(Box::new([0; 16]));
        let handle = handle.as_ptr() as u64;
        crate::descriptor::create_dsv(std::ptr::null_mut(), texture.this(), &[20, 3, 0, 0, 0, 0], handle);
        let mut state = State::default();
        let (list, _) = list();
        state.set_vertex_buffers(0, &[VertexView { address: vertices, size: 64, stride: 16 }]);
        state.set_index_buffer(Some(&IndexView { address: indices, size: 32, format: DxgiFormat::R16_UINT.0 }));
        state.depth = crate::descriptor::TargetRef::dsv(handle);
        state.order(&list, pipe, "draw", &[6, 1, 0, 0, 0]);
        let op = ops(&list).remove(0);
        assert_eq!(find(&op, Via::Indices).place, Place::Buffer { at: indices, len: 32 });
        if pipe.slots & 1 != 0 {
            assert_eq!(find(&op, Via::Vertices).place, Place::Buffer { at: vertices, len: 64 });
        }
        let graphics = pipe.graphics.as_deref().expect("graphics state").depth_stencil();
        let depth = op.touches.iter().find(|t| t.via == Via::Depth);
        assert_eq!(depth.is_some(), graphics.depth_enable != 0 || graphics.stencil_enable != 0);
        if let Some(Touch { place: Place::Image { at, part, .. }, .. }) = depth {
            assert_eq!((*at, part.planes), (0x9200_0000, (0, 2)), "depth and stencil");
        }
        drop(Arc::clone(&texture));
    });
}

/// Run by hand: what the recording costs a dispatch with a table of 24 buffers, and how many bytes it adds to the file.
#[test]
#[ignore = "a measurement, not a check"]
fn measure_the_cost_of_a_recorded_dispatch() {
    const DISPATCHES: u32 = 10_000;
    const ENTRIES: u32 = 24;
    recorded("measure_the_cost_of_a_recorded_dispatch", || {
        let heap = view_heap();
        for k in 0..ENTRIES {
            put_view(heap, FIRST_SLOT + k, memory(0x8000 + k as usize, 4096), 4096);
        }
        let mut pipe = make_compute_pipeline("cost", 104, Vec::new(), 0, false, Vec::new(), &[]);
        pipe.stages[0].plan.tables = vec![TablePlan {
            slot: 0,
            used: (0..ENTRIES).map(|k| used(k, RootType::Table)).collect(),
            named: Vec::new(),
            named_bits: Vec::new(),
            indexed: Vec::new(),
            halves: Vec::new(),
            half_dwords: Vec::new(),
            slot_bits: Vec::new(),
            every_slot: false,
            #[cfg(feature = "diagnostics")]
            constant_reads: Vec::new(),
        }];
        let mut state = State::default();
        state.heaps = [heap as usize, 0];
        state.compute_roots = vec![Root::Table(crate::descriptor::heap(heap).handle(FIRST_SLOT).expect("slot"))];
        let (list, _) = list();
        let start = std::time::Instant::now();
        for i in 0..DISPATCHES {
            state.order(&list, &pipe, "dispatch", &[i, 1, 1]);
        }
        let noted = start.elapsed();
        for _ in 0..crate::frameorder::PRESENTS_AHEAD {
            crate::frameorder::presented();
        }
        let start = std::time::Instant::now();
        crate::frameorder::sent(1, crate::cardzones::TitleQueue::Direct, &[&*list.zones], Vec::new);
        let sent = start.elapsed();
        crate::frameorder::presented();
        let start = std::time::Instant::now();
        crate::frameorder::landed(1, Default::default);
        let written = start.elapsed();
        crate::frameorder::presented();
        let folder = std::path::PathBuf::from(std::env::var_os("VSV_DUMP_DIR").expect("set for the child"));
        let bytes = std::fs::metadata(folder.join("frame-order.jsonl")).expect("the file").len();
        println!(
            "per dispatch with {ENTRIES} buffers: {:.1} us to note, {:.2} us at the send, {:.1} us to write, {} bytes",
            noted.as_secs_f64() * 1e6 / f64::from(DISPATCHES),
            sent.as_secs_f64() * 1e6 / f64::from(DISPATCHES),
            written.as_secs_f64() * 1e6 / f64::from(DISPATCHES),
            bytes / u64::from(DISPATCHES)
        );
    });
}
