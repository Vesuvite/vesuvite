//! Real ped shaders drawn through the production `State`: descriptors, bind, pair choice, probe, copies, file.
//! `VSV_CORPUS_PATH` names a copy of `created-shaders.bin`, `VSV_PAIR_SOURCE` a capture with a prepass and a g-buffer draw to take inputs from.
//! The file is left at `VSV_PAIR_OUT` for `veprof_pair_coverage` and `veprof_position_pairs`.

use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::{DxgiFormat, ImageId, QueueKind, Rect, ResourceDesc, SampleDesc, Viewport};
use vesuvite_shader::RootType;
use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind};
use vesuvite_perf_format::{judge_pairs, read_capture_file, read_capture_strict_file, recorder};

use super::super::test_support::MockMicroCaptureBackend;
use super::super::{PROBE_BITSET_BYTES, advance_frame_for_test};
use crate::draw::State;
use crate::host::linux::HostList;
use crate::object::{This, guid};
use crate::pipeline::host::HostPipeline;
use crate::pipeline::host::captured_shader_tests::{corpus_containers, rtx4090};

const HEAP_SLOTS: u32 = 16384;
const MESHLET_LIST_SLOT: u32 = 0x96;
const VERTEX_SLOT: u32 = 0x54;
const VERTEX_BYTES: usize = 4 << 20;
const TIMED_DRAWS: u32 = 2000;
const TARGET: [u32; 2] = [2560, 1440];
/// Heap slots between two copies of a draw's tables; the title writes them anew every frame.
const TABLE_STEP: u32 = 0x200;

/// First heap slot of the draw's tables at root parameter 0 and 1.
fn tables(draw: u32) -> [u32; 2] {
    [0x400 + TABLE_STEP * draw, 0x500 + TABLE_STEP * draw]
}
const D32_FLOAT_S8X24_TYPELESS: u32 = 19;
const D32_FLOAT_S8X24_UINT: u32 = 20;

fn words<const N: usize>(kind: u32, data: &[u32]) -> Vec<u8> {
    let mut out = [0u32; N];
    out[0] = kind;
    out[1..=data.len()].copy_from_slice(data);
    out.map(u32::to_le_bytes).concat()
}

fn shader(kind: u64, code: &[u8]) -> Vec<u8> {
    [kind, code.as_ptr() as u64, code.len() as u64].map(u64::to_le_bytes).concat()
}

/// A pipeline with reverse depth, writes on and the stencil the title uses.
fn pipeline(stages: &[Vec<u8>], targets: &[u32]) -> (This, &'static HostPipeline) {
    #[repr(C)]
    struct Stream {
        size: usize,
        at: *const u8,
    }
    let stencil = [1, 1, 3, 8, 1, 1, 3, 8];
    let mut depth = vec![1, 1, 7, 1, 0xffff];
    depth.extend(stencil);
    let mut formats = [0u32; 9];
    formats[..targets.len()].copy_from_slice(targets);
    formats[8] = targets.len() as u32;
    let mut stream = stages.concat();
    stream.extend(words::<12>(10, &[3, 3, 1, 0, 0, 0, 1]));
    stream.extend(words::<14>(11, &depth));
    stream.extend(words::<2>(14, &[3]));
    stream.extend(words::<10>(15, &formats));
    stream.extend(words::<2>(16, &[D32_FLOAT_S8X24_UINT]));
    let desc = Stream { size: stream.len(), at: stream.as_ptr() };
    let iid = guid(0x765a30f3, 0xf624, 0x4c6f, [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45]);
    let mut made: This = std::ptr::null_mut();
    assert_eq!(crate::pipeline::create_stream(std::ptr::null_mut(), (&raw const desc).cast(), &raw const iid, &raw mut made), 0);
    crate::pipeline::wait_until_all_made();
    let host = crate::pipeline::host_pipeline(made);
    let why = || crate::pipeline::indirect_pipeline_diagnostic(made, vesuvite_gpu_abi::IndirectKind::DispatchMesh).0;
    (made, host.unwrap_or_else(|| panic!("no host pipeline: {:?}", why())))
}

fn view_heap() -> This {
    let desc = [0u32, HEAP_SLOTS, 1, 0, 0, 0, 0, 0];
    let iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut heap: This = std::ptr::null_mut();
    assert_eq!(crate::descriptor::create_heap(std::ptr::null_mut(), desc.as_ptr().cast(), &raw const iid, &raw mut heap), 0);
    heap
}

/// Title memory with its host copy, alive for the run.
struct Memory {
    mock: &'static MockMicroCaptureBackend,
    next: usize,
}

impl Memory {
    fn put(&mut self, bytes: &[u8]) -> u64 {
        // 256 bytes of alignment, as constant buffers need.
        let block: &'static mut [u128] = Box::leak(vec![0u128; bytes.len().div_ceil(16) + 16].into_boxed_slice());
        let at = (block.as_ptr() as usize).next_multiple_of(256);
        // SAFETY: the block has 256 spare bytes and lives for the rest of the process.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len()) };
        self.next += 1;
        crate::shadow::register(0x7000 + self.next, at as u64, bytes.len() as u64);
        let copy = crate::shadow::find(at as u64, bytes.len() as u64).expect("a host copy");
        self.mock.write_buffer(copy.buffer, copy.offset(at as u64) as usize, bytes);
        at as u64
    }
}

fn write_buffer_view(heap: This, slot: u32, address: u64, len: usize, format: u32) {
    let heap = crate::descriptor::heap(heap);
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (1, len as u32);
    let mut view = [0u32; 16];
    let raw = format == DxgiFormat::R32_TYPELESS.0;
    // A structured view of dwords stands for the title's structured buffers: the shaders fetch raw words from both.
    (view[0], view[1], view[6]) = (format, 1, (len / 4) as u32);
    if raw {
        view[8] = 1;
    } else if format == 0 {
        view[7] = 4;
    }
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    let handle = heap.handle(slot).expect("heap slot");
    crate::descriptor::create_placed_srv(std::ptr::null_mut(), &raw const resource, &raw const view, handle);
}

/// Floats in -1..1 that any decoder of the vertex data accepts.
fn vertices() -> Vec<u8> {
    let mut x = 0x9e37_79b9u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..VERTEX_BYTES / 4).flat_map(|_| next().to_le_bytes()).collect()
}

struct Side {
    title: This,
    host: &'static HostPipeline,
    sample: v1::PipelineInputSample,
    /// What its tables hold: root parameter, entry, address, size, format, whether it is a constant buffer.
    entries: Vec<(u32, u32, u64, usize, u32, bool)>,
}

#[test]
#[ignore = "needs VSV_CORPUS_PATH, VSV_PAIR_SOURCE and VSV_PAIR_OUT"]
fn a_ped_drawn_through_the_state_is_recorded_as_a_pair() {
    let path = |key: &str| std::path::PathBuf::from(std::env::var_os(key).unwrap_or_else(|| panic!("{key} is unset")));
    let (source, out) = (path("VSV_PAIR_SOURCE"), path("VSV_PAIR_OUT"));
    // A list of both pipelines records their draws alone.
    let selection = std::env::var("VSV_PAIR_SELECTION").unwrap_or_else(|_| "characters".to_owned());
    let alone = selection.contains('/');
    let source = read_capture_file(&source).expect("source capture");
    let hash_of = |s: &v1::PipelineInputSample, stage: ShaderStageKind| {
        let found = s.stages.iter().find(|x| x.stage == stage as i32)?;
        source.strings.resolve(found.shader_hash_id).map(ToOwned::to_owned)
    };
    let [p, g] = source.capture.pipeline_inputs.first_chunk::<2>().expect("two draws").clone();
    let hashes = [hash_of(&p, ShaderStageKind::Mesh), hash_of(&g, ShaderStageKind::Mesh), hash_of(&g, ShaderStageKind::Pixel)].map(|h| h.expect("shader hash"));
    let code = corpus_containers(&hashes.each_ref().map(String::as_str));

    let mock = MockMicroCaptureBackend::install_e2e_global();
    *mock.caps.lock().unwrap() = Some(rtx4090());
    let host = crate::host::host().expect("host over the mock");
    let backend = crate::backend::backend().expect("installed backend");
    let config = v1::PipelineInputConfig { enabled: true, pair_selection: selection.clone(), ..Default::default() };
    let _ = std::fs::remove_file(&out);
    let session = recorder::init_path(&out, v1::RunHeader { pipeline_inputs: Some(config), ..Default::default() }).expect("capture starts");
    advance_frame_for_test(100);

    let prepass = pipeline(&[shader(24, &code[0])], &[]);
    let gbuffer = pipeline(&[shader(24, &code[1]), shader(2, &code[2])], &[29, 28, 28, 28, 34, 28]);
    for stage in [prepass.1, gbuffer.1].iter().flat_map(|p| &p.stages) {
        let used = &stage.translated().used;
        let filter = State::stage_resource_heap_filter_parts(used, stage.plan.lists, stage.plan.tables.iter().map(|t| t.slot));
        println!("{} {}: heap filter {filter:?}, lists {}", stage.shader.stage, stage.shader.hash, stage.plan.lists);
    }
    let heap = view_heap();
    let mut memory = Memory { mock, next: 0 };
    let blob = |b: &v1::BoundResourceInput| source.capture.input_blobs.iter().find(|x| x.sha256 == b.blob_sha256).map(|x| x.data.as_slice());

    // One address per content: both passes bind the mesh's buffers at the same place.
    let mut placed: Vec<(Vec<u8>, u64)> = Vec::new();
    let vertex_data = vertices();
    let mut sides = Vec::new();
    for ((title, host), sample) in [prepass, gbuffer].into_iter().zip([p, g]) {
        let mut entries = Vec::new();
        for b in sample.bindings.iter().filter(|b| b.stage == ShaderStageKind::Mesh as i32 && b.byte_len > 0) {
            let vertex = (b.root_slot, b.table_slot_offset) == (0, VERTEX_SLOT);
            let bytes = if vertex { vertex_data.as_slice() } else { blob(b).expect("the source holds its contents") };
            let shared = placed.iter().find(|(sha, _)| *sha == b.blob_sha256 && bytes.len() > 1024).map(|x| x.1);
            let address = shared.unwrap_or_else(|| memory.put(bytes));
            placed.push((b.blob_sha256.clone(), address));
            let source = BindingSourceKind::try_from(b.source).unwrap_or_default();
            if matches!(source, BindingSourceKind::TableSrv | BindingSourceKind::TableCbv) {
                entries.push((b.root_slot, b.table_slot_offset, address, bytes.len(), b.dxgi_format, source == BindingSourceKind::TableCbv));
            }
        }
        sides.push(Side { title, host, sample, entries });
    }

    let args = sides[0].sample.bindings.iter().find(|b| b.source == BindingSourceKind::IndirectArgs as i32).and_then(|b| blob(b)).expect("indirect arguments");
    let groups = u32::from_le_bytes(args[..4].try_into().expect("4 bytes")) as usize;
    // The visible-meshlet list, one dword per workgroup from where the draws' root constant points.
    let constant = sides[0].sample.stages[0].user_data.iter().copied().find(|v| v & 0x1000_0000 != 0).expect("the draw reads the meshlet list");
    assert_eq!(constant & 0x3ff, MESHLET_LIST_SLOT);
    // Each pass has its own part of the list; the g-buffer's names the same meshlets backwards.
    let first = 16 * (constant >> 10 & 0x1_ffff) as usize;
    let gbuffer_first = first + 0x4000;
    for v in &mut sides[1].sample.stages[0].user_data {
        if *v == constant {
            *v = 0x1000_0000 | (gbuffer_first as u32 / 16) << 10 | MESHLET_LIST_SLOT;
        }
    }
    let mut list = vec![0u32; 1 << 19];
    for i in 0..groups {
        list[first + i] = i as u32;
        list[gbuffer_first + i] = (groups - 1 - i) as u32;
    }
    let list_address = memory.put(&list.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    write_buffer_view(heap, MESHLET_LIST_SLOT, list_address, 2 << 20, DxgiFormat::R32_UINT.0);

    let image = ImageId::from_parts(8800, 1);
    let depth_desc = ResourceDesc {
        dimension: 3,
        width: u64::from(TARGET[0]),
        height: TARGET[1],
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat(D32_FLOAT_S8X24_TYPELESS),
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 2,
        ..ResourceDesc::default()
    };
    mock.register_image(image, depth_desc);
    let mut title_desc = [0u32; 14];
    (title_desc[0], title_desc[2], title_desc[4], title_desc[6]) = (3, 0x1_0000, TARGET[0], TARGET[1]);
    (title_desc[7], title_desc[8], title_desc[9], title_desc[12]) = (1 | 1 << 16, D32_FLOAT_S8X24_TYPELESS, 1, 2);
    let depth_texture = crate::resource::test_hosted_texture(0x9200_0000, &title_desc, image);
    let depth_handle: &'static mut [u64; 16] = Box::leak(Box::new([0; 16]));
    let depth_view = depth_handle.as_ptr() as u64;
    crate::descriptor::create_dsv(std::ptr::null_mut(), depth_texture.this(), &[D32_FLOAT_S8X24_UINT, 3, 0, 0, 0, 0], depth_view);

    // What the instrumented shaders would report: the meshlet list, and the draw's own table at root parameter 1 where it lies this frame.
    let probes: Arc<Mutex<(Vec<vesuvite_gpu_abi::BufferId>, Vec<u32>)>> = Arc::default();
    let seen = Arc::clone(&probes);
    mock.set_on_submit(move || {
        let (readbacks, touched) = &*seen.lock().unwrap();
        let mut bits = vec![0u8; PROBE_BITSET_BYTES];
        for slot in touched {
            bits[*slot as usize / 8] |= 1 << (slot % 8);
        }
        for &buffer in readbacks {
            mock.write_buffer(buffer, 0, &bits);
        }
    });

    let new_list = || HostList::new(backend.create_cmd_list(QueueKind::Graphics, true).expect("list"));
    let describe = |side: &Side, at: [u32; 2]| {
        for &(root, entry, address, len, format, constant) in &side.entries {
            let slot = at[root as usize] + entry;
            if constant {
                let handle = crate::descriptor::heap(heap).handle(slot).expect("heap slot");
                crate::descriptor::create_cbv(std::ptr::null_mut(), &[address as u32, (address >> 32) as u32, len as u32, 0], handle);
            } else {
                write_buffer_view(heap, slot, address, len, format);
            }
        }
    };
    let draw = |side: &Side, list: &HostList, at: [u32; 2]| {
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_pipeline(side.title);
        state.set_topology(list, side.sample.topology);
        state.set_targets(list, &[], crate::descriptor::TargetRef::dsv(depth_view));
        let [w, h] = TARGET;
        state.set_viewports(list, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]);
        state.set_scissors(list, &[Rect { left: 0, top: 0, right: w as i32, bottom: h as i32 }]);
        for (root, base) in at.iter().enumerate() {
            state.set_table(false, root as u32, crate::descriptor::heap(heap).handle(*base).expect("table base"), crate::descriptor::cardrec::TableNote::Nothing);
        }
        for (stage, taken) in side.host.stages.iter().zip(&side.sample.stages) {
            for u in stage.spv.user_data.iter().filter(|u| u.root == RootType::Constants) {
                let value = taken.user_data.get(u.index as usize).copied().unwrap_or_default();
                state.set_constants(false, u32::from(u.slot), &[value], u.dword);
            }
        }
        let mut args = 0;
        for b in side.sample.bindings.iter().filter(|b| b.stage == ShaderStageKind::Mesh as i32) {
            let address = placed.iter().find(|(sha, _)| *sha == b.blob_sha256).map(|x| x.1);
            match BindingSourceKind::try_from(b.source).unwrap_or_default() {
                BindingSourceKind::RootSrv => state.set_view(false, b.root_slot, address.expect("placed"), 0),
                BindingSourceKind::IndirectArgs => args = address.expect("placed"),
                _ => {}
            }
        }
        assert!(state.execute_indirect(list, (10, 12, 1), args, None), "the draw is recorded");
    };
    let mut drawn = 0;
    for _ in 0..if alone { 12 } else { 5 } {
        advance_frame_for_test(1);
        for side in &sides {
            let at = tables(drawn);
            drawn += 1;
            describe(side, at);
            let list = new_list();
            draw(side, &list, at);
            let readbacks = list.deferred.lock().unwrap().probe_captures.iter().map(|p| p.readback_buffer).collect();
            let own = side.entries.iter().filter(|e| e.0 == 1).map(|e| at[1] + e.1);
            *probes.lock().unwrap() = (readbacks, std::iter::once(MESHLET_LIST_SLOT).chain(own).collect());
            host.execute(&[&list]);
            host.reap_in_flight();
        }
    }
    // What a matching draw costs the title's thread once its mesh is recorded, over the mock backend.
    let time = |what: &str| {
        for side in &sides {
            describe(side, tables(0));
            let list = new_list();
            let start = std::time::Instant::now();
            for _ in 0..TIMED_DRAWS {
                draw(side, &list, tables(0));
            }
            println!("{what}: {:.2} us per draw of {}", start.elapsed().as_secs_f64() * 1e6 / f64::from(TIMED_DRAWS), side.host.name);
        }
    };
    time("capture on");
    let report = super::report_for_test();
    let id = session.session_id();
    recorder::begin_drain_for(id).expect("running").finish("done").expect("finish");
    drop(session);
    time("capture off");
    println!("{report:#?}");

    let read = read_capture_strict_file(&out).expect("a valid file");
    let samples = &read.capture.pipeline_inputs;
    let pairs = judge_pairs(samples);
    for s in samples {
        println!("unsupported: {:?}", s.unsupported_bindings.iter().map(|u| (u.stage, u.source, u.root_slot, u.table_slot_offset, read.strings.resolve(u.detail_id))).collect::<Vec<_>>());
    }
    if alone {
        assert!(pairs.is_empty() && samples.len() == 2 && report.listed.iter().all(|l| l.kept && l.work > 0), "{report:?}");
    } else {
        assert!(pairs.len() == 1 && pairs[0].problems.is_empty(), "{pairs:?}");
    }
    for s in samples {
        let of = |kind: BindingSourceKind| s.bindings.iter().filter(|b| b.source == kind as i32).collect::<Vec<_>>();
        let list = of(BindingSourceKind::ResourceHeap);
        assert!(list.iter().any(|b| b.table_slot_offset == MESHLET_LIST_SLOT && b.byte_len == 2 << 20), "the meshlet list");
        assert_eq!(s.touched_heap_slots, Some(list.len() as u32), "every touched slot is a binding, the moved tables included");
        assert!(list.len() > 1 && s.unsupported_bindings.is_empty());
        assert!(of(BindingSourceKind::TableSrv).iter().any(|b| (b.root_slot, b.table_slot_offset, b.byte_len) == (0, VERTEX_SLOT, VERTEX_BYTES as u64)));
        let depth = s.graphics_state.as_ref().and_then(|g| g.depth_stencil.as_ref()).expect("depth state");
        assert_eq!((depth.depth_enable, depth.depth_write_mask, depth.depth_func, depth.stencil_enable), (true, 1, 7, true));
        let area = s.raster_area.as_ref().expect("viewport");
        assert_eq!((area.viewports[0].width, area.scissors[0].bottom), (TARGET[0] as f32, TARGET[1] as i32));
        let before = of(BindingSourceKind::DepthBeforeDraw);
        let planes: Vec<_> = before.iter().map(|b| (b.plane_slice, b.byte_len)).collect();
        let texels = u64::from(TARGET[0]) * u64::from(TARGET[1]);
        assert_eq!(planes, [(0, 4 * texels), (1, texels)], "depth and stencil before the draw");
        assert_eq!(of(BindingSourceKind::DepthTarget).len(), 1);
    }
}
