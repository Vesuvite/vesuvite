//! The same rays with slots in the push data, as every replaced program traces, and with slots found in the view heap's records by numbers in data, as the light shadow programs do. The hits are compared bit for bit with each other, and each with what the triangles themselves say.
//!
//! The modules are made by the tools that make those programs, from `scripts/replacement_interface/tests/fixtures/records` (`F` below) with the signature `{"0000000000000012.compute": {"roots": [{"slot": 1, "kind": "Table", "words": 1, "user": 5}], "tables": {"1": 4}}}`:
//! `records.py F signature.json W --only 0000000000000012` leaves it in `W/by-address`, and its plan in `W/placed`: the slots of entries 0 to 3 in the words from 5 on. `0000000000000013`, which picks, is made the same way: entry 0, the numbers, in word 5, and entry 2, the result, in word 6.

use vesuvite_gpu_abi::{AccelStructBuildFlags, AccelStructHandle, AccelStructInputs, AccelStructLevel, BarrierAccess, BarrierSync, GlobalBarrier, RtInstanceDesc, RtTriangleGeometry};
use vesuvite_gpu_abi::interface::host_block;
use vesuvite_gpu_abi::view_record::{Content, pack};

use super::*;

/// As in `rays.hlsli`.
const GRID: usize = 32;
const SCENES: usize = 3;
type Hit = [u32; 4];
const BYTES: u64 = (SCENES * GRID * GRID * size_of::<Hit>()) as u64;
const FAST: u32 = AccelStructBuildFlags::PREFER_FAST_TRACE.0;
const MISS: Hit = [0; 4];
const RESULT_SLOT: u32 = 302;
/// Nobody writes it: null.
const NOTHING_SLOT: u32 = 303;
const PICKED_SLOT: u32 = 304;
const LIGHTS_SLOT: u32 = 305;

fn filled<T: Copy>(backend: &VulkanBackend, data: &[T]) -> BufferId {
    let id = backend.create_buffer(MemoryKind::Upload, MemoryPool::RayTracing, size_of_val(data) as u64, false, true).expect("buffer");
    let to = backend.buffer_mapped_ptr(id).expect("mapped");
    // SAFETY: the buffer is new and has room for `data`.
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), to, size_of_val(data)) };
    id
}

/// Records the build of `inputs`; the structure and its card address.
fn build(backend: &VulkanBackend, cmd: CmdListHandle, level: AccelStructLevel, inputs: &AccelStructInputs) -> (AccelStructHandle, u64) {
    let room = backend.rt_prebuild_info(inputs, FAST).expect("sizes");
    let buffer = |bytes| backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, bytes, true, true).expect("buffer");
    let size = room.result_data_max_size.max(256);
    let made = backend.create_accel_struct(level, buffer(size), 0, size).expect("a structure");
    let scratch = backend.buffer_gpu_address(buffer(room.scratch_data_size + 256)).next_multiple_of(256);
    backend.cmd_build_accel_struct(cmd, made, None, inputs, FAST, scratch, None);
    let written = |sync, access| GlobalBarrier { sync: [BarrierSync::BUILD_RTAS.0, sync], access: [BarrierAccess::RTAS_WRITE.0, access] };
    let after = [written(BarrierSync::BUILD_RTAS.0, BarrierAccess::RTAS_READ.0), written(BarrierSync::COMPUTE_SHADING.0, BarrierAccess::RTAS_READ.0)];
    backend.cmd_barrier(cmd, &after, &[], &[]);
    (made, backend.accel_struct_gpu_address(made))
}

/// A module as the loader of replaced programs hands it on: ray queries that skip boxes, Vulkan's memory model.
fn loaded(spv: &[u8]) -> Vec<u8> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let done = vesuvite_shader::emit_spirv::remap_dxc_spirv(&words, vesuvite_shader::HwStage::Cs).expect("the loader's step");
    assert_ne!(done, words);
    done.into_iter().flat_map(u32::to_le_bytes).collect()
}

/// An uneven sheet over the rays with a hole in every third square.
fn sheet() -> Vec<[f32; 3]> {
    let corner = |x: usize, y: usize| [2.0 * x as f32, 2.0 * y as f32, ((x * 7 + y * 5) % 4) as f32 * 0.5];
    let squares = (0..9).flat_map(|y| (0..9).map(move |x| (x, y))).filter(|(x, y)| (x + 2 * y) % 3 != 0);
    squares.flat_map(|(x, y)| [(x, y), (x + 1, y), (x, y + 1), (x + 1, y), (x + 1, y + 1), (x, y + 1)]).map(|(x, y)| corner(x, y)).collect()
}

/// Where the sheet lies in each scene, by x and z: one, and two behind each other.
const PLACES: [&[[f32; 2]]; 2] = [&[[0.0, 0.0]], &[[1.0, 3.0], [-3.0, 6.0]]];

/// What a ray hits: instance, primitive, distance, and the place in the triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Met {
    instance: u32,
    primitive: u32,
    t: f64,
    place: [f64; 2],
}

/// What a ray of `rays.hlsli` meets first among the `sheet`s at `places`. `None` if arithmetic of the card's precision may see it otherwise: it goes along an edge, or two hits lie at one distance.
fn met(sheet: &[[f32; 3]], places: &[[f32; 2]], [x, y]: [usize; 2]) -> Option<Option<Met>> {
    const NEAR: f64 = 1e-3;
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let along = [if x == GRID - 1 { 0.0 } else { 0.125 }, 0.0625, 1.0];
    let mut hits = Vec::new();
    for (instance, place) in places.iter().enumerate() {
        let from = [(x as f64 + 0.37) * 0.5 - f64::from(place[0]), (y as f64 + 0.37) * 0.5, -8.0 - f64::from(place[1])];
        for (primitive, corners) in sheet.chunks_exact(3).enumerate() {
            let [a, b, c] = [0, 1, 2].map(|i| corners[i].map(f64::from));
            let (ab, ac, to) = (sub(b, a), sub(c, a), sub(from, a));
            let (p, q) = (cross(along, ac), cross(to, ab));
            let area = dot(ab, p);
            let (u, v, t) = (dot(to, p) / area, dot(along, q) / area, dot(ac, q) / area);
            let inside = u.min(v).min(1.0 - u - v);
            if inside.abs() < NEAR {
                return None;
            }
            if inside > 0.0 && (0.0..64.0).contains(&t) {
                hits.push(Met { instance: instance as u32, primitive: primitive as u32, t, place: [u, v] });
            }
        }
    }
    hits.sort_by(|a, b| a.t.total_cmp(&b.t));
    let tie = hits.len() > 1 && hits[1].t - hits[0].t < NEAR;
    (!tie).then(|| hits.first().copied())
}

/// Whether the card's `hit` is `want`: what was hit exactly, distance and place nearly.
fn is_met(hit: Hit, want: Option<Met>) -> bool {
    let Some(want) = want else { return hit == MISS };
    let near = |bits: u32, value: f64| (f64::from(f32::from_bits(bits)) - value).abs() < 1e-3;
    hit[0] == 1 | want.instance << 8 | want.primitive << 16 && near(hit[1], want.t) && near(hit[2], want.place[0]) && near(hit[3], want.place[1])
}

/// Without a card: nearly every ray has one answer, and rays that miss one scene, or hit another sheet or triangle in the other, are among them.
#[test]
fn the_triangles_say_what_nearly_every_ray_hits() {
    let sheet = sheet();
    let all = PLACES.map(|places| (0..GRID * GRID).map(|i| met(&sheet, places, [i % GRID, i / GRID])).collect::<Vec<_>>());
    let clear = all.each_ref().map(|scene| scene.iter().flatten().count());
    assert!(clear.iter().all(|&clear| clear > GRID * GRID - 40), "{clear:?}");
    let [first, second] = [0, 1].map(|scene: usize| move |x: usize, y: usize| (scene, y * GRID + x));
    let of = |(scene, ray): (usize, usize)| all[scene][ray].expect("a ray with one answer");
    assert_eq!(of(first(3, 5)), None);
    let behind = of(second(3, 5)).expect("a hit");
    assert_eq!(behind.instance, 1, "through a hole of the first sheet");
    let (one, two) = (of(first(5, 7)).expect("a hit"), of(second(5, 7)).expect("a hit"));
    assert!(one.instance == 0 && one.t < two.t);
    let bits = |met: Met| [1 | met.instance << 8 | met.primitive << 16, (met.t as f32).to_bits(), (met.place[0] as f32).to_bits(), (met.place[1] as f32).to_bits()];
    assert!(is_met(bits(one), Some(one)) && is_met(MISS, None));
    assert!(!is_met(bits(one), Some(two)) && !is_met(bits(one), None) && !is_met(MISS, Some(one)));
}

#[test]
fn a_structure_by_its_slot_and_one_picked_from_the_view_heap_trace_the_same_rays() {
    let Some(rig) = Rig::new() else { return };
    let b = &rig.backend;
    if !b.test_device().has_ray_query {
        return skip("the device traces no rays");
    }
    let list = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let sheet = sheet();
    let geometry = RtTriangleGeometry {
        transform_va: 0,
        index_format: DxgiFormat::UNKNOWN,
        vertex_format: DxgiFormat::R32G32B32_FLOAT,
        index_count: 0,
        vertex_count: sheet.len() as u32,
        index_buffer_va: 0,
        vertex_buffer_va: b.buffer_gpu_address(filled(b, &sheet)),
        vertex_stride: size_of::<[f32; 3]>() as u64,
        flags: 1,
    };
    let (_, bottom) = build(b, list, AccelStructLevel::BottomLevel, &AccelStructInputs::BottomLevel { geometries: vec![geometry] });
    let scenes = PLACES.map(|places| {
        let placed = |(number, &[x, z]): (usize, &[f32; 2])| RtInstanceDesc {
            transform: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, z]],
            instance_id_and_mask: number as u32 | 0xff << 24,
            sbt_offset_and_flags: 0,
            acceleration_structure: bottom,
        };
        let instances: Vec<_> = places.iter().enumerate().map(placed).collect();
        let inputs = AccelStructInputs::TopLevel { num_instances: instances.len() as u32, instance_descs_va: b.buffer_gpu_address(filled(b, &instances)) };
        build(b, list, AccelStructLevel::TopLevel, &inputs).1
    });

    // The second place is the set's last one.
    let slots = [310, FINAL_VIEW_SLOTS - 1];
    assert!(slots.into_iter().zip(scenes).all(|(slot, scene)| b.write_srv_accel_struct(rig.set, slot, scene)));
    let results: [BufferId; 2] = std::array::from_fn(|_| b.create_buffer(MemoryKind::ReadBack, MemoryPool::Bind, BYTES, true, false).expect("buffer"));
    assert_eq!(b.write_final_buffer(RESULT_SLOT, b.buffer_gpu_address(results[0]), BYTES), ViewWrite::Written);
    assert_eq!(b.write_final_buffer(PICKED_SLOT, b.buffer_gpu_address(results[1]), BYTES), ViewWrite::Written);
    // A view heap of six places, and lights that name three of them: two structures, and a buffer's view.
    let mut heap = [[0u32; 8]; 6];
    for (place, slot) in [(4, slots[0]), (1, slots[1])] {
        heap[place] = pack(Content::Numbered { number: 7 + slot, slot }, 1).expect("a record");
    }
    heap[2] = pack(Content::Memory { address: b.buffer_gpu_address(results[1]), size: 256, stride: 4, slot: RESULT_SLOT }, 1).expect("a record");
    let mut block = [0u64; host_block::BYTES as usize / 8];
    block[host_block::VIEW_HEAP as usize / 8] = b.buffer_gpu_address(filled(b, &heap));
    let block = b.buffer_gpu_address(filled(b, &block));
    let lights = filled(b, &[4u32 | 0xab << 24, 1, 2, 0]);
    assert_eq!(b.write_final_buffer(LIGHTS_SLOT, b.buffer_gpu_address(lights), 16), ViewWrite::Written);

    let groups = GRID as u32 / 8;
    let records = b.create_compute_pipeline(&compute(RECORDS, &loaded(include_bytes!("records_shaders/rays_records.comp.spv")))).expect("pipeline");
    let mut words = [0; WORDS];
    words[5..9].copy_from_slice(&[slots[0], slots[1], RESULT_SLOT, NOTHING_SLOT]);
    b.cmd_bind_records(list, &RecordsBind { compute: true, pipeline: Some(records), push: &words, first: 0..12, pixel: 64..64 }).expect("bind");
    b.cmd_dispatch(list, groups, groups, 1);
    let picked = b.create_compute_pipeline(&compute(RECORDS, &loaded(include_bytes!("records_shaders/rays_picked.comp.spv")))).expect("pipeline");
    let mut words = [0; WORDS];
    (words[0], words[1]) = (block as u32, (block >> 32) as u32);
    words[5..7].copy_from_slice(&[LIGHTS_SLOT, PICKED_SLOT]);
    b.cmd_bind_records(list, &RecordsBind { compute: true, pipeline: Some(picked), push: &words, first: 0..12, pixel: 64..64 }).expect("bind");
    b.cmd_dispatch(list, groups, groups, 1);
    rig.run_list(list);

    let [new, picked] = results.map(|id| {
        let at = b.buffer_mapped_ptr(id).expect("mapped").cast_const().cast::<Hit>();
        // SAFETY: the card is done, and the buffer holds this many.
        (0..SCENES * GRID * GRID).map(|i| unsafe { at.add(i).read_volatile() }).collect::<Vec<_>>()
    });
    let hits: Vec<_> = new.chunks(GRID * GRID).map(|scene| scene.iter().filter(|&&hit| hit != MISS).count()).collect();
    println!("{} rays a scene, hits {hits:?}", GRID * GRID);
    let first = new.iter().zip(&picked).position(|(a, b)| a != b);
    assert_eq!(first.map(|i| (i, new[i], picked[i])), None, "the first ray that differs where the structure is picked from the view heap");
    assert!(hits[0] > 200 && hits[1] > hits[0] && hits[1] < GRID * GRID - 50, "rays that hit and rays that miss, in both: {hits:?}");
    assert!(new[GRID * GRID..][..GRID * GRID].iter().any(|hit| hit[0] >> 8 & 0xff == 1), "the second sheet is seen through the holes of the first");
    assert_eq!(hits[2], 0, "a null structure");
    for (way, seen) in [("by its slot", &new), ("picked", &picked)] {
        for (scene, places) in PLACES.iter().enumerate() {
            for ray in 0..GRID * GRID {
                let Some(want) = met(&sheet, places, [ray % GRID, ray / GRID]) else { continue };
                let hit = seen[scene * GRID * GRID + ray];
                assert!(is_met(hit, want), "scene {scene} {way}, ray {}, {}: {hit:x?}, and the triangles say {want:?}", ray % GRID, ray / GRID);
            }
        }
    }
}

/// The driver makes the pipelines of the real programs that pick their structure. `VSV_TEST_REPLACEMENTS=<shader-replace-spv of a build>`. Nothing runs.
#[test]
#[ignore = "the replacements of a build"]
fn the_driver_makes_the_real_programs_that_pick_their_structure() {
    let Some(rig) = Rig::new() else { return };
    let dir = std::path::PathBuf::from(std::env::var_os("VSV_TEST_REPLACEMENTS").expect("a folder")).join("records");
    for hash in ["07c93bfb77fecebb", "002e93a6cc2aa355", "0e64f14fae060d04", "96ccb14ef981fd85", "dbdbf36298727135"] {
        let name = format!("{hash}.compute.spv");
        let mut desc = compute(RECORDS, &loaded(&std::fs::read(dir.join(&name)).unwrap_or_else(|e| panic!("{name}: {e}"))));
        let sampler = |shader_register| vesuvite_gpu_abi::StaticSamplerDesc { filter: 0, address_u: 1, address_v: 1, address_w: 1, mip_lod_bias: 0.0, max_anisotropy: 1, comparison_func: 0, border_color: 0, min_lod: 0.0, max_lod: 1000.0, shader_register, register_space: 0, shader_visibility: 0 };
        // As their `.interface` files declare.
        desc.schema.static_samplers = vec![sampler(0), sampler(1)];
        let started = std::time::Instant::now();
        let made = rig.backend.create_compute_pipeline(&desc);
        println!("{hash}: {:?} in {:.1} s", made.as_ref().map(|_| "made"), started.elapsed().as_secs_f32());
        made.unwrap_or_else(|e| panic!("{hash}: {e}"));
    }
}
