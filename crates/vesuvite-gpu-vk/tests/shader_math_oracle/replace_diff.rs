use std::path::Path;

use vesuvite_shader::emit::StaticSampler;
use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::v2::ir::Width;

use crate::gpu::{ComputeDerivativeCaps, spirv_compute_derivatives};
use crate::oracle::{LockedToken, Origin, Provenanced, selected_compiler};

use super::*;

const DEFAULT_REPLACE_DIR: &str = "/opt/vesuvite-lab/target/shader-replace-spv";
pub(crate) const REPLACE_SPEC: Spec = Spec { hash: 0, layout: Layout::TABLES, name: "replacement", groups: [2, 1, 1], seeds: &[1, 7], constants: &[], records: &[], patches: no_patches, texels: &[], policies: &[] };
const SORT_RAY_TILES_SPEC: Spec = Spec { hash: 0xa1bf_269d_5b19_f025, name: "CS_SortRayTiles counts", patches: sort_ray_tile_counts, policies: &[(1, 1, Policy::RadixRunsOf { binding: LIST_BINDING, key_shift: 16, count: SORTED_WORDS }), (1, 2, Policy::RadixRunsOf { binding: LIST_BINDING, key_shift: 24, count: SORTED_WORDS })], ..REPLACE_SPEC };
pub(crate) const WATER_TILES: Spec = Spec { hash: 0xd3c3_3084_7c59_7f3c, name: "CS_ClassifyTilesOptimised_v2", patches: water_tile_lists, ..REPLACE_SPEC };
pub(crate) const WATER_BOUNDS: Spec = Spec { hash: 0xecbd_c68c_0c21_db6f, name: "CS_ClassifyTilesOptimised_v2 BoundsCheck", patches: water_bounds_lists, ..WATER_TILES };
const PROBES: Spec = Spec { hash: 0xca91_c139_2fd0_98a4, name: "ScreenProbes WithFar", patches: screen_probe_camera, ..REPLACE_SPEC };
const PROBES_TWIN: Spec = Spec { hash: 0xd5f6_125b_5272_3fc9, ..PROBES };
pub(crate) const RT_MIXED: Spec = Spec {
    hash: 0x0873_f80d_d84a_3c5c,
    name: "CS_RaytraceShadows_Mixed",
    constants: RT_SHADOW_CONSTANTS,
    patches: rt_shadow_rays,
    texels: &[RT_MIXED_GATE, RT_SHADOW_DEPTH_TEXELS],
    ..REPLACE_SPEC
};
pub(crate) const RT_SHARED: Spec = Spec { hash: 0x51ad_a146_938b_49a2, name: "RaytraceShadows_Shared", ..RT_MIXED };
pub(crate) const RT_VBUFFER: Spec = Spec { hash: 0x08e5_0a38_1bf0_a55d, name: "RaytraceVBuffer", patches: rt_vbuffer_pixels, texels: &[RT_VBUFFER_GATE, RT_VBUFFER_DEPTH], ..REPLACE_SPEC };
pub(crate) const RT_VBUFFER_TILES: Spec = Spec { hash: 0x0fa0_a1fc_b90a_8d21, name: "RaytraceVBuffer tiles", patches: rt_vbuffer_tiles, texels: &[RT_VBUFFER_TILE_GATE, RT_VBUFFER_TILE_DEPTH], ..REPLACE_SPEC };
const RT_SHADOW: Spec = Spec { hash: 0x1250_dc06_56b3_c091, name: "RTShadowTrace", patches: rt_shadow_tiles, ..REPLACE_SPEC };
const RT_DISTANT: Spec = Spec { hash: 0x1782_9ac7_1aab_4e8d, name: "CS_RTDistantShadowTrace_Tiled", patches: rt_distant_tiles, ..REPLACE_SPEC };
const RT_DISTANT_LOD: Spec = Spec { hash: 0xb0f7_1128_0e29_8008, name: "RTDistantLODLightShadow", patches: rt_viewport, ..REPLACE_SPEC };
const RT_GATHER: Spec = Spec { hash: 0x47c4_6db3_87f3_0d7e, name: "DeferredGather", patches: rt_gather_bounds, ..REPLACE_SPEC };
const RT_PPR: Spec = Spec { hash: 0xbe59_cd59_3738_e557, name: "PPR_Raytrace", patches: rt_ppr_bounds, ..REPLACE_SPEC };
pub(crate) const RT_COLLISION: Spec = Spec {
    hash: 0xcaf9_6a32_2914_5fa6,
    name: "CollisionRaytraced",
    constants: &[(RT_ROOT_CONSTANTS, 0, &[0])],
    records: &[(RT_TABLE, RT_COLLISION_POINTS, RT_COLLISION_RECORDS as usize * RT_COLLISION_RECORD_BYTES), (RT_TABLE, RT_COLLISION_PREVIOUS, RT_COLLISION_RECORDS as usize * 12)],
    patches: rt_collision_records,
    ..REPLACE_SPEC
};
const RT_IRRADIANCE: Spec = Spec {
    hash: 0xb58e_b3ca_6ee4_6427,
    name: "IrradianceCache_GatherVBuffer",
    patches: rt_irradiance_gather,
    records: &[(RT_TABLE, RT_PROBE_VIEWS, 512), (RT_TILE_TABLE, RT_PROBE_GRID_VIEW, 2048), (RT_TABLE, RT_PROBE_RADIANCE, 4096), (RT_TABLE, RT_PROBE_RAYS, 8192), (RT_TABLE, RT_PROBE_LANES, 4096)],
    ..REPLACE_SPEC
};
const RT_GATE_SPECS: [Spec; 30] = [
    RT_IRRADIANCE,
    Spec { hash: 0xa74a_0746_279f_960d, ..RT_IRRADIANCE },
    RT_MIXED,
    RT_SHARED,
    RT_VBUFFER,
    Spec { hash: 0x41d9_4341_5588_0e8a, ..RT_VBUFFER },
    Spec { hash: 0x6d7f_e774_5ab9_c6d8, ..RT_VBUFFER },
    RT_VBUFFER_TILES,
    Spec { hash: 0x381e_f164_94cc_782d, ..RT_VBUFFER_TILES },
    RT_SHADOW,
    Spec { hash: 0x2219_25bf_9ed4_e06e, ..RT_SHADOW },
    Spec { hash: 0x22f3_f0f7_4693_bff9, ..RT_SHADOW },
    Spec { hash: 0x534b_3645_dd34_4ab2, ..RT_SHADOW },
    Spec { hash: 0x693d_1d78_7d4a_22eb, ..RT_SHADOW },
    Spec { hash: 0x7ec1_22fc_9eed_f367, ..RT_SHADOW },
    Spec { hash: 0x8137_8347_8ebb_80e6, ..RT_SHADOW },
    Spec { hash: 0xa41f_0b55_3a07_e79d, ..RT_SHADOW },
    Spec { hash: 0xfb51_5ca9_5d69_4c18, ..RT_SHADOW },
    Spec { hash: 0xffd9_788b_a9fe_c033, ..RT_SHADOW },
    RT_DISTANT,
    Spec { hash: 0xa1b2_0bc4_7e3c_9597, ..RT_DISTANT },
    Spec { hash: 0xafee_a48b_bb99_13ad, ..RT_DISTANT },
    Spec { hash: 0xe8c9_6235_8d86_2e3f, ..RT_DISTANT },
    RT_DISTANT_LOD,
    RT_GATHER,
    Spec { hash: 0x645f_9200_02a6_a43f, ..RT_GATHER },
    Spec { hash: 0xbe1e_7049_f0bd_75d0, ..RT_GATHER },
    Spec { hash: 0xc446_97c4_f620_d86e, ..RT_GATHER },
    RT_PPR,
    RT_COLLISION,
];
const SPECS: [&Spec; 5] = [&SORT_RAY_TILES_SPEC, &WATER_TILES, &WATER_BOUNDS, &PROBES, &PROBES_TWIN];
pub(crate) const SPIRV_MAGIC: u32 = 0x0723_0203;
pub(crate) const OP_CAPABILITY: u32 = 17;
pub(crate) const CAP_RAY_QUERY: u32 = 4472;
pub(crate) const OP_EXECUTION_MODE: u32 = 16;
pub(crate) const EXEC_LOCAL_SIZE: u32 = 17;
pub(crate) const REPLACE_HEAP_VIEW: u32 = 606_783;
pub(crate) const REPLACE_TITLE_LIMIT: u32 = 606_782;
pub(crate) const REPLACE_HEAP_LIMIT: u32 = 999_999;

pub(crate) const SORTED_WORDS: usize = 200;
pub(crate) const LIST_BINDING: u32 = 6;

fn screen_probe_camera() -> Vec<Patch> {
    // The seed-1 axial ray hit the isolated (0,0,0) vertex on RADV only. Project the 13-bit pixels inside the triangle.
    let rows = [0.25f32, 0., 1., 0., 0.25, 1., 0., 0., 1.];
    let mut patches = vec![
        Patch { table: 1, entry: 3, at: 16, words: rows.map(f32::to_bits).to_vec() },
        Patch { table: 1, entry: 3, at: 76, words: vec![(1.0f32 / 8192.0).to_bits(); 2] },
        Patch { table: 1, entry: 12, at: 100, words: vec![0] },
    ];
    for group in 0..PROBES.groups[0] as usize {
        patches.push(Patch { table: 1, entry: 5, at: group * 12 + 4, words: vec![1.0f32.to_bits()] });
    }
    patches
}

pub(crate) const WATER_CAPACITY: usize = REPLACE_SPEC.groups[0] as usize * 32;
const WATER_RECORD_BYTES: usize = 16;

fn water_tile_lists_at(base: usize) -> Vec<Patch> {
    // Each class reserves a disjoint list via atomicAdd(args[class * 64 + base], 1) and c6 * class + old.
    let mut patches: Vec<_> = (0..3).map(|class| Patch { table: 1, entry: 1, at: class * 64 + base, words: vec![0] }).collect();
    patches.push(Patch { table: 1, entry: 3, at: 24, words: vec![WATER_CAPACITY as u32] });
    patches
}

fn water_tile_lists() -> Vec<Patch> {
    water_tile_lists_at(0)
}

fn water_bounds_lists() -> Vec<Patch> {
    water_tile_lists_at(32)
}

pub(crate) fn water_counter_base(hash: u64) -> Option<usize> {
    if hash == WATER_TILES.hash {
        Some(0)
    } else if hash == WATER_BOUNDS.hash {
        Some(32)
    } else {
        None
    }
}

pub(crate) fn water_regions(mut list: OutRegion) -> Result<Vec<OutRegion>, String> {
    let bytes = WATER_CAPACITY * WATER_RECORD_BYTES;
    if list.len < 3 * bytes {
        return Err(format!("{} cannot hold three water tile lists", list.name));
    }
    let mut out = Vec::new();
    for class in 0..3 {
        out.push(OutRegion { name: format!("{} class {class}", list.name), len: bytes, policy: Policy::Multiset(WATER_RECORD_BYTES), ..list.clone() });
        list.offset += bytes;
        list.len -= bytes;
    }
    if list.len != 0 {
        out.push(list);
    }
    Ok(out)
}

pub(crate) fn check_water_appends(base: usize, args: &[u8], class_slices: &[(&[u8], &[u8]); 3]) -> Result<(), String> {
    for (class, (got, init)) in class_slices.iter().enumerate() {
        let off = class * 64 + base;
        let count = args.get(off..off + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| format!("water args counter +{off:#x} truncated"))?;
        if count == 0 {
            continue;
        }
        if count as usize > WATER_CAPACITY {
            return Err(format!("water class {class} counter +{off:#x} overflowed capacity {WATER_CAPACITY}: {count}"));
        }
        let written_bytes = count as usize * WATER_RECORD_BYTES;
        if got.get(..written_bytes) == init.get(..written_bytes) {
            return Err(format!("water class {class} counter +{off:#x} appended {count} record(s) without writing its class slice"));
        }
    }
    Ok(())
}

fn sort_ray_tile_counts() -> Vec<Patch> {
    vec![Patch { table: 1, entry: 0, at: 0, words: vec![SORTED_WORDS as u32] }, Patch { table: 1, entry: 0, at: 32, words: vec![37] }]
}

/// The table the RT replacements' user dword 5 roots (pixel lists, gate images, viewport), and the one dword 4 roots (tile lists).
pub(crate) const RT_TABLE: u8 = 1;
pub(crate) const RT_TILE_TABLE: u8 = 0;
pub(crate) const RT_LIST_HEADERS: u32 = 2;
pub(crate) const RT_LIST_PIXELS: u32 = 3;
pub(crate) const RT_VBUFFER_TILE_LIST: u32 = 1;
pub(crate) const RT_SHADOW_SELECTOR: u32 = 14;
pub(crate) const RT_DISTANT_SELECTOR: u32 = 11;
pub(crate) const RT_TILE_BASES: u32 = 2;
pub(crate) const RT_TILES: u32 = 60;
pub(crate) const RT_VIEWPORT: (u32, usize) = (4, 68);
pub(crate) const RT_GATHER_BOUNDS: u32 = 8;
pub(crate) const RT_PPR_BOUNDS: u32 = 11;
pub(crate) const RT_COLLISION_COUNTS: u32 = 2;
/// Lanes a pixel-list header admits (`(header >> 27) - 1 >= lane`); the rest of the wave stays the inactive control.
pub(crate) const RT_LIST_LANES: u32 = 15;
const RT_TILE_COUNT: u32 = 64;
const RT_COLLISION_RECORDS: u32 = 128;
pub(crate) const RT_EXTENT: u32 = 16;
/// Sixteen 16-byte texel-view elements: one 256-byte undeclared region.
pub(crate) const RT_ELEMS: usize = 16;
/// IrradianceCache_GatherVBuffer's views (b58eb3ca `slot_<dword>_<byte>`, byte / 32): the probe records, the per-view origin and range block, the cell flags and the grid extents (table 0); its stores.
pub(crate) const RT_PROBE_RECORDS: u32 = 0;
pub(crate) const RT_PROBE_VIEWS: u32 = 17;
pub(crate) const RT_PROBE_FLAGS: u32 = 2;
pub(crate) const RT_PROBE_GRID_VIEW: u32 = 20;
pub(crate) const RT_PROBE_RADIANCE: u32 = 7;
pub(crate) const RT_PROBE_RAYS: u32 = 10;
pub(crate) const RT_PROBE_LANES: u32 = 14;
pub(crate) const RT_PROBE_ROWS: u32 = 13;
pub(crate) const RT_PROBE_IMAGE: u32 = 15;
/// Byte offsets: the grid's two extents in table 0's entry 20, the origin (view 0, `(0 + 25) << 4`) and the range pair in entry 17.
pub(crate) const RT_PROBE_GRID_AT: usize = 1420;
pub(crate) const RT_PROBE_ORIGIN_AT: usize = 400;
pub(crate) const RT_PROBE_RANGE_AT: usize = 64;
pub(crate) const RT_PROBE_GRID: u32 = 8;
/// Bit 29 of a cell's flag word: the trace range is the view's, not the distance texture's.
pub(crate) const RT_PROBE_RANGE_FLAG: u32 = 1 << 29;
/// Rays one probe runs: two 32-lane waves of the 8x8 pattern (`_142` of b58eb3ca).
pub(crate) const RT_PROBE_LANE_COUNT: usize = 64;
pub(crate) const RT_MIXED_GATE: TexelPatch = TexelPatch { binding: 0, table: RT_TABLE, entry: 6, texel: rt_gate_texel };
/// The table 1 entries RaytraceVBuffer reads its camera rows (+16..+48 the view vector's terms, +76/+80 the pixel scales), its sampled depth and its gate image (binding 1) from.
pub(crate) struct RtVBufferLayout {
    pub(crate) camera: u32,
    pub(crate) depth: u32,
    pub(crate) gate: u32,
}
const RT_VBUFFER_PIXEL_LAYOUT: RtVBufferLayout = RtVBufferLayout { camera: 6, depth: 10, gate: 20 };
const RT_VBUFFER_TILE_LAYOUT: RtVBufferLayout = RtVBufferLayout { camera: 5, depth: 9, gate: 19 };
pub(crate) fn rt_vbuffer_layout(name: &str) -> RtVBufferLayout {
    match name {
        "RaytraceVBuffer" => RT_VBUFFER_PIXEL_LAYOUT,
        "RaytraceVBuffer tiles" => RT_VBUFFER_TILE_LAYOUT,
        _ => panic!("{name} is no RaytraceVBuffer family"),
    }
}
const RT_VBUFFER_GATE: TexelPatch = TexelPatch { binding: 1, table: RT_TABLE, entry: RT_VBUFFER_PIXEL_LAYOUT.gate, texel: rt_vbuffer_gate_texel };
const RT_VBUFFER_TILE_GATE: TexelPatch = TexelPatch { binding: 1, table: RT_TABLE, entry: RT_VBUFFER_TILE_LAYOUT.gate, texel: rt_vbuffer_gate_texel };
const RT_VBUFFER_DEPTH: TexelPatch = TexelPatch { binding: 0, table: RT_TABLE, entry: RT_VBUFFER_PIXEL_LAYOUT.depth, texel: rt_shadow_depth };
const RT_VBUFFER_TILE_DEPTH: TexelPatch = TexelPatch { binding: 0, table: RT_TABLE, entry: RT_VBUFFER_TILE_LAYOUT.depth, texel: rt_shadow_depth };
/// The view vector the camera rows give RaytraceVBuffer at every pixel (x and y alike) and the octahedral normal bits (x = y = 2048 of 4095: N ~ +z): with depth 1 the origin is (0.5, 0.5, 2) above the BLAS triangle, the reflected ray (0.5, 0.5, -2) / |.| crosses its interior at about (1, 1, 0).
const RT_VBUFFER_VIEW: [f32; 3] = [0.5, 0.5, 2.0];
const RT_VBUFFER_NORMAL: u32 = 2048 | (2048 << 12);
/// The root-constant slot of user dwords 6-9 (`_79.z`, `_79.w`, `_117.x`, `_117.y` of 0873f80d / 51ada146; `_99` of caf96a32).
pub(crate) const RT_ROOT_CONSTANTS: u8 = 2;
/// Table 0 entry 129 (`_113 + 4128` / `_202 + 4128`): by the selector in user dword 6, two scale words at +0/+48, +16/+64 or +32/+80; unequal, the pixel is jittered by a hash of `uint(round(a * b))` of further words, a float-to-uint conversion SPIR-V leaves undefined out of range, so RTX and RADV jitter apart.
pub(crate) const RT_VIEW_SCALES: u32 = 129;
const RT_VIEW_SCALE_WORDS: usize = 24;
/// RaytraceShadows (0873f80d / 51ada146) user dwords 6-9: the view-scale selector, the reprojection switch (non-zero: the frustum test alone), t max (as an integer) and s9 (non-zero: site 1, no culling, then site 2).
const RT_SHADOW_CONSTANTS: &[(u8, u32, &[u32])] = &[(RT_ROOT_CONSTANTS, 0, &[0]), (RT_ROOT_CONSTANTS, 1, &[1]), (RT_ROOT_CONSTANTS, 2, &[RT_SHADOW_TMAX]), (RT_ROOT_CONSTANTS, 3, &[1])];
const RT_SHADOW_TMAX: u32 = 8;
/// The negated light direction (`-(cb +0x110)`, table 1 entry 0), the camera rows (entry 5: +16..+48 the view vector's terms, +76/+80 the pixel scales), the depth image (entry 7), the per-pixel records whose low half is the normal offset h (entry 8) and the frustum rows (entry 9 +592..+655).
pub(crate) const RT_SHADOW_LIGHT: (u32, usize) = (0, 272);
pub(crate) const RT_SHADOW_CAMERA: u32 = 5;
pub(crate) const RT_SHADOW_RECORDS: u32 = 8;
/// Records the listed pixels index: element `3 * x` of the 16-byte view for x < 16 (`_772 = uint(3 * (x + scale * y))`, y = 0).
const RT_SHADOW_RECORD_ELEMS: usize = 3 * RT_EXTENT as usize;
pub(crate) const RT_SHADOW_FRUSTUM: (u32, usize) = (9, 592);
/// The view vector V the camera rows give at every pixel (`(-M16 + M20 + M24, -M28 + M32 + M36, -M40 + M44 + M48)` with M76 = M80 = 0) and the depth: origin `depth * V` = (1, 1, 2) above the BLAS triangle's interior, the light straight down, the hit at t = 2 < t max.
const RT_SHADOW_VIEW: [f32; 3] = [1.0, 1.0, 2.0];
const RT_SHADOW_DEPTH: f32 = 1.0;
pub(crate) const RT_SHADOW_DEPTH_TEXELS: TexelPatch = TexelPatch { binding: 0, table: RT_TABLE, entry: 7, texel: rt_shadow_depth };
/// CollisionRaytraced (caf96a32): the 96-byte point records (table 1 +0x140), the previous positions (+0x20), the record base (+0xA0, word `_99 * 12 + 8`), the per-type parameters (+0xC0, stride 1420) and the constant rows (+0x180, row 13 the cell origin).
pub(crate) const RT_COLLISION_POINTS: u32 = 10;
pub(crate) const RT_COLLISION_PREVIOUS: u32 = 1;
pub(crate) const RT_COLLISION_BASES: u32 = 5;
pub(crate) const RT_COLLISION_PARAMS: u32 = 6;
pub(crate) const RT_COLLISION_CELL: (u32, usize) = (12, 13 * 16);
pub(crate) const RT_COLLISION_RECORD_BYTES: usize = 96;
/// Parameter-block bytes: the probability threshold (+896, 1.0: every point simulates), the age gate (+892, 0.0 <= age / life), the trace margin and its scale (+880, +876), the flags (+900: bit 1 asks instance mask 0x80, bit 4 rewrites the alpha byte at record +52) and the neighbour count (+1252, 0: no neighbour loop).
const RT_COLLISION_PARAM_WORDS: [(usize, u32); 6] = [(876, 0), (880, 0), (892, 0), (896, 0x3f80_0000), (900, 0x12), (1252, 0)];
/// Every point's start (the previous position) and end: a 2-unit drop at (10, 10), clear of the BLAS triangle's [0, 4]^2 footprint and above its plane, so the ray misses on any GPU and the record keeps its values but the alpha byte.
const RT_COLLISION_FROM: [f32; 3] = [10.0, 10.0, 4.0];
const RT_COLLISION_TO: [f32; 3] = [10.0, 10.0, 2.0];
/// The alpha byte the flag-bit-4 path writes to record +52's top byte for a point whose flags lack bit 2: round(127.0).
pub(crate) const RT_COLLISION_ALPHA: u32 = 127;

/// A classification texel the gates take on even (x + y): not ~0, bit 31 and bit 27 set, bit 29 clear; odd pixels clear bit 31 and fail every gate.
fn rt_gate_texel(x: u32, y: u32, filled: u32) -> u32 {
    if (x + y) % 2 == 0 { 0x8800_0000 | (filled & 0x00ff_ffff) } else { filled & !0x8000_0000 }
}

/// RaytraceVBuffer's gate texel on even (x + y): the gate flags of [`rt_gate_texel`] over a fixed normal, so no pixel reflects a random normal; odd pixels clear bit 31.
fn rt_vbuffer_gate_texel(x: u32, y: u32, filled: u32) -> u32 {
    if (x + y) % 2 == 0 { 0x8800_0000 | RT_VBUFFER_NORMAL } else { filled & !0x8000_0000 }
}

/// Every dword of element `i` of a 16-byte-element view set to `word(i)`, so a 4-byte view of the same region reads the same values.
fn rt_elements(table: u8, entry: u32, word: impl Fn(usize) -> u32) -> Patch {
    Patch { table, entry, at: 0, words: (0..RT_ELEMS * 4).map(|w| word(w / 4)).collect() }
}

fn rt_pixel(i: usize) -> u32 {
    (i as u32 % RT_EXTENT) | ((i as u32 / RT_EXTENT % RT_EXTENT) << 16)
}

fn rt_pixel_lists() -> Vec<Patch> {
    vec![rt_elements(RT_TABLE, RT_LIST_HEADERS, |_| RT_LIST_LANES << 27), rt_elements(RT_TABLE, RT_LIST_PIXELS, rt_pixel)]
}

/// Equal view-scale words under every selector, so each lane traces its own pixel and no undefined float-to-uint jitter runs.
fn rt_unjittered() -> Patch {
    Patch { table: RT_TILE_TABLE, entry: RT_VIEW_SCALES, at: 0, words: vec![1.0f32.to_bits(); RT_VIEW_SCALE_WORDS] }
}

fn rt_vbuffer_pixels() -> Vec<Patch> {
    let mut p = rt_pixel_lists();
    p.push(rt_unjittered());
    p.extend(rt_camera_rows(RT_VBUFFER_PIXEL_LAYOUT.camera, RT_VBUFFER_VIEW));
    p
}

fn rt_vbuffer_tiles() -> Vec<Patch> {
    let mut p = vec![rt_elements(RT_TABLE, RT_VBUFFER_TILE_LIST, |_| 0), rt_unjittered()];
    p.extend(rt_camera_rows(RT_VBUFFER_TILE_LAYOUT.camera, RT_VBUFFER_VIEW));
    p
}

fn rt_shadow_depth(_: u32, _: u32, _: u32) -> u32 {
    RT_SHADOW_DEPTH.to_bits()
}

/// The camera rows that give the view vector `v` at every pixel: the pixel scales (+76, +80) 0, so each component is its third term.
fn rt_camera_rows(entry: u32, v: [f32; 3]) -> [Patch; 2] {
    let rows = [0.0, 0.0, v[0], 0.0, 0.0, v[1], 0.0, 0.0, v[2]];
    [Patch { table: RT_TABLE, entry, at: 16, words: rows.map(f32::to_bits).to_vec() }, Patch { table: RT_TABLE, entry, at: 76, words: vec![0; 2] }]
}

/// The listed pixels' shadow rays, clean on every GPU: origin `depth * view` with no normal offset (record h = 0, so t min 0), the light straight down, the frustum test off (its w rows 0).
fn rt_shadow_rays() -> Vec<Patch> {
    let mut p = rt_pixel_lists();
    p.push(rt_unjittered());
    p.extend(rt_camera_rows(RT_SHADOW_CAMERA, RT_SHADOW_VIEW));
    p.push(Patch { table: RT_TABLE, entry: RT_SHADOW_LIGHT.0, at: RT_SHADOW_LIGHT.1, words: [0.0f32, 0.0, 1.0].map(f32::to_bits).to_vec() });
    p.push(Patch { table: RT_TABLE, entry: RT_SHADOW_RECORDS, at: 0, words: vec![0; RT_SHADOW_RECORD_ELEMS * 4] });
    p.push(Patch { table: RT_TABLE, entry: RT_SHADOW_FRUSTUM.0, at: RT_SHADOW_FRUSTUM.1, words: vec![0; 16] });
    p
}

fn rt_viewport() -> Vec<Patch> {
    let words = [RT_EXTENT as f32, RT_EXTENT as f32, 0.5 / RT_EXTENT as f32, 0.5 / RT_EXTENT as f32];
    vec![Patch { table: RT_TABLE, entry: RT_VIEWPORT.0, at: RT_VIEWPORT.1, words: words.map(f32::to_bits).to_vec() }]
}

fn rt_tiles(selector: u32) -> Vec<Patch> {
    let mut p = rt_viewport();
    p.push(Patch { table: RT_TABLE, entry: selector, at: 0, words: vec![0] });
    p.push(Patch { table: RT_TABLE, entry: RT_TILE_BASES, at: 0, words: vec![0, RT_TILE_COUNT] });
    p.push(rt_elements(RT_TILE_TABLE, RT_TILES, |_| 0));
    p
}

fn rt_shadow_tiles() -> Vec<Patch> {
    rt_tiles(RT_SHADOW_SELECTOR)
}

fn rt_distant_tiles() -> Vec<Patch> {
    rt_tiles(RT_DISTANT_SELECTOR)
}

fn rt_bounds(entry: u32) -> Vec<Patch> {
    vec![Patch { table: RT_TABLE, entry, at: 0, words: vec![(RT_EXTENT as f32).to_bits(); 2] }]
}

fn rt_gather_bounds() -> Vec<Patch> {
    rt_bounds(RT_GATHER_BOUNDS)
}

fn rt_ppr_bounds() -> Vec<Patch> {
    rt_bounds(RT_PPR_BOUNDS)
}

/// One point record (byte offsets): end position +0, velocity +12, +24, +36..+47 zero, life fraction +48 (non-zero: the point is live), alpha word +52 (0, so the rewrite of its top byte shows), lifetime +64 and age +68 (age / life = 0.5), flags +76 (bits 2, 3 clear).
fn rt_collision_record() -> [u32; RT_COLLISION_RECORD_BYTES / 4] {
    let mut r = [0u32; RT_COLLISION_RECORD_BYTES / 4];
    r[..3].copy_from_slice(&RT_COLLISION_TO.map(f32::to_bits));
    r[12] = 1.0f32.to_bits();
    r[16] = 1.0f32.to_bits();
    r[17] = 0.5f32.to_bits();
    r
}

/// Every lane a live point of its own (record base 0, the count admits all of them), the per-type parameters that let it simulate and trace, and a cell origin of 0.
fn rt_collision_records() -> Vec<Patch> {
    let n = RT_COLLISION_RECORDS as usize;
    let mut p = vec![
        rt_elements(RT_TABLE, RT_COLLISION_COUNTS, |_| RT_COLLISION_RECORDS),
        Patch { table: RT_TABLE, entry: RT_COLLISION_BASES, at: 8, words: vec![0] },
        Patch { table: RT_TABLE, entry: RT_COLLISION_POINTS, at: 0, words: (0..n).flat_map(|_| rt_collision_record()).collect() },
        Patch { table: RT_TABLE, entry: RT_COLLISION_PREVIOUS, at: 0, words: (0..n).flat_map(|_| RT_COLLISION_FROM.map(f32::to_bits)).collect() },
        Patch { table: RT_TABLE, entry: RT_COLLISION_CELL.0, at: RT_COLLISION_CELL.1, words: vec![0; 4] },
    ];
    p.extend(RT_COLLISION_PARAM_WORDS.iter().map(|&(at, w)| Patch { table: RT_TABLE, entry: RT_COLLISION_PARAMS, at, words: vec![w] }));
    p
}

/// Every probe record is cell 0 of view 0 and output row 0; its cell and the grid origin decode to (0, 0, 0), inside the grid, whose flag word asks for the light range (bit 29) and not the distance texture.
fn rt_irradiance_gather() -> Vec<Patch> {
    let range = 20.0f32.to_bits();
    vec![
        rt_elements(RT_TABLE, RT_PROBE_RECORDS, |_| 0),
        Patch { table: RT_TILE_TABLE, entry: RT_PROBE_GRID_VIEW, at: RT_PROBE_GRID_AT, words: vec![RT_PROBE_GRID; 2] },
        Patch { table: RT_TABLE, entry: RT_PROBE_VIEWS, at: RT_PROBE_ORIGIN_AT, words: vec![0; 3] },
        Patch { table: RT_TABLE, entry: RT_PROBE_VIEWS, at: RT_PROBE_RANGE_AT, words: vec![range; 2] },
        rt_elements(RT_TILE_TABLE, RT_PROBE_FLAGS, |_| RT_PROBE_RANGE_FLAG),
    ]
}

pub fn spec_for(hash: u64) -> &'static Spec {
    SPECS.iter().copied().chain(RT_GATE_SPECS.iter()).find(|s| s.hash == hash).unwrap_or(&REPLACE_SPEC)
}

pub fn replace_dir() -> PathBuf {
    std::env::var_os("VSV_ORACLE_REPLACE_DIR").map_or_else(|| PathBuf::from(DEFAULT_REPLACE_DIR), PathBuf::from)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplacementFile {
    pub hash: u64,
    pub stage: String,
    pub path: PathBuf,
}

pub fn list_replacements(dir: &Path) -> Result<Vec<ReplacementFile>, String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let path = e.map_err(|e| e.to_string())?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some((hash, stage)) = name.strip_suffix(".spv").and_then(|s| s.split_once('.')) else { continue };
        if hash.len() != 16 {
            continue;
        }
        let Ok(hash) = u64::from_str_radix(hash, 16) else { continue };
        out.push(ReplacementFile { hash, stage: stage.to_string(), path: path.clone() });
    }
    out.sort_by_key(|r| (r.hash, r.stage.clone()));
    Ok(out)
}

pub fn parse_only(raw: &str) -> Result<BTreeSet<u64>, String> {
    raw.split(',').map(|h| u64::from_str_radix(h.trim(), 16).map_err(|e| format!("VSV_ORACLE_REPLACE_ONLY entry {h:?}: {e}"))).collect()
}

pub fn spirv_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(format!("invalid SPIR-V byte length {}", bytes.len()));
    }
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
    if words[0] != SPIRV_MAGIC {
        return Err(format!("invalid SPIR-V magic {:#010x}", words[0]));
    }
    Ok(words)
}

pub fn has_capability(words: &[u32], cap: u32) -> Result<bool, String> {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return Err(format!("malformed SPIR-V instruction at word {i} (word count {wc})"));
        }
        if words[i] & 0xffff == OP_CAPABILITY && words.get(i + 1) == Some(&cap) {
            return Ok(true);
        }
        i += wc;
    }
    Ok(false)
}

pub fn patch_heap_constants(words: &[u32], heap_view: u32, title_limit: u32, heap_limit: u32) -> Vec<u32> {
    let mut out = words.to_vec();
    let mut u32_types = Vec::new();
    let mut i = 5;
    while i < out.len() {
        let wc = (out[i] >> 16) as usize;
        if wc == 0 || i + wc > out.len() {
            break;
        }
        let op = out[i] & 0xffff;
        if op == OP_TYPE_INT && wc == 4 && out[i + 2] == 32 && out[i + 3] == 0 {
            u32_types.push(out[i + 1]);
        } else if op == OP_CONSTANT && wc == 4 && u32_types.contains(&out[i + 1]) {
            out[i + 3] = match out[i + 3] {
                REPLACE_HEAP_VIEW => heap_view,
                REPLACE_TITLE_LIMIT => title_limit,
                REPLACE_HEAP_LIMIT => heap_limit,
                v => v,
            };
        }
        i += wc;
    }
    out
}

/// The layer's own `.interface` grammar and user-data binding, compiled here from the same file.
#[path = "../../../vesuvite-gpu/src/shader_replace/interface_decl.rs"]
pub(crate) mod interface_decl;
pub(crate) use interface_decl::Interface;
use interface_decl::{bind_user_data, read_interface, user_data_reads};

fn static_sampler_from_decl(words: [u32; 4], compare: bool) -> StaticSampler {
    let mut s = StaticSampler::from_words(words);
    if compare {
        s.filter |= 0x80;
    }
    s
}

fn blank_cs_module(code: Vec<u32>, user_data: Vec<UserData>, root_bindings: Vec<RootBinding>, static_samplers: Vec<StaticSampler>) -> SpirvShader {
    let workgroup_size = local_size(&code);
    SpirvShader {
        stage: HwStage::Cs,
        spirv: code,
        entry_point: "main",
        workgroup_size,
        required_subgroup_size: None,
        mesh_info: None,
        capabilities: vesuvite_shader::emit_spirv::SpirvCapabilities::default(),
        user_data,
        samplers: Vec::new(),
        static_samplers,
        root_bindings,
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        input_semantics: Vec::new(),
        output_semantics: Vec::new(),
        prim_output_semantics: Vec::new(),
        push_plan: None,
    }
}

pub(crate) fn build_standalone_module(native: &NativeProgram, decl: &Interface, code: Vec<u32>, reads: &BTreeSet<u32>) -> Result<SpirvShader, String> {
    build_standalone_module_opt(native, Some(decl), code, reads)
}

#[allow(dead_code)]
pub(crate) fn build_standalone_module_opt(native: &NativeProgram, decl: Option<&Interface>, code: Vec<u32>, reads: &BTreeSet<u32>) -> Result<SpirvShader, String> {
    if native.is_spilled() {
        return Err("standalone replacement has a spilled user-data table".into());
    }
    let mut user_data = Vec::new();
    let mut root_bindings = Vec::new();
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !user_data.iter().any(|u: &UserData| u.index == index) {
                        user_data.push(UserData { index, slot: p.slot, root: p.root, dword });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> = native.resources().filter(|u| u.slot == p.slot && u.root == p.root).map(|u| u.kind).collect();
                let kind = match kinds.first() {
                    Some(ResourceType::Cbv) => RootDescKind::Cbv,
                    Some(ResourceType::Srv) => RootDescKind::Srv,
                    Some(ResourceType::Uav) => RootDescKind::Uav,
                    _ => return Err(format!("root descriptor parameter {} has kinds {kinds:?}", p.slot)),
                };
                let rb = RootBinding { kind, slot: p.slot };
                if !root_bindings.contains(&rb) {
                    root_bindings.push(rb);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return Err(format!("standalone layout parameter of kind {n}")),
        }
    }
    let user_data = bind_user_data(&user_data, decl, reads)?;
    let static_samplers: Vec<StaticSampler> = decl.map(|d| d.samplers.iter().map(|&(w, cmp)| static_sampler_from_decl(w, cmp)).collect()).unwrap_or_default();
    Ok(blank_cs_module(code, user_data, root_bindings, static_samplers))
}

/// The replacement in the translation's interface, bound as the layer binds it (`shader_replace::apply`).
pub(crate) fn replaced_module(translation: &SpirvShader, code: Vec<u32>, decl: Option<&Interface>, reads: &BTreeSet<u32>) -> Result<SpirvShader, String> {
    let mut s = translation.clone();
    s.user_data = bind_user_data(&translation.user_data, decl, reads)?;
    s.spirv = code;
    s.required_subgroup_size = None;
    s.lds_meetings = [0; 2];
    s.half_views.clear();
    s.half_accesses = 0;
    if let Some(d) = decl
        && !d.samplers.is_empty()
        && s.static_samplers.len() < d.samplers.len()
    {
        for &(w, cmp) in &d.samplers[s.static_samplers.len()..] {
            s.static_samplers.push(static_sampler_from_decl(w, cmp));
        }
    }
    Ok(s)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RtCategory {
    NonRtCompute,
    RtHostVsNative,
    RtBvhCrossGpu,
    RtStandaloneCrossGpu,
    NonComputeStage,
}

impl RtCategory {
    pub fn is_rt(self) -> bool {
        matches!(self, RtCategory::RtHostVsNative | RtCategory::RtBvhCrossGpu | RtCategory::RtStandaloneCrossGpu)
    }

    pub fn is_cross_gpu(self) -> bool {
        matches!(self, RtCategory::RtBvhCrossGpu | RtCategory::RtStandaloneCrossGpu)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpectedRtCohort {
    pub host_vs_native: usize,
    pub bvh_cross_gpu: usize,
    pub standalone_cross_gpu: usize,
}

impl ExpectedRtCohort {
    pub const fn total(self) -> usize {
        self.host_vs_native + self.bvh_cross_gpu + self.standalone_cross_gpu
    }
}

/// V2 translates no RT shader host-bound (none declares binding 5), so all 59 non-standalone RT shaders take the BVH path.
pub const EXPECTED_RT_COHORT: ExpectedRtCohort = ExpectedRtCohort {
    host_vs_native: 0,
    bvh_cross_gpu: 59,
    standalone_cross_gpu: 5,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SkipReason {
    NonComputeStage,
    GpuLacksRayQuery,
    NotInCorpus,
    NonRtFixtureIncompatible,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NonComparableReason {
    Untouched,
    LoopCap,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderOutcome {
    Compared,
    ExecutedNotCompared(NonComparableReason),
    Skipped(SkipReason),
    Failed { executed: bool, reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderRecord {
    pub name: String,
    pub category: RtCategory,
    pub f117_cap: bool,
    pub outcome: ShaderOutcome,
    /// The origin of every program the row dispatched: console translations, then the imported replacement.
    pub origins: Vec<Origin>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuLedger {
    pub gpu_name: String,
    pub has_ray_query: bool,
    pub applicable: bool,
    pub expected_rt_cohort: Option<ExpectedRtCohort>,
    pub records: Vec<ShaderRecord>,
}

impl GpuLedger {
    pub fn new(gpu_name: impl Into<String>, has_ray_query: bool, applicable: bool, expected_rt_cohort: Option<ExpectedRtCohort>) -> Self {
        Self {
            gpu_name: gpu_name.into(),
            has_ray_query,
            applicable,
            expected_rt_cohort,
            records: Vec::new(),
        }
    }

    pub fn record(&mut self, name: impl Into<String>, category: RtCategory, f117_cap: bool, outcome: ShaderOutcome) -> &mut ShaderRecord {
        self.records.push(ShaderRecord { name: name.into(), category, f117_cap, outcome, origins: Vec::new() });
        self.records.last_mut().expect("just pushed")
    }

    pub fn origin_counts(&self) -> BTreeMap<String, usize> {
        let mut out = BTreeMap::new();
        for o in self.records.iter().flat_map(|r| &r.origins) {
            *out.entry(format!("{o:?}")).or_default() += 1;
        }
        out
    }

    pub fn expected(&self) -> usize {
        self.records.len()
    }

    pub fn executed(&self) -> usize {
        self.records
            .iter()
            .filter(|r| matches!(r.outcome, ShaderOutcome::Compared | ShaderOutcome::ExecutedNotCompared(_) | ShaderOutcome::Failed { executed: true, .. }))
            .count()
    }

    pub fn compared(&self) -> usize {
        self.records.iter().filter(|r| matches!(r.outcome, ShaderOutcome::Compared)).count()
    }

    pub fn skipped(&self) -> usize {
        self.records.iter().filter(|r| matches!(r.outcome, ShaderOutcome::Skipped(_))).count()
    }

    pub fn failed(&self) -> usize {
        self.records.iter().filter(|r| matches!(r.outcome, ShaderOutcome::Failed { .. })).count()
    }

    pub fn rt_expected(&self) -> usize {
        self.records.iter().filter(|r| r.category.is_rt()).count()
    }

    pub fn rt_category_expected(&self, cat: RtCategory) -> usize {
        self.records.iter().filter(|r| r.category == cat).count()
    }

    pub fn rt_category_executed(&self, cat: RtCategory) -> usize {
        self.records
            .iter()
            .filter(|r| r.category == cat && matches!(r.outcome, ShaderOutcome::Compared | ShaderOutcome::ExecutedNotCompared(_) | ShaderOutcome::Failed { executed: true, .. }))
            .count()
    }

    pub fn rt_compared(&self) -> usize {
        self.records.iter().filter(|r| r.category.is_rt() && matches!(r.outcome, ShaderOutcome::Compared)).count()
    }

    pub fn rt_category_compared(&self, cat: RtCategory) -> usize {
        self.records.iter().filter(|r| r.category == cat && matches!(r.outcome, ShaderOutcome::Compared)).count()
    }

    pub fn rt_executed_not_compared(&self) -> Vec<String> {
        self.records
            .iter()
            .filter_map(|r| match r.outcome {
                ShaderOutcome::ExecutedNotCompared(why) if r.category.is_rt() => Some(format!("{} ({why:?})", r.name)),
                _ => None,
            })
            .collect()
    }

    pub fn rt_skipped(&self) -> usize {
        self.records.iter().filter(|r| r.category.is_rt() && matches!(r.outcome, ShaderOutcome::Skipped(_))).count()
    }

    pub fn skip_reasons(&self) -> BTreeMap<SkipReason, usize> {
        let mut out = BTreeMap::new();
        for r in &self.records {
            if let ShaderOutcome::Skipped(reason) = r.outcome {
                *out.entry(reason).or_default() += 1;
            }
        }
        out
    }

    pub fn f113_failures(&self) -> Vec<String> {
        self.records
            .iter()
            .filter_map(|r| match &r.outcome {
                ShaderOutcome::Failed { reason, .. } if reason.contains("F113") => Some(format!("{}: {reason}", r.name)),
                _ => None,
            })
            .collect()
    }

    pub fn f117_failures(&self) -> Vec<String> {
        self.records
            .iter()
            .filter_map(|r| match &r.outcome {
                ShaderOutcome::Failed { reason, .. } if reason.contains("F117") => Some(format!("{}: {reason}", r.name)),
                _ => None,
            })
            .collect()
    }

    pub fn f117_declared(&self) -> usize {
        self.records.iter().filter(|r| r.f117_cap).count()
    }

    pub fn unexpected_skips(&self) -> Vec<String> {
        self.records
            .iter()
            .filter_map(|r| match r.outcome {
                ShaderOutcome::Skipped(reason) if r.category.is_rt() && (self.has_ray_query || reason != SkipReason::GpuLacksRayQuery) => {
                    Some(format!("{}: forbidden RT skip ({reason:?}) on {}", r.name, self.gpu_name))
                }
                _ => None,
            })
            .collect()
    }

    pub fn validate(&self) -> Vec<String> {
        let mut errs = Vec::new();
        let expected = self.expected();
        let executed = self.executed();
        let compared = self.compared();
        let skipped = self.skipped();
        let failed = self.failed();
        let skip_reasons = self.skip_reasons();
        let unexpected_skips = self.unexpected_skips();
        let rt_expected = self.rt_expected();
        let rt_host_exp = self.rt_category_expected(RtCategory::RtHostVsNative);
        let rt_bvh_exp = self.rt_category_expected(RtCategory::RtBvhCrossGpu);
        let rt_sa_exp = self.rt_category_expected(RtCategory::RtStandaloneCrossGpu);
        let rt_host_exec = self.rt_category_executed(RtCategory::RtHostVsNative);
        let rt_bvh_exec = self.rt_category_executed(RtCategory::RtBvhCrossGpu);
        let rt_sa_exec = self.rt_category_executed(RtCategory::RtStandaloneCrossGpu);
        let rt_skipped = self.rt_skipped();
        if let Some(cohort) = self.expected_rt_cohort {
            if rt_expected != cohort.total()
                || rt_host_exp != cohort.host_vs_native
                || rt_bvh_exp != cohort.bvh_cross_gpu
                || rt_sa_exp != cohort.standalone_cross_gpu
            {
                errs.push(format!(
                    "ledger [{}]: RT cohort mismatch: observed total={rt_expected} (host={rt_host_exp}, bvh={rt_bvh_exp}, standalone={rt_sa_exp}), expected total={} (host={}, bvh={}, standalone={})",
                    self.gpu_name,
                    cohort.total(),
                    cohort.host_vs_native,
                    cohort.bvh_cross_gpu,
                    cohort.standalone_cross_gpu,
                ));
            }
            let rt_not_compared = self.rt_executed_not_compared();
            if !rt_not_compared.is_empty() {
                errs.push(format!(
                    "ledger [{}]: full-mode RT cohort has {} executed-not-compared shader(s): {}",
                    self.gpu_name,
                    rt_not_compared.len(),
                    rt_not_compared.join(", "),
                ));
            }
            if self.has_ray_query {
                let rt_cmp = self.rt_compared();
                let rt_host_cmp = self.rt_category_compared(RtCategory::RtHostVsNative);
                let rt_bvh_cmp = self.rt_category_compared(RtCategory::RtBvhCrossGpu);
                let rt_sa_cmp = self.rt_category_compared(RtCategory::RtStandaloneCrossGpu);
                if rt_cmp != cohort.total()
                    || rt_host_cmp != cohort.host_vs_native
                    || rt_bvh_cmp != cohort.bvh_cross_gpu
                    || rt_sa_cmp != cohort.standalone_cross_gpu
                {
                    errs.push(format!(
                        "ledger [{}]: full-mode RT cohort comparison incomplete: compared total={rt_cmp} (host={rt_host_cmp}, bvh={rt_bvh_cmp}, standalone={rt_sa_cmp}), expected total={} (host={}, bvh={}, standalone={})",
                        self.gpu_name,
                        cohort.total(),
                        cohort.host_vs_native,
                        cohort.bvh_cross_gpu,
                        cohort.standalone_cross_gpu,
                    ));
                }
            }
        }
        if expected == 0 {
            errs.push(format!("ledger [{}]: expected == 0", self.gpu_name));
        }
        let non_cap_expected = expected.saturating_sub(skip_reasons.get(&SkipReason::GpuLacksRayQuery).copied().unwrap_or(0));
        if self.applicable && non_cap_expected > 0 && executed == 0 {
            errs.push(format!("ledger [{}]: executed == 0 on applicable GPU (expected={expected}, skipped={skipped})", self.gpu_name));
        }
        if self.applicable && non_cap_expected > 0 && compared == 0 {
            errs.push(format!("ledger [{}]: compared == 0 on applicable GPU (expected={expected}, executed={executed})", self.gpu_name));
        }
        if executed + skipped != expected {
            errs.push(format!("ledger [{}]: executed ({executed}) + skipped ({skipped}) != expected ({expected}) (failed={failed})", self.gpu_name));
        }
        if !unexpected_skips.is_empty() {
            errs.push(format!("ledger [{}]: {} unexpected skip(s): {}", self.gpu_name, unexpected_skips.len(), unexpected_skips.join("; ")));
        }
        if self.has_ray_query && (rt_skipped > 0 || skip_reasons.contains_key(&SkipReason::GpuLacksRayQuery)) {
            errs.push(format!("ledger [{}]: RT-capable GPU skipped {rt_skipped} RT shader(s)", self.gpu_name));
        }
        let rt_done = rt_host_exec + rt_bvh_exec + rt_sa_exec + rt_skipped;
        if rt_done != rt_expected {
            errs.push(format!(
                "ledger [{}]: RT breakdown sum (host_vs_native={rt_host_exec} + bvh_cross_gpu={rt_bvh_exec} + standalone_cross_gpu={rt_sa_exec} + rt_skipped={rt_skipped}) != rt_expected ({rt_expected})",
                self.gpu_name,
            ));
        }
        if failed > 0 {
            errs.push(format!("ledger [{}]: {failed} failure(s) (f113={}, f117={})", self.gpu_name, self.f113_failures().len(), self.f117_failures().len()));
        }
        errs
    }

    pub fn format_line(&self) -> String {
        let mode = if self.expected_rt_cohort.is_some() { "full" } else { "subset" };
        format!(
            "replace_diff ledger [{}, mode={mode}, rt={}]: expected={} executed={} compared={} skipped={} failed={} | rt_expected={} (rt_host_vs_native={} rt_bvh_cross_gpu={} rt_standalone_cross_gpu={} rt_skipped={} rt_compared={}) | skips={:?} | f113={} f117_failed={} f117_declared={} | origins={:?}",
            self.gpu_name,
            self.has_ray_query,
            self.expected(),
            self.executed(),
            self.compared(),
            self.skipped(),
            self.failed(),
            self.rt_expected(),
            self.rt_category_executed(RtCategory::RtHostVsNative),
            self.rt_category_executed(RtCategory::RtBvhCrossGpu),
            self.rt_category_executed(RtCategory::RtStandaloneCrossGpu),
            self.rt_skipped(),
            self.rt_compared(),
            self.skip_reasons(),
            self.f113_failures().len(),
            self.f117_failures().len(),
            self.f117_declared(),
            self.origin_counts(),
        )
    }
}

pub fn validate_run_ledgers(ledgers: &[GpuLedger]) -> Vec<String> {
    let mut errs = Vec::new();
    for l in ledgers {
        errs.extend(l.validate());
    }
    if let Some(cohort) = ledgers.iter().find_map(|l| l.expected_rt_cohort) {
        if !ledgers.iter().any(|l| l.has_ray_query) {
            let names: Vec<&str> = ledgers.iter().map(|l| l.gpu_name.as_str()).collect();
            errs.push(format!(
                "full-mode RT cohort ({} shaders) skipped on all GPUs ({}): at least one RT-capable GPU is required",
                cohort.total(),
                names.join(", "),
            ));
        } else if !ledgers.iter().any(|l| l.has_ray_query && l.rt_compared() == cohort.total()) {
            errs.push(format!("full-mode RT cohort ({} shaders) was not fully compared on any RT-capable GPU", cohort.total()));
        }
    }
    errs
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fate {
    Skipped(String),
    Failed(String),
    Judged(Judgement),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Finding {
    OrderOnly,
    NearFp,
    Divergent,
    Unstable,
    LoopCap,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuJudgement {
    pub findings: BTreeSet<Finding>,
    pub written: [usize; 2],
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Judgement {
    pub per_gpu: [GpuJudgement; 2],
    pub lines: Vec<String>,
}

impl Judgement {
    pub fn findings(&self) -> BTreeSet<Finding> {
        self.per_gpu[0].findings.union(&self.per_gpu[1].findings).copied().collect()
    }

    pub fn any_written(&self) -> bool {
        self.per_gpu.iter().any(|g| g.written != [0, 0])
    }

    pub fn active(&self) -> bool {
        self.any_written() && !self.findings().iter().any(|f| matches!(f, Finding::Divergent | Finding::Unstable | Finding::LoopCap))
    }
}

pub fn classify_replacement(translated: &[&[u8]], replaced: &[&[u8]], float: bool, policy: Policy, initial: &[u8]) -> Option<Finding> {
    let stable = |s: &[&[u8]]| s.iter().all(|x| agree(s[0], x, policy, initial) != Agreement::Differs);
    if !stable(translated) || !stable(replaced) {
        Some(Finding::Unstable)
    } else if translated[0] == replaced[0] {
        None
    } else if agree(translated[0], replaced[0], policy, initial) == Agreement::OrderOnly {
        Some(Finding::OrderOnly)
    } else if float && VendorFp::region(translated[0], replaced[0]).is_some() {
        Some(Finding::NearFp)
    } else {
        Some(Finding::Divergent)
    }
}

pub fn summarize(selected: usize, outcomes: &[(String, Fate)], strict: bool) -> Vec<String> {
    let mut failures = Vec::new();
    if selected == 0 {
        failures.push("the replacement selection matched no file".into());
    }
    for (name, fate) in outcomes {
        match fate {
            Fate::Failed(why) => failures.push(format!("{name}: {why}")),
            Fate::Judged(j) => {
                for f in j.findings().into_iter().filter(|f| matches!(f, Finding::Divergent | Finding::Unstable)) {
                    failures.push(format!("{name}: {f:?}"));
                }
            }
            Fate::Skipped(_) => {}
        }
    }
    let active = outcomes.iter().filter(|(_, f)| matches!(f, Fate::Judged(j) if j.active())).count();
    if strict && active == 0 {
        failures.push(format!("strict run: none of {} outcomes is an active comparison (outputs written, no loop cap, no divergence)", outcomes.len()));
    }
    failures
}

pub(crate) struct LoadedReplacement {
    pub(crate) code: Vec<u32>,
    pub(crate) is_rt: bool,
    pub(crate) deriv_caps: ComputeDerivativeCaps,
    pub(crate) interface: Option<Interface>,
    pub(crate) user_reads: BTreeSet<u32>,
    pub(crate) origin: Origin,
}

#[allow(dead_code)]
pub(crate) fn load_replacement_with_layout(path: &Path, layout: PlaytestLayout, strict: bool) -> Result<LoadedReplacement, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let words = spirv_words(&bytes)?;
    let is_rt = has_capability(&words, CAP_RAY_QUERY)?;
    let deriv_caps = spirv_compute_derivatives(&words)?;
    let iface_path = path.with_extension("interface");
    let interface = if iface_path.exists() { Some(read_interface(&iface_path).map_err(|e| format!("{}: {e}", iface_path.display()))?) } else { None };
    let user_reads = user_data_reads(&words).map_err(|e| format!("user-data reads: {e}"))?;
    let remapped = vesuvite_shader::emit_spirv::remap_dxc_spirv(&words, HwStage::Cs).map_err(|e| format!("remap_dxc_spirv: {e}"))?;
    let patched = patch_heap_constants(&remapped, layout.title_null() + 1, layout.title_null(), layout.heap_limit());
    let out_bytes: Vec<u8> = patched.iter().flat_map(|w| w.to_le_bytes()).collect();
    let valid = if strict { crate::oracle::spirv_val_strict(&out_bytes) } else { spirv_val(&out_bytes) };
    valid.map_err(|e| format!("spirv-val (replacement): {e}"))?;
    Ok(LoadedReplacement { code: patched, is_rt, deriv_caps, interface, user_reads, origin: Origin::Dxc })
}

pub(crate) fn load_replacement(rf: &ReplacementFile, strict: bool) -> Result<LoadedReplacement, Fate> {
    if rf.stage != "compute" {
        return Err(Fate::Skipped(format!("{} stage: the corpus fixture dispatches compute only", rf.stage)));
    }
    load_replacement_with_layout(&rf.path, PlaytestLayout::from_layout(REPLACE_SPEC.layout), strict).map_err(Fate::Failed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Side {
    TranslatedRtx32,
    ReplacedRtx,
    TranslatedRadv64,
    ReplacedRadv,
}

fn first_word_diffs(a: &[u8], b: &[u8]) -> String {
    let w = |x: &[u8], i: usize| x.get(4 * i..4 * i + 4).map_or(0, |s| u32::from_le_bytes(s.try_into().expect("4 bytes")));
    let bad: Vec<usize> = (0..a.len().max(b.len()) / 4).filter(|&i| w(a, i) != w(b, i)).collect();
    let shown: Vec<String> = bad.iter().take(4).map(|&i| format!("+{:#06x} {:#010x} vs {:#010x}", 4 * i, w(a, i), w(b, i))).collect();
    format!("{} words differ: {}", bad.len(), shown.join("; "))
}

fn dispatch_on(device: &DeviceId, f: &Fixture, module: &SpirvShader) -> Vec<Result<CorpusReadback, String>> {
    let Some(g) = host().gpus.get(device.index) else {
        return vec![Err(format!("{device} is not on this host"))];
    };
    let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
    (0..REPEATS).map(|_| g.run_corpus(&f.job(module))).collect()
}

/// The modules each GPU of the pair dispatches for one fixture, in dispatch order: RTX first, RADV second.
fn side_modules<'m>(prep: &'m PreparedReplacement) -> [Vec<(Side, &'m SpirvShader)>; 2] {
    match prep {
        PreparedReplacement::NativeVsReplacement { w32, w64, rep, .. } => [vec![(Side::TranslatedRtx32, w32), (Side::ReplacedRtx, rep)], vec![(Side::TranslatedRadv64, w64), (Side::ReplacedRadv, rep)]],
        PreparedReplacement::CrossGpuReplacement { rep, .. } => [vec![(Side::ReplacedRtx, rep)], vec![(Side::ReplacedRadv, rep)]],
    }
}

/// Runs the RTX and RADV sides concurrently, each GPU serially in its own order, under each GPU's own lock.
fn run_sides(f: &Fixture, prep: &PreparedReplacement, pair: &GpuPair, active: [bool; 2]) -> BTreeMap<Side, Vec<Result<CorpusReadback, String>>> {
    let [rtx_mods, radv_mods] = side_modules(prep);
    let run = |device: &DeviceId, on: bool, mods: Vec<(Side, &SpirvShader)>| -> Vec<(Side, Vec<Result<CorpusReadback, String>>)> {
        if !on {
            return Vec::new();
        }
        mods.into_iter().map(|(side, module)| (side, dispatch_on(device, f, module))).collect()
    };
    let (rtx, radv) = crate::gpu::on_both(|| run(&pair.rtx, active[0], rtx_mods), || run(&pair.radv, active[1], radv_mods));
    rtx.into_iter().chain(radv).collect()
}

/// Compiles every pipeline the diff loop will dispatch into each GPU's shared pipeline cache, in parallel and outside the GPU locks.
fn prewarm_pipelines(prepared: &[PreparedItem], pair: &GpuPair) {
    let factories = [host().pipeline_factory(pair.rtx.index), host().pipeline_factory(pair.radv.index)];
    let mut work: Vec<(usize, &Fixture, &SpirvShader)> = Vec::new();
    for item in prepared {
        let PreparedItem::Ready { prep, fixtures, .. } = item else { continue };
        let Some(f) = fixtures.iter().find_map(|f| f.as_ref().ok()) else { continue };
        for (g, mods) in side_modules(prep).into_iter().enumerate() {
            work.extend(mods.into_iter().map(|(_, module)| (g, f, module)));
        }
    }
    let warmed = crate::gpu::parallel_map(&work, |_, &(g, f, module)| factories[g].as_ref().is_some_and(|factory| factory.prewarm_corpus(&f.job(module)).is_ok()));
    // A refused prewarm is not a verdict: the locked dispatch rebuilds that pipeline and reports its own error.
    eprintln!("replace_diff: prewarmed {} of {} pipelines in parallel", warmed.iter().filter(|&&ok| ok).count(), work.len());
}

pub(crate) fn judge_replacement(spec: &Spec, f: &Fixture, runs: &BTreeMap<Side, Vec<Result<CorpusReadback, String>>>, run_rtx: bool, run_radv: bool) -> Result<Judgement, String> {
    let mut regions = out_regions(spec, f);
    let mut water_check: Option<(usize, OutRegion, [OutRegion; 3])> = None;
    if let Some(base) = water_counter_base(spec.hash) {
        let args_i = f.regions.iter().position(|r| (r.table, r.entry) == (1, 1)).ok_or("missing water tile counters")?;
        let args_r = regions[args_i].clone();
        let i = f.regions.iter().position(|r| (r.table, r.entry) == (1, 2)).ok_or("missing water tile list")?;
        if f.texel_format_at(LIST_BINDING, f.regions[i].slot) != Some(vk::Format::R32G32B32A32_UINT) {
            return Err("water tile list requires a uint4 storage texel".into());
        }
        let list = regions.remove(i);
        let split = water_regions(list)?;
        let classes = [split[0].clone(), split[1].clone(), split[2].clone()];
        regions.extend(split);
        water_check = Some((base, args_r, classes));
    }
    let mut active_sides = Vec::new();
    if run_rtx {
        active_sides.extend([Side::TranslatedRtx32, Side::ReplacedRtx]);
    }
    if run_radv {
        active_sides.extend([Side::TranslatedRadv64, Side::ReplacedRadv]);
    }
    let mut rbs = BTreeMap::<Side, Vec<&CorpusReadback>>::new();
    for side in &active_sides {
        let list = runs.get(side).filter(|l| l.len() == REPEATS).ok_or_else(|| format!("{side:?}: not {REPEATS} dispatches"))?;
        for r in list {
            rbs.entry(*side).or_default().push(r.as_ref().map_err(|e| format!("{side:?}: {e}"))?);
        }
    }
    let mut j = Judgement::default();
    for (g, side) in [(0usize, Side::TranslatedRtx32), (1usize, Side::TranslatedRadv64)] {
        let Some(list) = rbs.get(&side) else { continue };
        let hits: BTreeSet<LoopHit> = list.iter().filter_map(|rb| LoopReport::read(rb)).flat_map(|r| r.hits).collect();
        if !hits.is_empty() {
            j.per_gpu[g].findings.insert(Finding::LoopCap);
            j.lines.push(format!("    {side:?} hit the loop cap: {}", hits.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")));
        }
    }
    let initial = f.job_initial();
    if let Some((base, ref args_r, ref classes)) = water_check {
        let init_slices = [
            region_bytes(&initial, &classes[0]).ok_or("missing initial water class 0")?,
            region_bytes(&initial, &classes[1]).ok_or("missing initial water class 1")?,
            region_bytes(&initial, &classes[2]).ok_or("missing initial water class 2")?,
        ];
        for (&side, list) in &rbs {
            let args = region_bytes(list[0], args_r).ok_or_else(|| format!("{side:?}: truncated water counters"))?;
            let got_slices = [
                (region_bytes(list[0], &classes[0]).ok_or_else(|| format!("{side:?}: truncated water class 0"))?, init_slices[0]),
                (region_bytes(list[0], &classes[1]).ok_or_else(|| format!("{side:?}: truncated water class 1"))?, init_slices[1]),
                (region_bytes(list[0], &classes[2]).ok_or_else(|| format!("{side:?}: truncated water class 2"))?, init_slices[2]),
            ];
            check_water_appends(base, args, &got_slices).map_err(|e| format!("{side:?}: {e}"))?;
        }
    }
    for r in &regions {
        let bytes = |side: Side| rbs[&side].iter().map(|rb| region_bytes(rb, r)).collect::<Option<Vec<&[u8]>>>().ok_or_else(|| format!("{side:?}: truncated readback of {}", r.name));
        let (t32, rep32) = if run_rtx { (Some(bytes(Side::TranslatedRtx32)?), Some(bytes(Side::ReplacedRtx)?)) } else { (None, None) };
        let (t64, rep64) = if run_radv { (Some(bytes(Side::TranslatedRadv64)?), Some(bytes(Side::ReplacedRadv)?)) } else { (None, None) };
        let init_r = region_bytes(&initial, r);
        if let (Some(t), Some(rep)) = (&t32, &rep32) {
            j.per_gpu[0].written[0] += usize::from(init_r != Some(t[0]));
            j.per_gpu[0].written[1] += usize::from(init_r != Some(rep[0]));
        }
        if let (Some(t), Some(rep)) = (&t64, &rep64) {
            j.per_gpu[1].written[0] += usize::from(init_r != Some(t[0]));
            j.per_gpu[1].written[1] += usize::from(init_r != Some(rep[0]));
        }
        if let (Some(a), Some(b)) = (&t32, &t64)
            && a[0] != b[0]
        {
            j.lines.push(format!("    note: {} translation RTX vs RADV: {}", r.name, first_word_diffs(a[0], b[0])));
        }
        if let (Some(t), Some(rep)) = (&t32, &rep32)
            && let Some(finding) = classify_replacement(t, rep, r.float, r.policy, init_r.unwrap_or(&[]))
        {
            j.per_gpu[0].findings.insert(finding);
            j.lines.push(format!("    {} on RTX: {finding:?}; translation vs replacement {}", r.name, first_word_diffs(t[0], rep[0])));
        }
        if let (Some(t), Some(rep)) = (&t64, &rep64)
            && let Some(finding) = classify_replacement(t, rep, r.float, r.policy, init_r.unwrap_or(&[]))
        {
            j.per_gpu[1].findings.insert(finding);
            j.lines.push(format!("    {} on RADV: {finding:?}; translation vs replacement {}", r.name, first_word_diffs(t[0], rep[0])));
        }
    }
    let mut parts = Vec::new();
    if run_rtx {
        parts.push(format!("on RTX {} of {} (trans), {} (rep)", j.per_gpu[0].written[0], regions.len(), j.per_gpu[0].written[1]));
    }
    if run_radv {
        parts.push(format!("on RADV {} of {} (trans), {} (rep)", j.per_gpu[1].written[0], regions.len(), j.per_gpu[1].written[1]));
    }
    j.lines.insert(0, format!("    output regions written: {}", parts.join("; ")));
    Ok(j)
}

fn judge_cross_gpu_replacement(spec: &Spec, f: &Fixture, runs: &BTreeMap<Side, Vec<Result<CorpusReadback, String>>>, run_rtx: bool, run_radv: bool) -> Result<Judgement, String> {
    let regions = out_regions(spec, f);
    let mut rbs = BTreeMap::<Side, Vec<&CorpusReadback>>::new();
    for (enabled, side) in [(run_rtx, Side::ReplacedRtx), (run_radv, Side::ReplacedRadv)] {
        if !enabled {
            continue;
        }
        let list = runs.get(&side).filter(|l| l.len() == REPEATS).ok_or_else(|| format!("{side:?}: not {REPEATS} dispatches"))?;
        for r in list {
            rbs.entry(side).or_default().push(r.as_ref().map_err(|e| format!("{side:?}: {e}"))?);
        }
    }
    if !(run_rtx && run_radv) {
        return Err("cross-GPU RT parity requires both RTX and RADV execution; single-GPU repeat is not a cross-GPU comparison".into());
    }
    let initial = f.job_initial();
    let mut j = Judgement::default();
    for r in &regions {
        let bytes = |side: Side| rbs[&side].iter().map(|rb| region_bytes(rb, r)).collect::<Option<Vec<&[u8]>>>().ok_or_else(|| format!("{side:?}: truncated readback of {}", r.name));
        let rtx = bytes(Side::ReplacedRtx)?;
        let radv = bytes(Side::ReplacedRadv)?;
        if region_bytes(&initial, r) != Some(rtx[0]) {
            j.per_gpu[0].written[1] += 1;
        }
        if region_bytes(&initial, r) != Some(radv[0]) {
            j.per_gpu[1].written[1] += 1;
        }
        let init_bytes = region_bytes(&initial, r).unwrap_or(&[]);
        if let Some(finding) = classify_replacement(&rtx, &radv, r.float, r.policy, init_bytes) {
            j.per_gpu[0].findings.insert(finding);
            j.per_gpu[1].findings.insert(finding);
            j.lines.push(format!("    {} RTX vs RADV (cross-GPU replacement): {finding:?}; {}", r.name, first_word_diffs(rtx[0], radv[0])));
        }
    }
    j.lines.insert(
        0,
        format!(
            "    cross-GPU replacement parity (live 1-BLAS/1-TLAS): RTX wrote {} of {}, RADV wrote {} of {}",
            j.per_gpu[0].written[1],
            regions.len(),
            j.per_gpu[1].written[1],
            regions.len(),
        ),
    );
    Ok(j)
}

pub(crate) enum PreparedReplacement {
    NativeVsReplacement {
        cat: RtCategory,
        resources: Vec<UsedResource>,
        w32: SpirvShader,
        w32_provenance: VerifiedProvenance,
        w64: SpirvShader,
        w64_provenance: VerifiedProvenance,
        rep: SpirvShader,
        origins: Vec<Origin>,
    },
    CrossGpuReplacement {
        cat: RtCategory,
        resources: Vec<UsedResource>,
        rep: SpirvShader,
        origins: Vec<Origin>,
    },
}

impl PreparedReplacement {
    pub(crate) fn category(&self) -> RtCategory {
        match self {
            PreparedReplacement::NativeVsReplacement { cat, .. } | PreparedReplacement::CrossGpuReplacement { cat, .. } => *cat,
        }
    }

    pub(crate) fn origins(&self) -> &[Origin] {
        match self {
            PreparedReplacement::NativeVsReplacement { origins, .. } | PreparedReplacement::CrossGpuReplacement { origins, .. } => origins,
        }
    }
}

pub(crate) fn check_static_samplers(rep: &SpirvShader) -> Result<(), String> {
    let needed = reflect_bindings(&rep.spirv)
        .keys()
        .filter_map(|&(set, binding)| (set == 1).then_some(binding as usize + 1))
        .max()
        .unwrap_or(0);
    if rep.static_samplers.len() < needed {
        return Err(format!("replacement binds set-1 sampler s{}, but interface only provides {} static sampler(s)", needed - 1, rep.static_samplers.len()));
    }
    Ok(())
}

pub(crate) fn prepare_replacement(corpus: &Corpus, rf: &ReplacementFile, loaded: LoadedReplacement, layout: Layout, caps: SpirvExtCaps) -> Result<PreparedReplacement, (RtCategory, Option<SkipReason>, String)> {
    let Some(rec) = corpus.find(rf.hash) else {
        let cat = if loaded.is_rt { RtCategory::RtBvhCrossGpu } else { RtCategory::NonRtCompute };
        let reason = if loaded.is_rt { None } else { Some(SkipReason::NotInCorpus) };
        return Err((cat, reason, "not in created-shaders.bin".into()));
    };
    let bytes = corpus.bytes(&rec);
    let nat = native(bytes).ok_or_else(|| {
        let cat = if loaded.is_rt { RtCategory::RtBvhCrossGpu } else { RtCategory::NonRtCompute };
        (cat, None, "no native program in corpus container".into())
    })?;
    let resources: Vec<UsedResource> = nat.resources().copied().collect();
    if loaded.interface.as_ref().is_some_and(Interface::is_standalone) {
        let decl = loaded.interface.as_ref().unwrap();
        let cat = if loaded.is_rt { RtCategory::RtStandaloneCrossGpu } else { RtCategory::NonRtCompute };
        let rep = build_standalone_module(&nat, decl, loaded.code, &loaded.user_reads).map_err(|e| (cat, None, format!("standalone interface: {e}")))?;
        check_static_samplers(&rep).map_err(|e| (cat, None, e))?;
        return Ok(PreparedReplacement::CrossGpuReplacement { cat, resources, rep, origins: vec![loaded.origin] });
    }
    let hash_name = format!("{:016x}", rf.hash);
    if !loaded.is_rt {
        let pr = prepare(corpus, &rec, layout, caps).map_err(|e| (RtCategory::NonRtCompute, None, format!("no admitted translation: {e}")))?;
        if pr.control.is_some() {
            return Err((RtCategory::NonRtCompute, None, "on records: the replacement binds by the lists' grammar, and its console module is one for both cards".into()));
        }
        let rep = replaced_module(&pr.w64, loaded.code, loaded.interface.as_ref(), &loaded.user_reads).map_err(|e| (RtCategory::NonRtCompute, None, format!("user data: {e}")))?;
        // `prepare` translates through the selector, which forces the selected compiler and asserts it under v2.
        let console = Origin::Console(selected_compiler());
        return Ok(PreparedReplacement::NativeVsReplacement {
            cat: RtCategory::NonRtCompute,
            resources: pr.resources,
            w32: pr.w32,
            w32_provenance: pr.w32_provenance,
            w64: pr.w64,
            w64_provenance: pr.w64_provenance,
            rep,
            origins: vec![console, console, loaded.origin],
        });
    }
    let heap = Some(layout.heap());
    let translate = |wave: u32| crate::oracle::with_translator(wave, heap, || translate_already_locked_with_provenance(crate::oracle::locked_token(), &hash_name, bytes, wave, caps));
    let (w64, w64_provenance) = translate(64).map_err(|e| (RtCategory::RtBvhCrossGpu, None, format!("translate wave64 for RT interface: {e}")))?;
    if is_rt_host_vs_native(&w64.value) {
        spirv_val(w64.value.spirv_bytes()).map_err(|e| (RtCategory::RtHostVsNative, None, format!("spirv-val (wave64): {e}")))?;
        verify_v2_provenance(&w64_provenance).map_err(|e| (RtCategory::RtHostVsNative, None, format!("provenance (wave64): {e}")))?;
        admit_rt_host(&w64.value).map_err(|e| (RtCategory::RtHostVsNative, None, format!("admit_rt_host (wave64): {e}")))?;
        let (w32, w32_provenance) = translate(32).map_err(|e| (RtCategory::RtHostVsNative, None, format!("translate wave32: {e}")))?;
        spirv_val(w32.value.spirv_bytes()).map_err(|e| (RtCategory::RtHostVsNative, None, format!("spirv-val (wave32): {e}")))?;
        verify_v2_provenance(&w32_provenance).map_err(|e| (RtCategory::RtHostVsNative, None, format!("provenance (wave32): {e}")))?;
        admit_rt_host(&w32.value).map_err(|e| (RtCategory::RtHostVsNative, None, format!("admit_rt_host (wave32): {e}")))?;
        let rep = replaced_module(&w64.value, loaded.code, loaded.interface.as_ref(), &loaded.user_reads).map_err(|e| (RtCategory::RtHostVsNative, None, format!("user data: {e}")))?;
        check_static_samplers(&rep).map_err(|e| (RtCategory::RtHostVsNative, None, e))?;
        let origins = vec![Origin::Console(w32.compiler), Origin::Console(w64.compiler), loaded.origin];
        return Ok(PreparedReplacement::NativeVsReplacement {
            cat: RtCategory::RtHostVsNative,
            resources,
            w32: w32.value,
            w32_provenance,
            w64: w64.value,
            w64_provenance,
            rep,
            origins,
        });
    }
    let rep = replaced_module(&w64.value, loaded.code, loaded.interface.as_ref(), &loaded.user_reads).map_err(|e| (RtCategory::RtBvhCrossGpu, None, format!("user data: {e}")))?;
    check_static_samplers(&rep).map_err(|e| (RtCategory::RtBvhCrossGpu, None, e))?;
    Ok(PreparedReplacement::CrossGpuReplacement { cat: RtCategory::RtBvhCrossGpu, resources, rep, origins: vec![Origin::Console(w64.compiler), loaded.origin] })
}

/// An RT shader whose acceleration structures are host-bound (its module declares their binding), so it is compared host-vs-native instead of as a BVH cross-GPU replacement.
pub(crate) fn is_rt_host_vs_native(s: &SpirvShader) -> bool {
    reflect_bindings(&s.spirv).contains_key(&(0, vesuvite_shader::emit_spirv::BIND_TLAS))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeedVerdict {
    PreExecFailed(String),
    Skipped(SkipReason),
    DispatchFailed(String),
    Executed { written: bool, loop_cap: bool, failed_reason: Option<String> },
}

pub fn classify_fixture_error(cat: RtCategory, err: &str) -> (Fate, SeedVerdict) {
    if cat.is_rt() || err.contains("F113") {
        let msg = if cat.is_rt() {
            format!("RT fixture refused ({cat:?}): {err}")
        } else {
            format!("fixture refused ({cat:?}): {err}")
        };
        (Fate::Failed(msg.clone()), SeedVerdict::PreExecFailed(msg))
    } else {
        (Fate::Skipped(format!("the fixture refuses the translations and the replacement together: {err}")), SeedVerdict::Skipped(SkipReason::NonRtFixtureIncompatible))
    }
}

pub fn classify_seed_outcomes(cat: RtCategory, both_rt_active: bool, seeds: &[SeedVerdict]) -> ShaderOutcome {
    if seeds.is_empty() {
        return ShaderOutcome::Failed { executed: false, reason: "no seeds evaluated".into() };
    }
    if seeds.iter().all(|s| matches!(s, SeedVerdict::Skipped(_))) {
        let SeedVerdict::Skipped(reason) = seeds[0] else { unreachable!() };
        return ShaderOutcome::Skipped(reason);
    }
    let any_executed = seeds.iter().any(|s| matches!(s, SeedVerdict::Executed { .. }));
    for s in seeds {
        if let SeedVerdict::DispatchFailed(why) = s {
            return ShaderOutcome::Failed { executed: any_executed, reason: why.clone() };
        }
    }
    for s in seeds {
        if let SeedVerdict::Executed { failed_reason: Some(why), .. } = s {
            return ShaderOutcome::Failed { executed: true, reason: why.clone() };
        }
    }
    for s in seeds {
        if let SeedVerdict::PreExecFailed(why) = s {
            return ShaderOutcome::Failed { executed: any_executed, reason: why.clone() };
        }
    }
    if cat.is_cross_gpu() && !both_rt_active {
        return ShaderOutcome::Failed {
            executed: any_executed,
            reason: "cross-GPU RT parity requires both RTX and RADV execution; single-GPU repeat is not a cross-GPU comparison".into(),
        };
    }
    if seeds.iter().any(|s| matches!(s, SeedVerdict::Executed { loop_cap: true, .. })) {
        return ShaderOutcome::ExecutedNotCompared(NonComparableReason::LoopCap);
    }
    if !seeds.iter().any(|s| matches!(s, SeedVerdict::Executed { written: true, .. })) {
        return ShaderOutcome::ExecutedNotCompared(NonComparableReason::Untouched);
    }
    ShaderOutcome::Compared
}

pub(crate) fn seed_verdicts_from_judgement(j: &Judgement, active_flags: [bool; 2], dispatch_err: &[Option<String>; 2]) -> [Option<SeedVerdict>; 2] {
    std::array::from_fn(|g| {
        if !active_flags[g] {
            return None;
        }
        if let Some(err) = &dispatch_err[g] {
            return Some(SeedVerdict::DispatchFailed(err.clone()));
        }
        let gj = &j.per_gpu[g];
        let loop_cap = gj.findings.contains(&Finding::LoopCap);
        let written = gj.written != [0, 0];
        let mismatch = gj.findings.iter().any(|f| matches!(f, Finding::Divergent | Finding::Unstable)).then(|| format!("mismatch ({:?})", gj.findings));
        Some(SeedVerdict::Executed { written, loop_cap, failed_reason: mismatch })
    })
}

/// Translates the console program through the selector under the caller's `with_translator`; a refusal is returned, never retried on another compiler.
#[allow(dead_code)]
pub(crate) fn translate_already_locked(token: LockedToken, name: &str, bytes: &[u8], wave: u32, caps: SpirvExtCaps) -> Result<Provenanced<SpirvShader>, String> {
    translate_cached(token, name, bytes, wave, caps).0
}

pub(crate) fn translate_already_locked_with_provenance(token: LockedToken, name: &str, bytes: &[u8], wave: u32, caps: SpirvExtCaps) -> Result<(Provenanced<SpirvShader>, VerifiedProvenance), String> {
    translate_cached_with_provenance(token, name, bytes, wave, caps).0
}

/// Everything a console translation depends on: the program, the installed wave and heap limits and the device caps.
#[derive(Clone, PartialEq, Eq, Hash)]
struct TranslationKey {
    bytes: Vec<u8>,
    wave: u32,
    heap: crate::oracle::HeapLimits,
    caps: SpirvExtCaps,
}

type TranslationCache = std::sync::Mutex<std::collections::HashMap<TranslationKey, Result<(Provenanced<SpirvShader>, VerifiedProvenance), String>>>;

#[allow(dead_code)]
pub(crate) fn translate_cached(token: LockedToken, name: &str, bytes: &[u8], wave: u32, caps: SpirvExtCaps) -> (Result<Provenanced<SpirvShader>, String>, bool) {
    let (res, hit) = translate_cached_with_provenance(token, name, bytes, wave, caps);
    (res.map(|(p, _)| p), hit)
}

/// `translate_already_locked_with_provenance` plus whether the result came from the process-wide cache the CPU census and the GPU run share.
pub(crate) fn translate_cached_with_provenance(
    token: LockedToken,
    name: &str,
    bytes: &[u8],
    wave: u32,
    caps: SpirvExtCaps,
) -> (Result<(Provenanced<SpirvShader>, VerifiedProvenance), String>, bool) {
    static CACHE: std::sync::OnceLock<TranslationCache> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let installed = token.checked_wave();
    assert_eq!(installed, wave, "{name}: wave {wave} contradicts the installed host wave {installed}");
    let key = TranslationKey { bytes: bytes.to_vec(), wave, heap: crate::oracle::HeapLimits::current(), caps };
    let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
    let hit = cached.is_some();
    let result = cached.unwrap_or_else(|| {
        let opts = SpirvOptions { host_wave: Width::from_lanes(wave), ..caps.options() };
        let fresh = crate::oracle::translate_selected_with_provenance_with(token, bytes, &opts)
            .map(|(p, prov)| (Provenanced { value: p.value.shader, compiler: p.compiler, loop_caps: p.loop_caps, translation_identity: p.translation_identity }, prov))
            .map_err(|e| crate::oracle::select_error_string(&e));
        cache.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert(fresh).clone()
    });
    if let Ok((p, _)) = &result {
        crate::oracle::assert_console_v2(p.compiler, name);
        if let Some(dir) = std::env::var_os("VSV_ORACLE_DUMP") {
            let path = Path::new(&dir).join(format!("{name}.wave{wave}.v{}.spv", p.compiler.tag()));
            std::fs::write(&path, p.value.spirv_bytes()).unwrap_or_else(|e| panic!("VSV_ORACLE_DUMP: write {}: {e}", path.display()));
        }
    }
    (result, hit)
}

enum PreparedItem {
    NonCompute {
        name: String,
        stage: String,
    },
    LoadFailed {
        name: String,
        fate: Fate,
    },
    PrepFailed {
        name: String,
        cat: RtCategory,
        f117_cap: bool,
        skip_reason: Option<SkipReason>,
        why: String,
    },
    Ready {
        name: String,
        spec: &'static Spec,
        deriv_caps: ComputeDerivativeCaps,
        prep: PreparedReplacement,
        fixtures: Vec<Result<Fixture, String>>,
    },
}

fn prepare_replacements_batch(
    corpus: &Corpus,
    selected: &[&ReplacementFile],
    strict: bool,
    caps: SpirvExtCaps,
    gpu_infos: &[&GpuInfo; 2],
) -> Vec<PreparedItem> {
    struct PendingTranslate {
        name: String,
        hash: u64,
        spec: &'static Spec,
        rec: Record,
        resources: Vec<UsedResource>,
        loaded: LoadedReplacement,
    }
    struct PendingFixtures {
        name: String,
        spec: &'static Spec,
        deriv_caps: ComputeDerivativeCaps,
        prep: PreparedReplacement,
    }
    enum Stage1 {
        Done(PreparedItem),
        Ready(PendingFixtures),
        Translate(PendingTranslate),
    }

    let stage1: Vec<Stage1> = crate::gpu::parallel_map(selected, |_, &rf| {
        let name = format!("{:016x}.{}", rf.hash, rf.stage);
        if rf.stage != "compute" {
            return Stage1::Done(PreparedItem::NonCompute { name, stage: rf.stage.clone() });
        }
        let loaded = match load_replacement(rf, strict) {
            Ok(c) => c,
            Err(fate) => return Stage1::Done(PreparedItem::LoadFailed { name, fate }),
        };
        let deriv_caps = loaded.deriv_caps;
        let f117_cap = deriv_caps.any();
        let spec = spec_for(rf.hash);
        let Some(rec) = corpus.find(rf.hash) else {
            let cat = if loaded.is_rt { RtCategory::RtBvhCrossGpu } else { RtCategory::NonRtCompute };
            let skip_reason = (!loaded.is_rt).then_some(SkipReason::NotInCorpus);
            return Stage1::Done(PreparedItem::PrepFailed { name, cat, f117_cap, skip_reason, why: "not in created-shaders.bin".into() });
        };
        let bytes = corpus.bytes(&rec);
        let Some(nat) = native(bytes) else {
            let cat = if loaded.is_rt { RtCategory::RtBvhCrossGpu } else { RtCategory::NonRtCompute };
            return Stage1::Done(PreparedItem::PrepFailed { name, cat, f117_cap, skip_reason: None, why: "no native program in corpus container".into() });
        };
        let resources: Vec<UsedResource> = nat.resources().copied().collect();
        if loaded.interface.as_ref().is_some_and(Interface::is_standalone) {
            let decl = loaded.interface.as_ref().unwrap();
            let cat = if loaded.is_rt { RtCategory::RtStandaloneCrossGpu } else { RtCategory::NonRtCompute };
            let rep = match build_standalone_module(&nat, decl, loaded.code, &loaded.user_reads) {
                Ok(rep) => rep,
                Err(e) => return Stage1::Done(PreparedItem::PrepFailed { name, cat, f117_cap, skip_reason: None, why: format!("standalone interface: {e}") }),
            };
            if let Err(e) = check_static_samplers(&rep) {
                return Stage1::Done(PreparedItem::PrepFailed { name, cat, f117_cap, skip_reason: None, why: e });
            }
            return Stage1::Ready(PendingFixtures { name, spec, deriv_caps, prep: PreparedReplacement::CrossGpuReplacement { cat, resources, rep, origins: vec![loaded.origin] } });
        }
        Stage1::Translate(PendingTranslate { name, hash: rf.hash, spec, rec, resources, loaded })
    });

    let mut stage1_slots: Vec<Option<Stage1>> = stage1.into_iter().map(Some).collect();
    let mut ready_slots: Vec<Option<Result<PendingFixtures, PreparedItem>>> = (0..stage1_slots.len()).map(|_| None).collect();
    let mut by_heap: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    for (idx, slot) in stage1_slots.iter_mut().enumerate() {
        match slot.take().unwrap() {
            Stage1::Done(item) => ready_slots[idx] = Some(Err(item)),
            Stage1::Ready(pf) => ready_slots[idx] = Some(Ok(pf)),
            Stage1::Translate(pt) => {
                let h = pt.spec.layout.heap();
                by_heap.entry((h.view, h.title)).or_default().push(idx);
                *slot = Some(Stage1::Translate(pt));
            }
        }
    }

    let pending_map: Vec<Option<PendingTranslate>> = stage1_slots
        .into_iter()
        .map(|s| match s {
            Some(Stage1::Translate(pt)) => Some(pt),
            _ => None,
        })
        .collect();

    for ((view, title), indices) in by_heap {
        let heap = crate::oracle::HeapLimits { view, title };
        enum W64Out {
            NonRt(Result<(Provenanced<SpirvShader>, VerifiedProvenance), String>),
            RtHostNeedsW32(Provenanced<SpirvShader>, VerifiedProvenance),
            RtBvhReady(Provenanced<SpirvShader>),
            Failed { cat: RtCategory, why: String },
        }
        // Hold translator lock for wave=64 across the entire pool before switching to wave=32; workers translate under its token.
        let w64_results: Vec<W64Out> = crate::oracle::with_translator(64, Some(heap), || {
            let token = crate::oracle::locked_token();
            crate::gpu::parallel_map(&indices, |_, &idx| {
                let pt = pending_map[idx].as_ref().unwrap();
                let hash_name = format!("{:016x}", pt.hash);
                let bytes = corpus.bytes(&pt.rec);
                if !pt.loaded.is_rt {
                    let res = translate_already_locked_with_provenance(token, &hash_name, bytes, 64, caps)
                        .and_then(|(p, prov)| spirv_val(p.value.spirv_bytes()).map(|()| (p, prov)).map_err(|e| format!("spirv-val (wave64): {e}")))
                        .and_then(|(p, prov)| verify_v2_provenance(&prov).map(|()| (p, prov)).map_err(|e| format!("provenance (wave64): {e}")))
                        .and_then(|(p, prov)| admit(&p.value).map(|()| (p, prov)));
                    return W64Out::NonRt(res);
                }
                let (w64, w64_prov) = match translate_already_locked_with_provenance(token, &hash_name, bytes, 64, caps) {
                    Ok(p) => p,
                    Err(e) => return W64Out::Failed { cat: RtCategory::RtBvhCrossGpu, why: format!("translate wave64 for RT interface: {e}") },
                };
                if is_rt_host_vs_native(&w64.value) {
                    if let Err(e) = spirv_val(w64.value.spirv_bytes()) {
                        return W64Out::Failed { cat: RtCategory::RtHostVsNative, why: format!("spirv-val (wave64): {e}") };
                    }
                    if let Err(e) = verify_v2_provenance(&w64_prov) {
                        return W64Out::Failed { cat: RtCategory::RtHostVsNative, why: format!("provenance (wave64): {e}") };
                    }
                    if let Err(e) = admit_rt_host(&w64.value) {
                        return W64Out::Failed { cat: RtCategory::RtHostVsNative, why: format!("admit_rt_host (wave64): {e}") };
                    }
                    W64Out::RtHostNeedsW32(w64, w64_prov)
                } else {
                    W64Out::RtBvhReady(w64)
                }
            })
        });

        let mut need_w32_pos: Vec<usize> = Vec::new();
        for (pos, res) in w64_results.iter().enumerate() {
            if matches!(res, W64Out::NonRt(_) | W64Out::RtHostNeedsW32(_, _)) {
                need_w32_pos.push(pos);
            }
        }
        let w32_results: Vec<Result<(Provenanced<SpirvShader>, VerifiedProvenance), String>> = if need_w32_pos.is_empty() {
            Vec::new()
        } else {
            crate::oracle::with_translator(32, Some(heap), || {
                let token = crate::oracle::locked_token();
                crate::gpu::parallel_map(&need_w32_pos, |_, &pos| {
                    let pt = pending_map[indices[pos]].as_ref().unwrap();
                    let hash_name = format!("{:016x}", pt.hash);
                    let bytes = corpus.bytes(&pt.rec);
                    if !pt.loaded.is_rt {
                        translate_already_locked_with_provenance(token, &hash_name, bytes, 32, caps)
                            .and_then(|(p, prov)| spirv_val(p.value.spirv_bytes()).map(|()| (p, prov)).map_err(|e| format!("spirv-val (wave32): {e}")))
                            .and_then(|(p, prov)| verify_v2_provenance(&prov).map(|()| (p, prov)).map_err(|e| format!("provenance (wave32): {e}")))
                            .and_then(|(p, prov)| admit(&p.value).map(|()| (p, prov)))
                    } else {
                        let (w32, w32_prov) = translate_already_locked_with_provenance(token, &hash_name, bytes, 32, caps).map_err(|e| format!("translate wave32: {e}"))?;
                        spirv_val(w32.value.spirv_bytes()).map_err(|e| format!("spirv-val (wave32): {e}"))?;
                        verify_v2_provenance(&w32_prov).map_err(|e| format!("provenance (wave32): {e}"))?;
                        admit_rt_host(&w32.value).map_err(|e| format!("admit_rt_host (wave32): {e}"))?;
                        Ok((w32, w32_prov))
                    }
                })
            })
        };

        let mut w32_by_pos: Vec<Option<Result<(Provenanced<SpirvShader>, VerifiedProvenance), String>>> = (0..indices.len()).map(|_| None).collect();
        for (pos, res) in need_w32_pos.into_iter().zip(w32_results) {
            w32_by_pos[pos] = Some(res);
        }

        for (pos, (&idx, w64_out)) in indices.iter().zip(w64_results).enumerate() {
            let pt = pending_map[idx].as_ref().unwrap();
            let deriv_caps = pt.loaded.deriv_caps;
            let f117_cap = deriv_caps.any();
            let resolved = match w64_out {
                W64Out::Failed { cat, why } => Err(PreparedItem::PrepFailed { name: pt.name.clone(), cat, f117_cap, skip_reason: None, why }),
                W64Out::RtBvhReady(w64) => {
                    let rep = replaced_module(&w64.value, pt.loaded.code.clone(), pt.loaded.interface.as_ref(), &pt.loaded.user_reads).map_err(|e| format!("user data: {e}"));
                    let origins = vec![Origin::Console(w64.compiler), pt.loaded.origin];
                    match rep.and_then(|rep| check_static_samplers(&rep).map(|()| rep)) {
                        Ok(rep) => Ok(PendingFixtures {
                            name: pt.name.clone(),
                            spec: pt.spec,
                            deriv_caps,
                            prep: PreparedReplacement::CrossGpuReplacement { cat: RtCategory::RtBvhCrossGpu, resources: pt.resources.clone(), rep, origins },
                        }),
                        Err(why) => Err(PreparedItem::PrepFailed { name: pt.name.clone(), cat: RtCategory::RtBvhCrossGpu, f117_cap, skip_reason: None, why }),
                    }
                }
                W64Out::RtHostNeedsW32(w64, w64_provenance) => match w32_by_pos[pos].take().unwrap() {
                    Ok((w32, w32_provenance)) => {
                        let rep = replaced_module(&w64.value, pt.loaded.code.clone(), pt.loaded.interface.as_ref(), &pt.loaded.user_reads).map_err(|e| format!("user data: {e}"));
                        let origins = vec![Origin::Console(w32.compiler), Origin::Console(w64.compiler), pt.loaded.origin];
                        match rep.and_then(|rep| check_static_samplers(&rep).map(|()| rep)) {
                            Ok(rep) => Ok(PendingFixtures {
                                name: pt.name.clone(),
                                spec: pt.spec,
                                deriv_caps,
                                prep: PreparedReplacement::NativeVsReplacement {
                                    cat: RtCategory::RtHostVsNative,
                                    resources: pt.resources.clone(),
                                    w32: w32.value,
                                    w32_provenance,
                                    w64: w64.value,
                                    w64_provenance,
                                    rep,
                                    origins,
                                },
                            }),
                            Err(why) => Err(PreparedItem::PrepFailed { name: pt.name.clone(), cat: RtCategory::RtHostVsNative, f117_cap, skip_reason: None, why }),
                        }
                    }
                    Err(why) => Err(PreparedItem::PrepFailed { name: pt.name.clone(), cat: RtCategory::RtHostVsNative, f117_cap, skip_reason: None, why }),
                },
                W64Out::NonRt(w64_res) => {
                    let w32_res = w32_by_pos[pos].take().unwrap();
                    match w32_res.and_then(|w32| w64_res.map(|w64| (w32, w64))) {
                        Ok(((w32, w32_provenance), (w64, w64_provenance))) => match replaced_module(&w64.value, pt.loaded.code.clone(), pt.loaded.interface.as_ref(), &pt.loaded.user_reads) {
                            Ok(rep) => {
                                let origins = vec![Origin::Console(w32.compiler), Origin::Console(w64.compiler), pt.loaded.origin];
                                Ok(PendingFixtures {
                                    name: pt.name.clone(),
                                    spec: pt.spec,
                                    deriv_caps,
                                    prep: PreparedReplacement::NativeVsReplacement {
                                        cat: RtCategory::NonRtCompute,
                                        resources: pt.resources.clone(),
                                        w32: w32.value,
                                        w32_provenance,
                                        w64: w64.value,
                                        w64_provenance,
                                        rep,
                                        origins,
                                    },
                                })
                            }
                            Err(e) => Err(PreparedItem::PrepFailed { name: pt.name.clone(), cat: RtCategory::NonRtCompute, f117_cap, skip_reason: None, why: format!("user data: {e}") }),
                        },
                        Err(e) => Err(PreparedItem::PrepFailed {
                            name: pt.name.clone(),
                            cat: RtCategory::NonRtCompute,
                            f117_cap,
                            skip_reason: None,
                            why: format!("no admitted translation: {e}"),
                        }),
                    }
                }
            };
            ready_slots[idx] = Some(resolved);
        }
    }

    let cells: Vec<std::sync::Mutex<Option<Result<PendingFixtures, PreparedItem>>>> = ready_slots.into_iter().map(std::sync::Mutex::new).collect();
    crate::gpu::parallel_map(&cells, |_, cell| match cell.lock().unwrap().take().unwrap() {
        Err(item) => item,
        Ok(PendingFixtures { name, spec, deriv_caps, prep }) => {
            let cat = prep.category();
            let rt_ok = [!cat.is_rt() || gpu_infos[0].has_ray_query, !cat.is_rt() || gpu_infos[1].has_ray_query];
            let run_rtx = rt_ok[0] && gpu_infos[0].check_compute_derivatives(deriv_caps).is_ok();
            let run_radv = rt_ok[1] && gpu_infos[1].check_compute_derivatives(deriv_caps).is_ok();
            let fixtures = if run_rtx || run_radv {
                spec.seeds
                    .iter()
                    .enumerate()
                    .map(|(variant, &seed)| match &prep {
                        PreparedReplacement::NativeVsReplacement { resources, w32, w32_provenance, w64, w64_provenance, rep, .. } => build_fixture_bound_with_provenance(
                            spec,
                            resources,
                            &[FixtureShader::V2(w32, w32_provenance), FixtureShader::V2(w64, w64_provenance)],
                            &[FixtureShader::External(rep)],
                            seed,
                            variant,
                        ),
                        PreparedReplacement::CrossGpuReplacement { resources, rep, .. } => build_fixture_with_provenance(spec, resources, &[FixtureShader::External(rep)], seed, variant),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            PreparedItem::Ready { name, spec, deriv_caps, prep, fixtures }
        }
    })
}

fn diff_prepared(item: PreparedItem, pair: &GpuPair, gpu_infos: &[&GpuInfo; 2], ledgers: &mut [GpuLedger; 2]) -> Vec<(String, Fate)> {
    let (name, spec, deriv_caps, prep, fixtures) = match item {
        PreparedItem::NonCompute { name, stage } => {
            for l in ledgers.iter_mut() {
                l.record(&name, RtCategory::NonComputeStage, false, ShaderOutcome::Skipped(SkipReason::NonComputeStage));
            }
            return vec![(name, Fate::Skipped(format!("{stage} stage: the corpus fixture dispatches compute only")))];
        }
        PreparedItem::LoadFailed { name, fate } => {
            let msg = match &fate {
                Fate::Failed(e) | Fate::Skipped(e) => e.as_str(),
                Fate::Judged(_) => "unexpected judgement",
            };
            for l in ledgers.iter_mut() {
                l.record(&name, RtCategory::NonRtCompute, false, ShaderOutcome::Failed { executed: false, reason: msg.into() });
            }
            return vec![(name, fate)];
        }
        PreparedItem::PrepFailed { name, cat, f117_cap, skip_reason, why } => {
            for l in ledgers.iter_mut() {
                let outcome = match skip_reason {
                    Some(reason) => ShaderOutcome::Skipped(reason),
                    None => ShaderOutcome::Failed { executed: false, reason: why.clone() },
                };
                l.record(&name, cat, f117_cap, outcome);
            }
            let fate = if skip_reason.is_some() { Fate::Skipped(why) } else { Fate::Failed(why) };
            return vec![(name, fate)];
        }
        PreparedItem::Ready { name, spec, deriv_caps, prep, fixtures } => (name, spec, deriv_caps, prep, fixtures),
    };
    let f117_cap = deriv_caps.any();
    let cat = prep.category();
    let rt_ok = [!cat.is_rt() || ledgers[0].has_ray_query, !cat.is_rt() || ledgers[1].has_ray_query];
    if cat.is_rt() && !rt_ok[0] && !rt_ok[1] {
        for l in ledgers.iter_mut() {
            l.record(&name, cat, f117_cap, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery)).origins = prep.origins().to_vec();
        }
        return vec![(name, Fate::Skipped("GPU lacks VK_KHR_ray_query + VK_KHR_acceleration_structure".into()))];
    }
    let deriv_err = [gpu_infos[0].check_compute_derivatives(deriv_caps).err(), gpu_infos[1].check_compute_derivatives(deriv_caps).err()];
    let run_rtx = rt_ok[0] && deriv_err[0].is_none();
    let run_radv = rt_ok[1] && deriv_err[1].is_none();
    if !run_rtx && !run_radv {
        let mut out = Vec::new();
        for g in 0..2 {
            if !rt_ok[g] {
                ledgers[g].record(&name, cat, f117_cap, ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery)).origins = prep.origins().to_vec();
            } else if let Some(err) = &deriv_err[g] {
                ledgers[g].record(&name, cat, f117_cap, ShaderOutcome::Failed { executed: false, reason: err.clone() }).origins = prep.origins().to_vec();
                out.push((name.clone(), Fate::Failed(err.clone())));
            }
        }
        return out;
    }
    let mut out = Vec::new();
    let mut per_gpu_seeds: [Vec<SeedVerdict>; 2] = [Vec::new(), Vec::new()];
    for g in 0..2 {
        if rt_ok[g]
            && let Some(err) = &deriv_err[g]
        {
            per_gpu_seeds[g].push(SeedVerdict::PreExecFailed(err.clone()));
            out.push((format!("{name} pre-dispatch"), Fate::Failed(err.clone())));
        }
    }
    let active_flags = [run_rtx, run_radv];
    for (&seed, built) in spec.seeds.iter().zip(fixtures) {
        let label = format!("{name} seed {seed}");
        let f = match built {
            Ok(f) => f,
            Err(e) => {
                let (fate, verdict) = classify_fixture_error(cat, &e);
                for g in 0..2 {
                    if active_flags[g] {
                        per_gpu_seeds[g].push(verdict.clone());
                    }
                }
                out.push((label, fate));
                continue;
            }
        };
        let runs = run_sides(&f, &prep, pair, active_flags);
        let judged = match &prep {
            PreparedReplacement::NativeVsReplacement { w64, rep, .. } => {
                let res = judge_replacement(spec, &f, &runs, run_rtx, run_radv).map(|mut j| {
                    j.lines.insert(0, format!("    mode: {cat:?}; groups {:?}; replacement LocalSize {:?} vs translation {:?}", f.groups, local_size(&rep.spirv), w64.workgroup_size));
                    j
                });
                res
            }
            PreparedReplacement::CrossGpuReplacement { rep, .. } => {
                let res = judge_cross_gpu_replacement(spec, &f, &runs, run_rtx, run_radv).map(|mut j| {
                    j.lines.insert(0, format!("    mode: {cat:?}; groups {:?}; replacement LocalSize {:?}", f.groups, local_size(&rep.spirv)));
                    j
                });
                res
            }
        };
        let mut dispatch_err: [Option<String>; 2] = [None, None];
        for (g, sides) in [(0usize, &[Side::TranslatedRtx32, Side::ReplacedRtx][..]), (1usize, &[Side::TranslatedRadv64, Side::ReplacedRadv][..])] {
            if !active_flags[g] {
                continue;
            }
            for side in sides {
                if let Some(list) = runs.get(side)
                    && let Some(Err(e)) = list.iter().find(|r| r.is_err())
                {
                    dispatch_err[g].get_or_insert_with(|| format!("{side:?}: {e}"));
                }
            }
        }
        let fate = match judged {
            Ok(j) => {
                for (g, verdict) in seed_verdicts_from_judgement(&j, active_flags, &dispatch_err).into_iter().enumerate() {
                    if let Some(v) = verdict {
                        per_gpu_seeds[g].push(v);
                    }
                }
                Fate::Judged(j)
            }
            Err(e) => {
                for g in 0..2 {
                    if !active_flags[g] {
                        continue;
                    }
                    if let Some(err) = &dispatch_err[g] {
                        per_gpu_seeds[g].push(SeedVerdict::DispatchFailed(err.clone()));
                    } else {
                        per_gpu_seeds[g].push(SeedVerdict::Executed { written: false, loop_cap: false, failed_reason: Some(e.clone()) });
                    }
                }
                Fate::Failed(format!("incomplete: {e}"))
            }
        };
        out.push((label, fate));
    }
    let both_rt_active = run_rtx && run_radv;
    for g in 0..2 {
        let outcome = if !rt_ok[g] {
            ShaderOutcome::Skipped(SkipReason::GpuLacksRayQuery)
        } else {
            classify_seed_outcomes(cat, both_rt_active, &per_gpu_seeds[g])
        };
        ledgers[g].record(&name, cat, f117_cap, outcome).origins = prep.origins().to_vec();
    }
    out
}

pub(crate) fn local_size(words: &[u32]) -> Option<[u32; 3]> {
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return None;
        }
        if words[i] & 0xffff == OP_EXECUTION_MODE && wc == 6 && words[i + 2] == EXEC_LOCAL_SIZE {
            return Some([words[i + 3], words[i + 4], words[i + 5]]);
        }
        i += wc;
    }
    None
}

fn fate_label(fate: &Fate) -> String {
    match fate {
        Fate::Skipped(why) => format!("SKIP {}", why.split(':').next().unwrap_or(why)),
        Fate::Failed(why) => format!("FAIL {why}"),
        Fate::Judged(j) => {
            let findings = j.findings();
            if findings.is_empty() && !j.any_written() {
                "NO WRITES (nothing verified)".into()
            } else if findings.is_empty() {
                "EXACT".into()
            } else {
                format!("{findings:?}")
            }
        }
    }
}

pub fn run_replacement_diff() {
    let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
    let only = std::env::var("VSV_ORACLE_REPLACE_ONLY").ok().map(|v| parse_only(&v).unwrap_or_else(|e| panic!("{e}")));
    let dir = replace_dir();
    let files = match list_replacements(&dir) {
        Ok(f) if !f.is_empty() => f,
        other => {
            assert!(!strict && only.is_none(), "no replacements in {} ({other:?})", dir.display());
            eprintln!("replace_diff: skipped, no replacements in {} ({other:?})", dir.display());
            return;
        }
    };
    let data = match std::fs::read(corpus_path()) {
        Ok(d) => d,
        Err(e) => {
            assert!(!strict, "VSV_ORACLE_REQUIRE_CORPUS=1: corpus: {e}");
            eprintln!("replace_diff: skipped, no corpus ({e})");
            return;
        }
    };
    let corpus = parse_corpus(data).unwrap_or_else(|e| panic!("corpus: {e}"));
    let devices: Vec<(DeviceId, GpuInfo)> = host()
        .gpus
        .iter()
        .enumerate()
        .map(|(index, g)| {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            (DeviceId { index, uuid: g.device_uuid(), name: g.info.name.clone() }, g.info.clone())
        })
        .collect();
    let pair = match select_pair(&devices) {
        Ok((pair, _)) => pair,
        Err(e) => {
            assert!(!strict && !env_on("VSV_ORACLE_REQUIRE_DUAL_GPU"), "replace_diff: {e}");
            eprintln!("replace_diff: skipped, {e}");
            return;
        }
    };
    let info_of = |d: &DeviceId| devices.iter().find(|(id, _)| id == d).map(|(_, info)| info.clone()).expect("selected GPU info");
    let (rtx_info, radv_info) = (info_of(&pair.rtx), info_of(&pair.radv));
    let expected_cohort = only.is_none().then_some(EXPECTED_RT_COHORT);
    let mut ledgers = [
        GpuLedger::new(rtx_info.label(), rtx_info.has_ray_query, true, expected_cohort),
        GpuLedger::new(radv_info.label(), radv_info.has_ray_query, true, expected_cohort),
    ];
    let gpu_infos = [&rtx_info, &radv_info];
    let selected: Vec<&ReplacementFile> = files.iter().filter(|rf| only.as_ref().is_none_or(|o| o.contains(&rf.hash))).collect();
    let mut failures = Vec::new();
    if let Some(only) = &only {
        let unmatched: Vec<String> = only.iter().filter(|h| !files.iter().any(|f| f.hash == **h)).map(|h| format!("{h:016x}")).collect();
        if !unmatched.is_empty() {
            failures.push(format!("VSV_ORACLE_REPLACE_ONLY names no file for {}", unmatched.join(" ")));
        }
    }
    eprintln!(
        "replace_diff: {} of {} replacement files in {} ({}); RTX {} (rt={}, deriv_khr={}, deriv_nv={}, deriv_q={}, deriv_l={}) and RADV {} (rt={}, deriv_khr={}, deriv_nv={}, deriv_q={}, deriv_l={}); {REPEATS} dispatches per side",
        selected.len(),
        files.len(),
        dir.display(),
        if let Some(c) = expected_cohort {
            format!("full {}/{}/{} cohort", c.host_vs_native, c.bvh_cross_gpu, c.standalone_cross_gpu)
        } else {
            "explicit subset".to_string()
        },
        pair.rtx,
        rtx_info.has_ray_query,
        rtx_info.has_khr_compute_derivatives,
        rtx_info.has_nv_compute_derivatives,
        rtx_info.has_compute_derivative_quads,
        rtx_info.has_compute_derivative_linear,
        pair.radv,
        radv_info.has_ray_query,
        radv_info.has_khr_compute_derivatives,
        radv_info.has_nv_compute_derivatives,
        radv_info.has_compute_derivative_quads,
        radv_info.has_compute_derivative_linear,
    );
    let _flush = host().flush_guard();
    let prepared = prepare_replacements_batch(&corpus, &selected, strict, pair.caps, &gpu_infos);
    prewarm_pipelines(&prepared, &pair);
    let mut outcomes = Vec::new();
    for item in prepared {
        for (label, fate) in diff_prepared(item, &pair, &gpu_infos, &mut ledgers) {
            let detail = match &fate {
                Fate::Skipped(why) => format!("SKIP {why}"),
                other => fate_label(other),
            };
            eprintln!("replace_diff {label}: {detail}");
            if let Fate::Judged(j) = &fate {
                for l in &j.lines {
                    eprintln!("{l}");
                }
            }
            outcomes.push((label, fate));
        }
    }
    let mut census = BTreeMap::<String, Vec<&str>>::new();
    for (label, fate) in &outcomes {
        census.entry(fate_label(fate)).or_default().push(label);
    }
    for (k, v) in &census {
        eprintln!("replace_diff census: {k}: {} [{}]", v.len(), v.join(", "));
    }
    for l in &ledgers {
        eprintln!("{}", l.format_line());
        for f in l.f113_failures() {
            eprintln!("  F113 [{}]: {f}", l.gpu_name);
        }
        for f in l.f117_failures() {
            eprintln!("  F117 [{}]: {f}", l.gpu_name);
        }
    }
    failures.extend(validate_run_ledgers(&ledgers));
    let active = outcomes.iter().filter(|(_, f)| matches!(f, Fate::Judged(j) if j.active())).count();
    eprintln!("replace_diff: {active} active comparisons of {} outcomes", outcomes.len());
    failures.extend(summarize(selected.len(), &outcomes, strict));
    assert!(failures.is_empty(), "replacement differential failed:\n{}", failures.join("\n"));
}
