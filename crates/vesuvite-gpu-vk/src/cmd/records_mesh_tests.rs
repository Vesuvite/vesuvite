//! Mesh and vertex pipelines with static samplers in the shape of the slow g-buffer list: one target set, many indirect draws, only push words changing, a pipeline change every 12.
//! Each picture is held against a model of the shaders on the CPU, which also shows what the comparison would catch, and those of linked and of whole pipelines byte for byte against each other.

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, DepthStencilDesc, ImageSrvDesc, PlacedSubresourceFootprint, RenderTargetBlendDesc, SamplerDesc,
    StaticSamplerDesc, SubresourceFootprint, TextureBarrier, TextureCopyLocation,
};

use super::*;

const WIDTH: u32 = 128;
const HEIGHT: u32 = 64;
const TILES: usize = 128;
/// As in `scene.glsl`.
const ROW: usize = 56;
const ROWS_SLOT: u32 = 301;
const IMAGES: u32 = 310;
/// The words of a row the model knows bit for bit; the samples follow as floats ([`samples_off`]).
const MODELLED: usize = 44;
const WRITTEN: usize = 52;
/// Where a row has what it read through set 0.
const SHOWN: usize = 3;
const UNTOUCHED: u32 = 0xEEEE_EEEE;
/// Draws of the slow list's shape, and how many share a pipeline.
const DRAWS: usize = 104;
const RUN: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Sampling {
    linear: bool,
    address: u32,
}

const WRAP: u32 = 1;
const MIRROR: u32 = 2;
const CLAMP: u32 = 3;
const BORDER: u32 = 4;
const fn point(address: u32) -> Sampling {
    Sampling { linear: false, address }
}
const fn linear(address: u32) -> Sampling {
    Sampling { linear: true, address }
}

/// Places 3 and 5 of set 0's samplers.
const HEAP: [Sampling; 2] = [linear(WRAP), point(MIRROR)];
const A: [Sampling; 2] = [point(WRAP), linear(MIRROR)];
const B: [Sampling; 2] = [linear(CLAMP), point(BORDER)];

/// A pipeline: the static samplers of the first and the pixel stage. A stage without any has fewer words too.
type Look = [Option<[Sampling; 2]>; 2];
/// The second has the first one's code and other samplers; the last two are made of stages the others have.
const LOOKS: [Look; 5] = [[Some(A), Some(B)], [Some(B), Some(A)], [None, None], [Some(A), None], [None, Some(B)]];

fn first_len(look: &Look) -> usize {
    if look[0].is_some() { 12 } else { 8 }
}

fn pixel_len(look: &Look) -> usize {
    if look[1].is_some() { 11 } else { 7 }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Words {
    host: [u32; 2],
    quad: u32,
    root: [u32; 4],
    first: [u32; 12],
    pixel: [u32; 11],
}

impl Words {
    fn new(tile: usize) -> Self {
        let word = |k: usize| ((tile as u32 + 1).wrapping_mul(0x9E37_79B1) ^ (k as u32 + 1).wrapping_mul(0x85EB_CA6B)).rotate_left(13);
        let mut first = std::array::from_fn(|k| word(10 + k));
        first[0] = tile as u32;
        Self {
            host: [word(0), word(1)],
            quad: [0xF, 0x6, 0xF, 0x9, 0x7][tile % 5],
            root: std::array::from_fn(|k| word(3 + k)),
            first,
            pixel: std::array::from_fn(|k| word(30 + k)),
        }
    }

    /// The push data. A place no stage reads holds junk, so that a wrong place shows.
    fn placed(&self, pixel_len: usize) -> [u32; WORDS] {
        let mut words = std::array::from_fn(|i| 0xBAD0_0000 | i as u32);
        words[..2].copy_from_slice(&self.host);
        words[8..20].copy_from_slice(&self.first);
        (words[2], words[3]) = (self.quad, 0);
        words[4..8].copy_from_slice(&self.root);
        words[WORDS - pixel_len..].copy_from_slice(&self.pixel[..pixel_len]);
        words
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Draw {
    look: usize,
    words: Words,
    /// Mesh groups or instances, each half a tile; many draws of the list are empty.
    parts: u32,
}

fn street() -> Vec<Draw> {
    (0..DRAWS).map(|i| Draw { look: i / RUN % LOOKS.len(), words: Words::new(i), parts: [1, 2, 0, 2, 1, 0, 2][i % 7] }).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    Mesh,
    Vertex,
    /// Mesh without a pixel stage, depth alone.
    MeshAlone,
}

/// What a list leaves behind.
#[derive(Clone, PartialEq)]
struct Picture {
    rows: Vec<[u32; ROW]>,
    colour: Vec<[u8; 4]>,
    numbers: Vec<[u32; 4]>,
    /// The bits of the floats.
    depth: Vec<u32>,
}

/// The first place where two pictures differ; of the rows, the first `words` words.
fn difference(a: &Picture, b: &Picture, words: usize) -> Option<String> {
    let row = a.rows.iter().zip(&b.rows).position(|(a, b)| a[..words] != b[..words]);
    if let Some(i) = row {
        let k = (0..words).find(|&k| a.rows[i][k] != b.rows[i][k])?;
        return Some(format!("row {i}, word {k}: {:#x} and {:#x}", a.rows[i][k], b.rows[i][k]));
    }
    fn texel<T: PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) -> Option<String> {
        assert_eq!(a.len(), b.len());
        let i = a.iter().zip(b).position(|(a, b)| a != b)?;
        Some(format!("{what} at {}, {}: {:x?} and {:x?}", i as u32 % WIDTH, i as u32 / WIDTH, a[i], b[i]))
    }
    texel("colour", &a.colour, &b.colour).or_else(|| texel("numbers", &a.numbers, &b.numbers)).or_else(|| texel("depth", &a.depth, &b.depth))
}

/// More than the card's filter weights, of 8 bits, can move a sample here, and less than half of a quarter, which [`quarters`] would round away.
const SAMPLE_OFF: f32 = 1.0 / 16.0;

/// The first sample of `got` that is not the one of `want`; both agree on which rows were written.
fn samples_off(got: &[u32; ROW], want: &[u32; ROW]) -> Option<String> {
    (MODELLED..WRITTEN).find_map(|k| {
        let [a, b] = [got[k], want[k]].map(f32::from_bits);
        // A row nobody wrote has the same bits in both. A NaN is off.
        let near = got[k] == want[k] || (a - b).abs() <= SAMPLE_OFF;
        (!near).then(|| format!("word {k}: {a} and {b}"))
    })
}

/// Something that goes wrong at one draw.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slip {
    None,
    /// The card still holds the words of the draw before.
    OldWords,
    OldPixelWords,
    /// The static samplers of the pipeline before are still bound.
    OldSamplers,
    SwappedSets,
    HeapForStatic,
    NoMask,
    Lost,
}

/// One texel of image `image`, which is 4x4.
fn texel(image: u32, x: u32, y: u32) -> f32 {
    (x + 4 * y + 16 * image) as f32
}

/// What `by` shows of `image` at `at` in texels, as the card's rules have it.
fn sampled(by: Sampling, image: u32, at: [f32; 2]) -> f32 {
    let place = |i: i32| match by.address {
        WRAP => Some(i.rem_euclid(4)),
        MIRROR => Some(i.rem_euclid(8)).map(|i| if i < 4 { i } else { 7 - i }),
        CLAMP => Some(i.clamp(0, 3)),
        _ => (0..4).contains(&i).then_some(i),
    };
    let read = |x: i32, y: i32| place(x).zip(place(y)).map_or(1.0, |(x, y)| texel(image, x as u32, y as u32));
    if !by.linear {
        return read(at[0].floor() as i32, at[1].floor() as i32);
    }
    let [(x, u), (y, v)] = at.map(|a| ((a - 0.5).floor() as i32, (a - 0.5).rem_euclid(1.0)));
    let row = |y| read(x, y) * (1.0 - u) + read(x + 1, y) * u;
    row(y) * (1.0 - v) + row(y + 1) * v
}

const FIRST_AT: [f32; 2] = [5.25, -0.75];
const PIXEL_AT: [f32; 2] = [-0.75, 5.25];

fn four(statics: Option<[Sampling; 2]>, word: u32, at: [f32; 2]) -> [f32; 4] {
    let by = |by: Sampling| sampled(by, word & 1, at);
    let [a, b] = statics.map_or([0.0; 2], |s| s.map(by));
    [a, b, by(HEAP[0]), by(HEAP[1])]
}

fn quarters(s: [f32; 4]) -> [u32; 4] {
    s.map(|s| (s * 4.0) as u32)
}

/// `scene.glsl`'s `write_row`.
fn row(w: &Words, first: &[u32; 12], pixel: &[u32; 11], samples: [[f32; 4]; 2]) -> [u32; ROW] {
    let mut row = [UNTOUCHED; ROW];
    row[..4].copy_from_slice(&[w.host[0], w.host[1], w.quad, 0]);
    row[4..8].copy_from_slice(&w.root);
    row[8..12].copy_from_slice(&w.root);
    row[12..24].copy_from_slice(first);
    row[24..35].copy_from_slice(pixel);
    for (i, s) in samples.into_iter().enumerate() {
        row[36 + 4 * i..40 + 4 * i].copy_from_slice(&quarters(s));
        row[44 + 4 * i..48 + 4 * i].copy_from_slice(&s.map(f32::to_bits));
    }
    row
}

fn cut<const N: usize>(words: &[u32; N], len: usize) -> [u32; N] {
    std::array::from_fn(|i| if i < len { words[i] } else { 0 })
}

/// What `draws` must leave, with `slip` at draw `at`, and the colour of tile `cleared` cleared again.
fn model(stage: Stage, draws: &[Draw], cleared: Option<usize>, (slip, at): (Slip, usize)) -> Picture {
    let area = (WIDTH * HEIGHT) as usize;
    let mut out = Picture { rows: vec![[UNTOUCHED; ROW]; TILES], colour: vec![[0; 4]; area], numbers: vec![[0; 4]; area], depth: vec![1f32.to_bits(); area] };
    for (i, draw) in draws.iter().enumerate() {
        let (mut w, mut look) = (draw.words, LOOKS[draw.look]);
        let (full_first, full_pixel) = (first_len(&look), pixel_len(&look));
        match slip {
            _ if i != at => {}
            Slip::None => {}
            Slip::OldWords => w = draws[i - 1].words,
            Slip::OldPixelWords => w.pixel = draws[i - 1].words.pixel,
            Slip::OldSamplers => {
                let old = draws[..i].iter().rev().find(|d| d.look != draw.look).map_or(look, |d| LOOKS[d.look]);
                look = std::array::from_fn(|s| look[s].map(|own| old[s].unwrap_or(own)));
            }
            Slip::SwappedSets if look.iter().all(Option::is_some) => look.reverse(),
            Slip::SwappedSets => {}
            Slip::HeapForStatic => look = look.map(|s| s.map(|_| HEAP)),
            Slip::NoMask => w.quad = 0xF,
            Slip::Lost => continue,
        }
        let (first, pixel) = (cut(&w.first, full_first), cut(&w.pixel, full_pixel));
        let tile = first[0].min(TILES as u32 - 1);
        let samples = [four(look[0], first[1], FIRST_AT), four(look[1], pixel[1], PIXEL_AT)];
        let [of_first, of_pixel] = samples.map(quarters);
        let depth = ((first[2] & 127) * 128 + of_first[0]) as f32 / 16384.0;
        for part in 0..draw.parts {
            for (x, y) in (0..32).map(|i| (tile % 16 * 8 + part * 4 + i % 4, tile / 16 * 8 + i / 4)) {
                let texel = (y * WIDTH + x) as usize;
                if stage != Stage::MeshAlone {
                    if w.quad >> (x & 1 | (y & 1) << 1) & 1 == 0 {
                        continue;
                    }
                    out.rows[tile as usize] = row(&w, &first, &pixel, samples);
                    out.colour[texel] = [of_pixel[0], of_pixel[1], of_first[0], of_first[1]].map(|q| q as u8);
                    out.numbers[texel] = [pixel[0], first[3], w.root[3], first[0]];
                }
                out.depth[texel] = depth.to_bits();
            }
        }
    }
    for tile in cleared {
        (0..64).for_each(|i| out.colour[(tile / 16 * 8 + i / 8) * WIDTH as usize + tile % 16 * 8 + i % 8] = [0; 4]);
    }
    out
}

const RIGHT: (Slip, usize) = (Slip::None, 0);

#[test]
fn every_slip_of_one_draw_shows() {
    let draws = street();
    assert_eq!(draws.iter().filter(|d| d.parts > 0).count(), 74, "the others are empty");
    for stage in [Stage::Mesh, Stage::Vertex, Stage::MeshAlone] {
        let right = model(stage, &draws, None, RIGHT);
        let shows = |slip, at| difference(&right, &model(stage, &draws, None, (slip, at)), MODELLED).is_some();
        let alone = stage == Stage::MeshAlone;
        for at in (1..DRAWS).filter(|&at| draws[at].parts > 0) {
            let look = LOOKS[draws[at].look];
            for slip in [Slip::OldWords, Slip::Lost] {
                assert!(shows(slip, at), "{stage:?}: {slip:?} at {at}");
            }
            assert_eq!(shows(Slip::OldPixelWords, at), !alone);
            assert_eq!(shows(Slip::NoMask, at), !alone && draws[at].words.quad != 0xF);
            assert_eq!(shows(Slip::HeapForStatic, at), look[0].is_some() || (!alone && look[1].is_some()), "{stage:?} at {at}");
            assert_eq!(shows(Slip::SwappedSets, at), look[0].is_some() && look[1].is_some(), "{stage:?} at {at}");
            assert_eq!(shows(Slip::OldSamplers, at), draws[at].look == 1, "{stage:?} at {at}: only here the pipeline before has others in the same set");
        }
    }
}

#[test]
fn every_sampler_of_a_stage_shows_a_value_of_its_own() {
    for look in LOOKS {
        for (statics, at) in look.into_iter().zip([FIRST_AT, PIXEL_AT]) {
            for image in 0..2 {
                let own = quarters(four(statics, image, at));
                let from = if statics.is_some() { 0 } else { 2 };
                (from..4).for_each(|i| assert!(!own[from..i].contains(&own[i]), "{own:?}"));
            }
        }
    }
    assert_eq!(quarters(four(Some(A), 0, FIRST_AT)), [52, 13, 47, 8], "worked out by hand");
    assert_eq!(quarters(four(Some(B), 0, PIXEL_AT)), [48, 4, 23, 32]);
    assert_eq!(four(Some(A), 0, FIRST_AT), [13.0, 3.25, 11.75, 2.0]);
    assert_eq!(four(Some(B), 0, PIXEL_AT), [12.0, 1.0, 5.75, 8.0]);
}

/// A sample a tenth beside the right one has the same quarters: only the floats tell.
#[test]
fn a_sample_a_little_beside_the_right_one_shows() {
    let w = Words::new(3);
    let right = [four(Some(A), 0, FIRST_AT), four(Some(B), 0, PIXEL_AT)];
    let of = |samples| row(&w, &w.first, &w.pixel, samples);
    assert_eq!(samples_off(&of(right), &of(right)), None);
    for (stage, i) in (0..8).map(|n| (n / 4, n % 4)) {
        for (by, shows) in [(1.0 / 64.0, false), (0.1, true), (f32::NAN, true)] {
            let mut other = right;
            other[stage][i] += by;
            assert_eq!(samples_off(&of(other), &of(right)).is_some(), shows, "stage {stage}, sample {i}, {by} beside");
        }
    }
    assert!(samples_off(&[UNTOUCHED; ROW], &of(right)).is_some());
}

macro_rules! scene {
    ($name:literal) => {
        &include_bytes!(concat!("records_shaders/scene_records.", $name, ".spv"))[..]
    };
    (plain $name:literal) => {
        &include_bytes!(concat!("records_shaders/scene_plain_records.", $name, ".spv"))[..]
    };
}

fn statics(of: Option<[Sampling; 2]>) -> Vec<StaticSamplerDesc> {
    let desc = |(by, register): (Sampling, u32)| StaticSamplerDesc {
        filter: if by.linear { 0x15 } else { 0 },
        address_u: by.address,
        address_v: by.address,
        address_w: by.address,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register: register,
        register_space: 0,
        shader_visibility: 0,
    };
    of.into_iter().flat_map(|s| [desc((s[0], 0)), desc((s[1], 3))]).collect()
}

fn pipeline(stage: Stage, look: &Look) -> GraphicsPipelineDesc {
    let mut desc = graphics(RECORDS, &[], None);
    let pick = |full: &'static [u8], plain: &'static [u8], of: usize| if look[of].is_some() { full } else { plain };
    (desc.vs, desc.ms) = match stage {
        Stage::Vertex => (Some(code(ShaderStage::Vertex, pick(scene!("vert"), scene!(plain "vert"), 0))), None),
        Stage::Mesh | Stage::MeshAlone => (None, Some(code(ShaderStage::Mesh, pick(scene!("mesh"), scene!(plain "mesh"), 0)))),
    };
    desc.stage0_schema.static_samplers = statics(look[0]);
    desc.rt_formats = RtFormatArray::default();
    if stage != Stage::MeshAlone {
        desc.ps = Some(code(ShaderStage::Pixel, pick(scene!("frag"), scene!(plain "frag"), 1)));
        desc.ps_schema.static_samplers = statics(look[1]);
        desc.rt_formats.num_render_targets = 2;
        desc.rt_formats.rt_formats[..2].copy_from_slice(&[DxgiFormat::R8G8B8A8_UNORM, DxgiFormat::R32G32B32A32_UINT]);
        desc.blend.render_target = [RenderTargetBlendDesc { render_target_write_mask: 15, ..Default::default() }; 8];
    }
    desc.dsv_format = DxgiFormat::D32_FLOAT;
    desc.depth_stencil.base = DepthStencilDesc { depth_enable: 1, depth_write_mask: 1, depth_func: 4, ..Default::default() };
    desc
}

/// The rig with the scene's images and samplers in the final set 0.
struct Scene {
    rig: Rig,
    rows: BufferId,
    /// For mesh and for vertex draws.
    calls: [CmdSigHandle; 2],
}

impl Scene {
    fn new() -> Option<Self> {
        let rig = Rig::new()?;
        let b = &rig.backend;
        if b.test_device().ext_mesh_shader.is_none() {
            skip("the device has no mesh shaders");
            return None;
        }
        let bytes = (TILES * ROW * 4) as u32;
        let rows = b.create_buffer(MemoryKind::ReadBack, MemoryPool::Bind, u64::from(bytes), true, false).expect("rows");
        assert_eq!(b.write_final_buffer(ROWS_SLOT, b.buffer_gpu_address(rows), u64::from(bytes)), ViewWrite::Written);
        for i in 0..2 {
            let image = image_of(b, 4, 4, DxgiFormat::R32_FLOAT, 0);
            let from = b.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 1024, false, false).expect("upload");
            let at = b.buffer_mapped_ptr(from).expect("mapped").cast::<f32>();
            // SAFETY: four rows of 256 bytes, mapped and new.
            (0..16).for_each(|t| unsafe { at.add((t / 4 * 64 + t % 4) as usize).write(texel(i, t % 4, t / 4)) });
            b.cmd_copy_texture_region(rig.cmd, &TextureCopyLocation::SubresourceIndex { image, subresource: 0 }, [0; 3], &footprint(from, DxgiFormat::R32_FLOAT, 4, 4, 256), None);
            b.cmd_barrier(rig.cmd, &[], &[barrier(image, [BarrierSync::COPY, BarrierSync::ALL_SHADING], [BarrierAccess::COPY_DEST, BarrierAccess::SHADER_RESOURCE], [BarrierLayout::COPY_DEST, BarrierLayout::SHADER_RESOURCE])], &[]);
            let view = ImageSrvDesc { format: DxgiFormat::R32_FLOAT, dimension: 4, mip_levels: 1, array_size: 1, ..Default::default() };
            assert_eq!(b.write_srv_image_checked(rig.set, IMAGES + i, image, &view), ViewWrite::Written);
        }
        for (by, place) in HEAP.into_iter().zip([3, 5]) {
            let desc = SamplerDesc {
                filter: if by.linear { 0x15 } else { 0 },
                address_u: by.address,
                address_v: by.address,
                address_w: by.address,
                mip_lod_bias: 0.0,
                max_anisotropy: 1,
                comparison_func: 1,
                border_color: [1.0; 4],
                min_lod: 0.0,
                max_lod: f32::MAX,
            };
            assert_eq!(b.write_sampler_checked(rig.set, place, &desc), ViewWrite::Written);
        }
        let calls = [(IndirectKind::DispatchMesh, 12), (IndirectKind::Draw, 16)].map(|(kind, stride)| b.create_command_signature(kind, stride).expect("signature"));
        rig.run_list(rig.cmd);
        Some(Self { rig, rows, calls })
    }

    fn pipelines(&self, stage: Stage) -> [PipelineId; LOOKS.len()] {
        LOOKS.map(|look| self.rig.backend.create_graphics_pipeline(&pipeline(stage, &look)).expect("pipeline"))
    }

    fn upload<T: Copy>(&self, all: &[T]) -> BufferId {
        let b = &self.rig.backend;
        let id = b.create_buffer(MemoryKind::Upload, MemoryPool::Bind, size_of_val(all) as u64, true, false).expect("buffer");
        // SAFETY: the buffer is mapped, new and as long as `all`.
        unsafe { b.buffer_mapped_ptr(id).expect("mapped").cast::<T>().copy_from_nonoverlapping(all.as_ptr(), all.len()) };
        id
    }

    fn clear_rows(&self) {
        // SAFETY: the buffer is mapped, as long as this, and no list runs.
        unsafe { self.rig.backend.buffer_mapped_ptr(self.rows).expect("mapped").cast::<[u32; ROW]>().copy_from_nonoverlapping([[UNTOUCHED; ROW]; TILES].as_ptr(), TILES) };
    }

    /// The rows, each checked for what it read through set 0, which is then taken out.
    fn read_rows(&self) -> Vec<[u32; ROW]> {
        let rows = self.rig.backend.buffer_mapped_ptr(self.rows).expect("mapped").cast_const().cast::<[u32; ROW]>();
        // SAFETY: the card is done, and the buffer holds `TILES` rows.
        let mut rows: Vec<_> = (0..TILES).map(|i| unsafe { rows.add(i).read_volatile() }).collect();
        for (i, row) in rows.iter_mut().enumerate().filter(|(_, row)| row[SHOWN] != UNTOUCHED) {
            assert_eq!(row[SHOWN], IN_FINAL, "row {i}: set 0");
            row[SHOWN] = 0;
        }
        rows
    }

    /// One list with every draw; `ours`: with passes of our own in between.
    fn play(&self, stage: Stage, made: &[PipelineId; LOOKS.len()], draws: &[Draw], ours: bool) -> Picture {
        let b = &self.rig.backend;
        self.clear_rows();
        let vertex = stage == Stage::Vertex;
        let args: Vec<_> = draws.iter().map(|d| if vertex { [6, d.parts, 0, 0] } else { [d.parts, 1, 1, 0] }).collect();
        let args = self.upload(&args);
        let cmd = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
        let formats = [DxgiFormat::R8G8B8A8_UNORM, DxgiFormat::R32G32B32A32_UINT, DxgiFormat::D32_FLOAT];
        let images = [0, 1, 2].map(|i| image_of(b, WIDTH, HEIGHT, formats[i], if i == 2 { 2 } else { 1 }));
        let targets = [0, 1].map(|i| (images[i], RtvDesc { format: formats[i], dimension: 4, ..Default::default() }));
        let depth = DsvDesc { format: formats[2], dimension: 3, ..Default::default() };
        targets.iter().for_each(|(image, view)| b.cmd_clear_rtv(cmd, *image, view, [0.0; 4], &[]));
        b.cmd_clear_dsv(cmd, images[2], &depth, 1, 1.0, 0, &[]);
        b.cmd_set_render_targets(cmd, if stage == Stage::MeshAlone { &[] } else { &targets }, Some((images[2], depth)));
        b.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: WIDTH as f32, height: HEIGHT as f32, min_depth: 0.0, max_depth: 1.0 }]);
        b.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: WIDTH as i32, bottom: HEIGHT as i32 }]);
        b.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
        let mut bound = None;
        for (i, draw) in draws.iter().enumerate() {
            if ours {
                self.pass_of_ours(cmd, i, targets[0]);
            }
            let look = &LOOKS[draw.look];
            let words = draw.words.placed(pixel_len(look));
            // Only a change names the pipeline, also after a pass of ours.
            let named = (bound.replace(draw.look) != Some(draw.look)).then(|| made[draw.look]);
            let pixel = if stage == Stage::MeshAlone { 64..64 } else { 64 - pixel_len(look) as u8..64 };
            b.cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline: named, push: &words, first: 0..8 + first_len(look) as u8, pixel }).expect("bind");
            assert!(b.cmd_execute_indirect_checked(cmd, self.calls[usize::from(vertex)], 1, args, i as u64 * 16, None), "draw {i}");
        }
        let texel = [4, 16, 4];
        let back = [0, 1, 2].map(|i| {
            let pitch = WIDTH * texel[i];
            let to = b.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, u64::from(pitch * HEIGHT), false, false).expect("buffer");
            b.cmd_barrier(cmd, &[], &[barrier(images[i], [BarrierSync::ALL, BarrierSync::COPY], [BarrierAccess::COMMON, BarrierAccess::COPY_SOURCE], [BarrierLayout::COMMON, BarrierLayout::COPY_SOURCE])], &[]);
            b.cmd_copy_texture_region(cmd, &footprint(to, formats[i], WIDTH, HEIGHT, pitch), [0; 3], &TextureCopyLocation::SubresourceIndex { image: images[i], subresource: 0 }, None);
            to
        });
        self.rig.run_list(cmd);
        fn texels<T: Copy>(b: &VulkanBackend, id: BufferId) -> Vec<T> {
            let at = b.buffer_mapped_ptr(id).expect("mapped").cast_const().cast::<T>();
            // SAFETY: the card is done, and the buffer holds the picture in texels of this size.
            (0..(WIDTH * HEIGHT) as usize).map(|i| unsafe { at.add(i).read_volatile() }).collect()
        }
        Picture { rows: self.read_rows(), colour: texels(b, back[0]), numbers: texels(b, back[1]), depth: texels(b, back[2]) }
    }

    /// Before draw 30 a depth extract, before 55 a clear inside the pass, before 80 one of another image; all inside a run of one pipeline.
    fn pass_of_ours(&self, cmd: CmdListHandle, before: usize, (target, view): (ImageId, RtvDesc)) {
        let b = &self.rig.backend;
        match before {
            30 => {
                let (from, to) = (image(b, DxgiFormat::D32_FLOAT_S8X24_UINT, 2), image(b, DxgiFormat::D32_FLOAT, 2));
                for (image, format, planes) in [(from, DxgiFormat::D32_FLOAT_S8X24_UINT, 3), (to, DxgiFormat::D32_FLOAT, 1)] {
                    b.cmd_clear_dsv(cmd, image, &DsvDesc { format, dimension: 3, ..Default::default() }, planes, 0.5, 0, &[]);
                }
                let extracts = crate::shaders::depth_extract_dispatches();
                b.cmd_copy_image_whole(cmd, to, from);
                assert!(crate::shaders::depth_extract_dispatches() > extracts, "the copy must take our draw");
            }
            55 => {
                let (x, y) = ((CLEARED % 16 * 8) as i32, (CLEARED / 16 * 8) as i32);
                b.cmd_clear_rtv(cmd, target, &view, [0.0; 4], &[Rect { left: x, top: y, right: x + 8, bottom: y + 8 }]);
            }
            80 => b.cmd_clear_rtv(cmd, self.rig.target, &view, [1.0; 4], &[]),
            _ => {}
        }
    }
}

/// The tile whose colour the pass before draw 55 clears again.
const CLEARED: usize = 20;

pub(super) fn barrier(image: ImageId, sync: [BarrierSync; 2], access: [BarrierAccess; 2], layout: [BarrierLayout; 2]) -> TextureBarrier {
    TextureBarrier { sync: sync.map(|s| s.0), access: access.map(|a| a.0), layout: layout.map(|l| l.0), image, sub: [0; 6], discard: false }
}

pub(super) fn footprint(buffer: BufferId, format: DxgiFormat, width: u32, height: u32, row_pitch: u32) -> TextureCopyLocation {
    TextureCopyLocation::PlacedFootprint { buffer, footprint: PlacedSubresourceFootprint { offset: 0, footprint: SubresourceFootprint { format, width, height, depth: 1, row_pitch } } }
}

fn same(what: &str, got: &Picture, want: &Picture, words: usize) {
    if let Some(difference) = difference(got, want, words) {
        panic!("{what}: {difference}");
    }
}

/// `got` against the model: all of it bit for bit, but the samples as floats.
fn as_modelled(what: &str, got: &Picture, model: &Picture) {
    same(what, got, model, MODELLED);
    if let Some((i, off)) = got.rows.iter().zip(&model.rows).enumerate().find_map(|(i, (got, want))| Some((i, samples_off(got, want)?))) {
        panic!("{what}: samples of row {i}, {off}");
    }
}

/// The slow list's shape, with and without passes of ours, from linked libraries and from whole pipelines.
fn all_ways(scene: &Scene, stage: Stage) {
    let (draws, made) = (street(), scene.pipelines(stage));
    let models = [None, Some(CLEARED)].map(|cleared| model(stage, &draws, cleared, RIGHT));
    let mut linked = Vec::new();
    for whole in [false, true] {
        if whole {
            for (&id, look) in made.iter().zip(LOOKS.iter()) {
                scene.rig.backend.cmd_manager().pipelines.compile_optimized(id, &pipeline(stage, look)).expect("a whole pipeline");
            }
        }
        for (ours, model) in [false, true].into_iter().zip(&models) {
            let got = scene.play(stage, &made, &draws, ours);
            as_modelled(&format!("the model (whole pipelines: {whole}, passes of ours: {ours})"), &got, model);
            if whole {
                same(&format!("whole and linked pipelines, passes of ours: {ours}"), &got, &linked[usize::from(ours)], WRITTEN);
            } else {
                linked.push(got);
            }
        }
    }
}

#[test]
fn mesh_and_pixel_libraries_see_their_own_words_whoever_the_partner_is() {
    let Some(scene) = Scene::new() else { return };
    let b = &scene.rig.backend;
    let libraries = || b.cmd_manager().pipelines.gpl_lib_counts();
    let start = libraries();
    let made = LOOKS.map(|look| b.create_graphics_pipeline(&pipeline(Stage::Mesh, &look)).expect("pipeline"));
    if b.test_device().has_gpl {
        let end = libraries();
        assert_eq!((end.0 - start.0, end.1 - start.1), (3, 3), "five pairs of three mesh and three pixel libraries");
    }
    let draws: Vec<_> = (0..LOOKS.len() * 2).map(|i| Draw { look: i % LOOKS.len(), words: Words::new(i), parts: 2 }).collect();
    let got = scene.play(Stage::Mesh, &made, &draws, false);
    as_modelled("linked pairs and the model", &got, &model(Stage::Mesh, &draws, None, RIGHT));
}

#[test]
fn a_list_of_indirect_mesh_draws_leaves_the_bytes_of_the_model() {
    let Some(scene) = Scene::new() else { return };
    all_ways(&scene, Stage::Mesh);
}

#[test]
fn a_list_of_indirect_vertex_draws_leaves_the_bytes_of_the_model() {
    let Some(scene) = Scene::new() else { return };
    all_ways(&scene, Stage::Vertex);
}

#[test]
fn mesh_draws_without_a_pixel_stage_leave_the_depth_of_the_model() {
    let Some(scene) = Scene::new() else { return };
    all_ways(&scene, Stage::MeshAlone);
}

#[test]
fn static_samplers_of_compute_stay_right_between_pipelines() {
    let Some(scene) = Scene::new() else { return };
    let b = &scene.rig.backend;
    let made = [A, B].map(|own| {
        let mut desc = compute(RECORDS, scene!("comp"));
        desc.schema.static_samplers = statics(Some(own));
        b.create_compute_pipeline(&desc).expect("pipeline")
    });
    let own = |i: usize| i / 3 % 2;
    scene.clear_rows();
    let cmd = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let all: Vec<_> = (0..24).map(Words::new).collect();
    for (i, words) in all.iter().enumerate() {
        b.cmd_bind_records(cmd, &RecordsBind { compute: true, pipeline: Some(made[own(i)]), push: &words.placed(11), first: 0..64, pixel: 64..64 }).expect("bind");
        b.cmd_dispatch(cmd, 1, 1, 1);
    }
    scene.rig.run_list(cmd);
    for (i, got) in scene.read_rows().iter().enumerate() {
        let want = all.get(i).map_or([UNTOUCHED; ROW], |w| row(w, &w.first, &w.pixel, [four(Some([A, B][own(i)]), w.first[1], FIRST_AT), [0.0; 4]]));
        assert_eq!(got[..MODELLED], want[..MODELLED], "dispatch {i}");
        assert_eq!(samples_off(got, &want), None, "dispatch {i}");
    }
}

#[test]
#[ignore = "timing; that profile leaves this crate unoptimized: CARGO_PROFILE_GPU_TEST_OPT_LEVEL=2 CARGO_PROFILE_GPU_TEST_DEBUG_ASSERTIONS=false, -- --ignored --nocapture"]
fn what_one_bind_of_a_mesh_pipeline_costs() {
    let Some(scene) = Scene::new() else { return };
    let b = &scene.rig.backend;
    let mgr = b.cmd_manager();
    let cmd = b.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let made = |desc: &GraphicsPipelineDesc| b.create_graphics_pipeline(desc).expect("pipeline");
    let first = pipeline(Stage::Mesh, &LOOKS[0]);
    let (one, twin) = (made(&first), made(&GraphicsPipelineDesc { quad_mask: Some(1), ..first.clone() }));
    let other = made(&pipeline(Stage::Mesh, &LOOKS[1]));
    let words = [0, 1].map(|i| Words::new(i).placed(11));
    let step = |pipeline: Option<PipelineId>, i: u32| {
        b.cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline, push: &words[i as usize % 2], first: 0..20, pixel: 53..64 }).expect("bind");
        mgr.with_slot_mut(cmd, |slot| mgr.flush_gfx_push(slot)).expect("live");
    };
    step(Some(one), 0);
    let lines = [
        ("mesh, same pipeline, all words", ns_each(|i| step(None, i))),
        ("mesh, another pipeline, same static samplers, all words", ns_each(|i| step(Some([one, twin][i as usize % 2]), i))),
        ("mesh, another pipeline, other static samplers, all words", ns_each(|i| step(Some([one, other][i as usize % 2]), i))),
    ];
    for (what, (median, best)) in lines {
        eprintln!("{what}: {median} ns, best {best} ns");
    }
}
