use super::{HALF_STEP, run};
use crate::ResourceType;
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::host::HostModule;
use crate::v2::ir::{
    Address, CvtOp, DescKind, EffectId, ExecMask, FpHelperKind, FpOp, FxMap, HandleKey, HostOp, HostTexel, ImageDim,
    ImageOp, ImageShape, IntOp, IntRound, LaneOp, LodMode, MemAccess, MemFlags, MemOp, MemSpace, Op, ResourceProvenance,
    SampleKind, Scalar, SysValue, Ty, ValueId, Width,
};
use crate::v2::opt::post::{PostCtx, fp_lower, lower_desc, seal_mem_meta};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, lds_store, options, paired};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

/// Wrap on every axis, point XY and mip filters, LOD 0 to 12, `TRUNC_COORD` clear: the title's literal point sampler.
const POINT: [u32; 4] = [0, 0xc00 << 12, 1 << 26, 0];
const TRUNC: [u32; 4] = [1 << 27, POINT[1], POINT[2], 0];
const UNNORMALIZED: [u32; 4] = [1 << 15, POINT[1], POINT[2], 0];
const LINEAR: [u32; 4] = [0, POINT[1], POINT[2] | 1 << 20 | 1 << 22, 0];
const MAG_LINEAR: [u32; 4] = [0, POINT[1], POINT[2] | 1 << 20, 0];
const ANISO: [u32; 4] = [0, POINT[1], POINT[2] | 2 << 20 | 2 << 22, 0];
const POINT_NO_MIPS: [u32; 4] = [0, POINT[1] | 0x300, 0, 0];
const POINT_MIN_LOD_2: [u32; 4] = [0, POINT[1] | 0x200, POINT[2], 0];

const D1: ImageShape = ImageShape { dim: ImageDim::D1, arrayed: false, msaa: false };
const D2: ImageShape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
const D2_ARRAY: ImageShape = ImageShape { arrayed: true, ..D2 };
const D3: ImageShape = ImageShape { dim: ImageDim::D3, ..D2 };
const CUBE: ImageShape = ImageShape { dim: ImageDim::Cube, ..D2 };

const PLAIN_LZ: ImageOp = ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false };

/// One compute block that samples; coordinate and LOD leaves are named so `Eval` can bind them.
struct Shader {
    b: Build,
    coords: Vec<ValueId>,
    lod: ValueId,
}

#[derive(Clone, Copy)]
enum S {
    Literal([u32; 4]),
    Heap,
}

impl Shader {
    fn new(guest: Width) -> Self {
        let mut b = Build::cs(guest, [64, 1, 1]);
        b.m.lds_bytes = 1024;
        let mut leaf = |k| {
            let id = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(k)));
            b.value(0, Ty::F32, Op::Bitcast(id))
        };
        let coords = vec![leaf(0), leaf(1), leaf(2)];
        let lod = leaf(0);
        Self { b, coords, lod }
    }

    fn image(&mut self, shape: ImageShape) -> ValueId {
        let index = self.b.value(0, Ty::U32, Op::Bits(5));
        let heap = ResourceProvenance::Heap { index, kind: ResourceType::Srv };
        self.b.value(0, Ty::Desc(DescKind::Image(shape)), Op::Descriptor(heap))
    }

    fn sample(&mut self, image: ValueId, op: ImageOp, sampler: S, coords: Vec<ValueId>, lod: Option<ValueId>) -> ValueId {
        let src = match sampler {
            S::Literal(words) => ResourceProvenance::ImmediateSampler(words),
            S::Heap => {
                let index = self.b.value(0, Ty::U32, Op::Bits(1));
                ResourceProvenance::Heap { index, kind: ResourceType::Sampler }
            }
        };
        let sampler = self.b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(src));
        let compare = matches!(op, ImageOp::Sample { kind: SampleKind::Compare, .. }).then_some(self.lod);
        let gradients = match op {
            ImageOp::Sample { lod: LodMode::Grad, .. } => vec![self.coords[0]; 4],
            _ => Vec::new(),
        };
        self.b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Image(op),
                space: MemSpace::Image,
                descriptor: Some(image),
                sampler: Some(sampler),
                address: Address::Image { coords, offset: None, bias: None, compare, lod, gradients },
                data: args(&[]),
                result: Some(Ty::V(Scalar::F32, 4)),
                format: None,
                dmask: 15,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        })
    }

    fn lowered(self) -> HostModule {
        self.b.m.verify().unwrap();
        let mut host = HostModule {
            module: self.b.m,
            width: Width::W32,
            model: WaveModel::Native(Width::W32),
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        };
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        b.effect(0, |a| lds_store(a, lid, lid));
        b.m.lds_bytes = 128;
        let opts = options(caps(Width::W32, true));
        let plan = WavePlan::seal(Wave.lower(b.m, opts.clone()).unwrap());
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, host.module.values.len());
        let ctx = ctx.with_options(&opts);
        seal_mem_meta::run(&mut host, &ctx).unwrap();
        fp_lower::run(&mut host, &ctx).unwrap();
        lower_desc::run(&mut host, &ctx).unwrap();
        run(&mut host, &ctx).unwrap();
        host.verify().unwrap();
        host
    }
}

fn coords_of(host: &HostModule, sample: ValueId) -> &[ValueId] {
    match &host.module.values[sample.index()].op {
        Op::Mem(a) => match &a.address {
            Address::Image { coords, .. } => coords,
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

/// A view's base extents (layers in `layers`) and level count; all zero for a null view.
#[derive(Clone, Copy)]
struct View {
    extent: [u32; 3],
    layers: u32,
    levels: u32,
}

impl View {
    const NULL: Self = Self { extent: [0; 3], layers: 0, levels: 0 };

    fn flat(w: u32, h: u32) -> Self {
        Self { extent: [w, h, 1], layers: 1, levels: 1 }
    }
}

struct Eval<'a> {
    host: &'a HostModule,
    leaves: Vec<(ValueId, u32)>,
    view: View,
}

impl Eval<'_> {
    fn f32(&self, v: ValueId) -> f32 {
        f32::from_bits(self.word(v, 0))
    }

    /// Word `at` of `v`'s value, over the ops the pass emits.
    fn word(&self, v: ValueId, at: u8) -> u32 {
        if let Some(&(_, bits)) = self.leaves.iter().find(|&&(id, _)| id == v) {
            return bits;
        }
        let u = |x: ValueId| self.word(x, 0);
        match &self.host.module.values[v.index()].op {
            Op::Bits(k) => *k as u32,
            Op::Bitcast(x) => u(*x),
            Op::Extract { value, index } => self.word(*value, *index),
            Op::Int(op, a) => {
                let &[a, b] = a.as_slice() else { panic!("{op:?}") };
                match op {
                    IntOp::Max { signed: false } => u(a).max(u(b)),
                    IntOp::Min { signed: false } => u(a).min(u(b)),
                    IntOp::Sub => u(a).wrapping_sub(u(b)),
                    _ => panic!("{op:?}"),
                }
            }
            Op::Cvt(CvtOp::FromInt { signed: false }, a, _) => (u(a.as_slice()[0]) as f32).to_bits(),
            Op::Cvt(CvtOp::ToInt { signed: false, round: IntRound::Trunc }, a, _) => self.f32(a.as_slice()[0]) as u32,
            Op::Fp(op, a, _) => {
                let x: Vec<f32> = a.as_slice().iter().map(|&a| self.f32(a)).collect();
                let r = match op {
                    FpOp::Add => x[0] + x[1],
                    FpOp::Mul => x[0] * x[1],
                    FpOp::Rcp => 1.0 / x[0],
                    _ => panic!("{op:?}"),
                };
                r.to_bits()
            }
            Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args }) => {
                let h = u(args.as_slice()[0]);
                assert!((0x0400..0x7c00).contains(&h), "a normal positive half");
                (h << 13) + (112 << 23)
            }
            Op::Host(HostOp::ImageLevels { .. }) => self.view.levels,
            Op::Host(HostOp::ImageExtent { image, level }) => {
                let shape = self.host.module.sampled_mip_image(*image).unwrap();
                if at >= shape.extents() {
                    return self.view.layers;
                }
                let base = self.view.extent[usize::from(at)];
                let level = u(*level);
                assert!(level == 0 || level < self.view.levels, "level {level} of {}", self.view.levels);
                if base == 0 { 0 } else { (base >> level).max(1) }
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The texel RDNA2 reads: `u * W` rounded to 8 fraction bits, then floored.
fn guest_texel(u: f32, w: u32) -> f64 {
    ((f64::from(u) * f64::from(w) * 256.0 + 0.5).floor() / 256.0).floor()
}

/// The texel a truncating host point sampler reads.
fn host_texel(u: f32, w: u32) -> f64 {
    ((f64::from(u) * f64::from(w) * 256.0).floor() / 256.0).floor()
}

fn below(u: f32, ulps: u32) -> f32 {
    f32::from_bits(u.to_bits() - ulps)
}

#[test]
fn shifted_point_coordinates_read_the_texel_rounding_hardware_reads() {
    let mut s = Shader::new(Width::W32);
    let (x, y) = (s.coords[0], s.coords[1]);
    let image = s.image(D2);
    let m = s.sample(image, PLAIN_LZ, S::Literal(POINT), vec![x, y], None);
    let host = s.lowered();
    let moved = coords_of(&host, m).to_vec();
    let mut fixed = 0;
    for w in [1, 1024, 2560, 16384] {
        let h = 1440;
        let mut us = Vec::new();
        for k in 1..=w {
            let edge = k as f32 / w as f32;
            us.extend([edge, below(edge, 1), below(edge, 2), below(edge, 3), below(edge, 4)]);
            us.push(((f64::from(k) - 1.0 / 256.0) / f64::from(w)) as f32);
            us.push(((f64::from(k) - 0.5) / f64::from(w)) as f32);
        }
        // A 1024-wide pass sampling this view hits every edge of the ratio from both sides.
        us.extend((1..=1024).flat_map(|p| [p as f32 * (1.0 / 1024.0), below(p as f32 * (1.0 / 1024.0), 1)]));
        for u in us {
            let e = Eval { host: &host, leaves: vec![(x, u.to_bits()), (y, u.to_bits())], view: View::flat(w, h) };
            let (ux, uy) = (e.f32(moved[0]), e.f32(moved[1]));
            let want = guest_texel(u, w);
            assert_eq!(host_texel(ux, w), want, "W={w} u={u:e} {:#x}", u.to_bits());
            if (f64::from(u) * f64::from(h) * 256.0).fract() != 0.5 {
                assert_eq!(host_texel(uy, h), guest_texel(u, h), "H={h} u={u:e}");
            }
            fixed += u32::from(host_texel(u, w) != want);
        }
    }
    assert!(fixed > 1000, "only {fixed} coordinates needed the shift");
}

#[test]
fn every_point_sample_kind_and_lod_mode_is_shifted() {
    for kind in [SampleKind::Plain, SampleKind::Compare] {
        for lod in [LodMode::Zero, LodMode::Lod, LodMode::Implicit, LodMode::Bias, LodMode::Grad] {
            let mut s = Shader::new(Width::W32);
            let (x, y, l) = (s.coords[0], s.coords[1], s.lod);
            let image = s.image(D2);
            let op = ImageOp::Sample { kind, lod, clamp: false };
            let m = s.sample(image, op, S::Literal(POINT), vec![x, y], (lod == LodMode::Lod).then_some(l));
            let host = s.lowered();
            let e = Eval { host: &host, leaves: vec![(x, 0), (y, 0), (l, 0)], view: View::flat(64, 256) };
            let got: Vec<f32> = coords_of(&host, m).iter().map(|&c| e.f32(c)).collect();
            assert_eq!(got, [HALF_STEP / 64.0, HALF_STEP / 256.0], "{kind:?} {lod:?}");
        }
    }
}

#[test]
fn samples_the_hardware_does_not_round_keep_their_coordinates() {
    let gather = ImageOp::Gather4 { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false };
    for (what, op, sampler, shape) in [
        ("linear", PLAIN_LZ, S::Literal(LINEAR), D2),
        ("linear magnification", PLAIN_LZ, S::Literal(MAG_LINEAR), D2),
        ("anisotropic", PLAIN_LZ, S::Literal(ANISO), D2),
        ("TRUNC_COORD", PLAIN_LZ, S::Literal(TRUNC), D2),
        ("unnormalized", PLAIN_LZ, S::Literal(UNNORMALIZED), D2),
        ("heap sampler", PLAIN_LZ, S::Heap, D2),
        ("gather", gather, S::Literal(POINT), D2),
        ("cube", PLAIN_LZ, S::Literal(POINT), CUBE),
    ] {
        let mut s = Shader::new(Width::W32);
        let coords = s.coords[..if shape == CUBE { 3 } else { 2 }].to_vec();
        let image = s.image(shape);
        let m = s.sample(image, op, sampler, coords.clone(), None);
        let host = s.lowered();
        assert_eq!(coords_of(&host, m), coords, "{what}");
        let queried = host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::ImageExtent { .. })));
        assert!(!queried, "{what}: a size query without a shift");
    }
}

#[test]
fn only_spatial_axes_move_each_by_its_own_extent() {
    let view = View { extent: [128, 32, 8], layers: 6, levels: 1 };
    for (shape, extents) in [(D1, &[128.0f32][..]), (D2, &[128.0, 32.0]), (D2_ARRAY, &[128.0, 32.0]), (D3, &[128.0, 32.0, 8.0])] {
        let mut s = Shader::new(Width::W32);
        let coords = s.coords[..extents.len() + usize::from(shape.arrayed)].to_vec();
        let image = s.image(shape);
        let m = s.sample(image, PLAIN_LZ, S::Literal(POINT), coords.clone(), None);
        let host = s.lowered();
        let e = Eval { host: &host, leaves: coords.iter().map(|&c| (c, 0)).collect(), view };
        let moved = coords_of(&host, m);
        for (axis, w) in extents.iter().enumerate() {
            assert_eq!(e.f32(moved[axis]), HALF_STEP / w, "{shape:?} axis {axis}");
        }
        assert_eq!(moved[extents.len()..], coords[extents.len()..], "{shape:?}: the array layer");
    }
}

#[test]
fn null_views_and_non_finite_coordinates_stay_well_defined() {
    let mut s = Shader::new(Width::W32);
    let (x, y, l) = (s.coords[0], s.coords[1], s.lod);
    let image = s.image(D2);
    let op = ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false };
    let m = s.sample(image, op, S::Literal(POINT), vec![x, y], Some(l));
    let host = s.lowered();
    let moved = coords_of(&host, m)[0];
    let at = |u: f32, lod: f32, view| {
        Eval { host: &host, leaves: vec![(x, u.to_bits()), (y, 0), (l, lod.to_bits())], view }.f32(moved)
    };
    for lod in [0.0, 3.0, f32::NAN, f32::INFINITY] {
        assert_eq!(at(0.25, lod, View::NULL), 0.25 + HALF_STEP);
    }
    for view in [View::NULL, View::flat(2560, 1440)] {
        assert!(at(f32::NAN, 0.0, view).is_nan());
        assert_eq!(at(f32::INFINITY, 0.0, view), f32::INFINITY);
        assert_eq!(at(f32::NEG_INFINITY, 0.0, view), f32::NEG_INFINITY);
    }
    assert!((HALF_STEP / 16384.0).is_normal(), "FTZ32 keeps the smallest shift");
}

#[test]
fn the_shift_uses_the_extent_of_the_level_the_sample_reads() {
    let view = View { extent: [1024, 1024, 1], layers: 1, levels: 11 };
    let level_read = |sampler: [u32; 4], mode: LodMode, lod: f32, constant: bool| {
        let mut s = Shader::new(Width::W32);
        let (x, y) = (s.coords[0], s.coords[1]);
        let l = if constant { s.b.value(0, Ty::F32, Op::Bits(u64::from(lod.to_bits()))) } else { s.lod };
        let image = s.image(D2);
        let op = ImageOp::Sample { kind: SampleKind::Plain, lod: mode, clamp: false };
        let m = s.sample(image, op, S::Literal(sampler), vec![x, y], (mode == LodMode::Lod).then_some(l));
        let host = s.lowered();
        let e = Eval { host: &host, leaves: vec![(x, 0), (y, 0), (s_lod(&host, l), lod.to_bits())], view };
        (HALF_STEP / e.f32(coords_of(&host, m)[0])).log2().round() as i32
    };
    let extent = |level: u32| 10 - level as i32;
    for (lod, level) in [(-3.0, 0), (0.0, 0), (0.4, 0), (0.6, 1), (1.4, 1), (6.75, 7), (9.6, 10), (40.0, 10), (f32::NAN, 0)] {
        assert_eq!(level_read(POINT, LodMode::Lod, lod, false), extent(level), "lod {lod}");
        if !lod.is_nan() {
            assert_eq!(level_read(POINT, LodMode::Lod, lod, true), extent(level), "constant lod {lod}");
        }
        assert_eq!(level_read(POINT_MIN_LOD_2, LodMode::Lod, lod, false), extent(level.max(2)), "MIN_LOD 2, lod {lod}");
        assert_eq!(level_read(POINT_NO_MIPS, LodMode::Lod, lod, false), extent(0), "no mip filter, lod {lod}");
    }
    for mode in [LodMode::Zero, LodMode::Implicit, LodMode::Bias, LodMode::Grad] {
        assert_eq!(level_read(POINT, mode, 0.0, false), extent(0), "{mode:?}");
        assert_eq!(level_read(POINT_MIN_LOD_2, mode, 0.0, false), extent(2), "{mode:?} above MIN_LOD");
    }
}

/// A constant LOD has no leaf to bind.
fn s_lod(host: &HostModule, l: ValueId) -> ValueId {
    match host.module.values[l.index()].op {
        Op::Bits(_) => ValueId(u32::MAX),
        _ => l,
    }
}

#[test]
fn samples_of_one_view_share_their_shift() {
    let mut s = Shader::new(Width::W32);
    let (x, y, z) = (s.coords[0], s.coords[1], s.coords[2]);
    let image = s.image(D2);
    let a = s.sample(image, PLAIN_LZ, S::Literal(POINT), vec![x, y], None);
    let b = s.sample(image, PLAIN_LZ, S::Literal(POINT), vec![z, y], None);
    let host = s.lowered();
    let shift = |c: ValueId| match &host.module.values[c.index()].op {
        Op::Fp(FpOp::Add, a, _) => a.as_slice()[1],
        other => panic!("{other:?}"),
    };
    let (a, b) = (coords_of(&host, a), coords_of(&host, b));
    assert_eq!(shift(a[0]), shift(b[0]));
    assert_eq!(a[1], b[1], "an equal coordinate moves once");
}

#[test]
fn a16_coordinates_widen_before_they_move() {
    let mut s = Shader::new(Width::W32);
    let raw = s.b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let pair = s.b.value(0, Ty::F16X2, Op::Bitcast(raw));
    let half = s.b.value(0, Ty::F16, Op::Extract { value: pair, index: 0 });
    let image = s.image(D2);
    let m = s.sample(image, PLAIN_LZ, S::Literal(POINT), vec![half, half], None);
    let host = s.lowered();
    let e = Eval { host: &host, leaves: vec![(half, 0x3800)], view: View::flat(256, 256) };
    assert_eq!(e.f32(coords_of(&host, m)[0]), 0.5 + HALF_STEP / 256.0);
}

#[test]
fn a_shifted_module_emits_valid_spirv_native_and_as_lane_pairs() {
    if !crate::spirv_val::is_available_for("vulkan1.3") {
        eprintln!("skipped: no spirv-val for vulkan1.3");
        return;
    }
    for guest in [Width::W32, Width::W64] {
        let mut s = Shader::new(guest);
        let (x, y, z, l) = (s.coords[0], s.coords[1], s.coords[2], s.lod);
        let lod = ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false };
        let compare = ImageOp::Sample { kind: SampleKind::Compare, lod: LodMode::Zero, clamp: false };
        let mut samples = Vec::new();
        for (shape, coords) in [(D1, vec![x]), (D2, vec![x, y]), (D2_ARRAY, vec![x, y, z]), (D3, vec![x, y, z])] {
            let image = s.image(shape);
            samples.push(s.sample(image, PLAIN_LZ, S::Literal(POINT), coords.clone(), None));
            samples.push(s.sample(image, lod, S::Literal(POINT), coords.clone(), Some(l)));
            if shape == D2 {
                samples.push(s.sample(image, compare, S::Literal(POINT), coords, None));
            }
        }
        let lane = s.b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let two = s.b.value(0, Ty::U32, Op::Bits(2));
        let at = s.b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        // A cross-lane read keeps the wave64 guest whole, so its halves stay paired.
        let first = s.b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
        s.b.effect(0, |a| lds_store(a, at, first));
        for &m in &samples {
            let t = s.b.value(0, Ty::V(Scalar::F32, 4), Op::Loaded(EffectId(m)));
            let r = s.b.value(0, Ty::F32, Op::Extract { value: t, index: 0 });
            let r = s.b.value(0, Ty::U32, Op::Bitcast(r));
            s.b.effect(0, |a| lds_store(a, at, r));
        }
        s.b.m.verify().unwrap();
        let plan = WavePlan::seal(Wave.lower(s.b.m, paired(caps(Width::W32, true))).unwrap());
        let queries = plan.host().module.values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::ImageExtent { .. })));
        assert!(queries.count() > 0, "{guest:?}: no sample was shifted");
        assert_eq!(plan.execution().model == WaveModel::LanePairs, guest == Width::W64);
        plan.emit(&Emitter).unwrap_or_else(|e| panic!("{guest:?}: {e:?}"));
    }
}

#[test]
fn a_size_query_needs_a_sampled_image_handle() {
    for (ty, ok) in [(Ty::V(Scalar::U32, 2), true), (Ty::U32, false)] {
        let mut s = Shader::new(Width::W32);
        let slot = s.b.value(0, Ty::U32, Op::Bits(5));
        let key = |storage| HandleKey::Image {
            dim: ImageDim::D2,
            arrayed: false,
            msaa: false,
            depth: false,
            texel: HostTexel::Float,
            storage,
        };
        let handle = Ty::Desc(DescKind::Image(D2));
        let sampled = s.b.value(0, handle, Op::Host(HostOp::BindHandle { slot, key: key(false) }));
        let storage = s.b.value(0, handle, Op::Host(HostOp::BindHandle { slot, key: key(true) }));
        let q = s.b.value(0, ty, Op::Host(HostOp::ImageExtent { image: sampled, level: slot }));
        assert_eq!(s.b.m.verify().is_ok(), ok, "{ty:?}");
        s.b.m.values[q.index()].op = Op::Host(HostOp::ImageExtent { image: storage, level: slot });
        assert!(s.b.m.verify().is_err(), "a storage view has no levels to query");
    }
}
