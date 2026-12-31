use super::*;
use super::super::super::Emitter;
use super::super::super::super::schedule::{EffectKind, Lanes};
use super::super::super::types::op;
use crate::ResourceType;

pub(super) fn lds_store(after: u32, address: u32, data: u32) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op: MemOp::Store,
        space: MemSpace::Lds,
        descriptor: None,
        sampler: None,
        address: Address::Lds { address: ValueId(address), offsets: [0, 0] },
        data: Args::new(&[ValueId(data)]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

/// Wave64 `ds_write_b16` of `0xbeef` at byte `2 * lane`, then of `lane`'s low half at byte `256 + 2 * lane`; `2 * lane` is `lane << 1` when `private`, else the unproven `lane + lane`.
fn subword_pairs(private: bool) -> WavePlan {
    let u16t = Ty::S(Scalar::U16);
    let twice = match private {
        true => Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(4)])),
        false => Op::Int(IntOp::And, Args::new(&[ValueId(3), ValueId(4)])),
    };
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(1)),
        value(Ty::U32, twice),
        value(u16t, Op::Bits(0xbeef)),
        value(Ty::Effect, lds_store(1, 5, 6)),
        value(Ty::U32, Op::Bits(256)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(5), ValueId(8)]))),
        value(Ty::U16X2, Op::Bitcast(ValueId(3))),
        value(u16t, Op::Extract { value: ValueId(10), index: 0 }),
        value(Ty::Effect, lds_store(7, 9, 11)),
    ]);
    lane_pairs_with(values, |m| m.lds_bytes = 1024)
}

fn byte_access(op: MemOp, after: u32, offset: u32, data: &[u32], result: Option<Ty>) -> Op {
    match access(op, after, offset, data, result) {
        Op::Mem(mut a) => {
            a.flags.byte = true;
            Op::Mem(a)
        }
        _ => unreachable!(),
    }
}

/// Wave64 `x = buf.u8[lane + 1]; buf.u8[lane + 256] = x` through a root UAV.
fn byte_pairs() -> WavePlan {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(1)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(4)]))),
        value(Ty::Effect, byte_access(MemOp::Load, 1, 5, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::U32, Op::Bits(256)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(8)]))),
        value(Ty::Effect, byte_access(MemOp::Store, 6, 9, &[7], None)),
    ]);
    lane_pairs(values)
}

/// fuzz `oracle_indexed_strided_buffers`: a byte load reads its dword and extracts `(word >> 8 * (byte & 3)) & 0xff`;
/// a byte store is an atomic AND/OR pair on `0xff << 8 * (byte & 3)`, so neighbouring byte stores never clobber.
#[test]
fn paired_byte_buffer_accesses_load_one_dword_and_store_through_relaxed_atomics() {
    use super::super::super::super::host::SliceOwner;
    let p = byte_pairs();
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let kinds: Vec<_> = out
        .paired_effects
        .iter()
        .map(|b| (b.step.lanes, owner_of(&p, b.step.value), matches!(b.kind, EffectKind::SubwordStore { .. }), b.words.len()))
        .collect();
    assert_eq!(
        kinds,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), false, 1),
            (Lanes::Native, Some(SliceOwner::Slice(1)), false, 1),
            (Lanes::Native, Some(SliceOwner::Slice(0)), true, 0),
            (Lanes::Native, Some(SliceOwner::Slice(1)), true, 0),
        ]
    );
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value);
    }
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let konst = |k: u32| all.iter().any(|(o, a)| *o == op::CONSTANT && a.get(2) == Some(&k));
    assert!(konst(0xff), "the byte mask");
    checked_and_valid(&p, &out);
}

#[test]
fn paired_sub_dword_lds_stores_bind_their_two_relaxed_atomics() {
    use super::super::super::super::host::SliceOwner;
    let shared = subword_pairs(false);
    assert_eq!(shared.route().pairs.as_ref().unwrap().stores, [ValueId(7), ValueId(12)], "F510: unproven fields serialize");
    let p = subword_pairs(true);
    assert!(p.route().pairs.as_ref().unwrap().stores.is_empty(), "lane-private fields store per lane");
    let out = Emitter.encode(&p).unwrap();
    let kinds: Vec<_> = out
        .paired_effects
        .iter()
        .map(|b| (b.step.lanes, owner_of(&p, b.step.value), matches!(b.kind, EffectKind::SubwordStore { .. }), b.words.len()))
        .collect();
    assert_eq!(
        kinds,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), true, 0),
            (Lanes::Native, Some(SliceOwner::Slice(1)), true, 0),
            (Lanes::Native, Some(SliceOwner::Slice(0)), true, 0),
            (Lanes::Native, Some(SliceOwner::Slice(1)), true, 0),
        ]
    );
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value);
    }
    checked_and_valid(&p, &out);
    let tamper = |at: usize, f: &dyn Fn(&mut EffectKind, EffectKind)| {
        let mut out = Emitter.encode(&p).unwrap();
        let other = out.paired_effects[at ^ 1].kind;
        f(&mut out.paired_effects[at].kind, other);
        p.check_emission(&out).is_err()
    };
    let swap: &dyn Fn(&mut EffectKind, EffectKind) = &|k, _| {
        if let EffectKind::SubwordStore { keep, placed, .. } = k {
            std::mem::swap(keep, placed);
        }
    };
    assert!(tamper(0, swap), "the kept mask is the AND's operand, the placed bits the OR's");
    assert!(tamper(1, &|k, low| *k = low), "the high half never binds the low half's atomics");
    let repoint: &dyn Fn(&mut EffectKind, EffectKind) = &|k, _| {
        if let EffectKind::SubwordStore { pointer, keep, .. } = k {
            *pointer = *keep;
        }
    };
    assert!(tamper(2, repoint), "both atomics address the bound pointer");
    let mut whole = Emitter.encode(&p).unwrap();
    whole.paired_effects[0].kind = EffectKind::Store;
    assert!(p.check_emission(&whole).is_err(), "a 16-bit store never binds as whole dwords");
}

/// RDNA2 `v_cubeid/sc/tc/ma_f32` from the ISA: major axis z, then y, then x on ties.
fn rdna2_cube(x: f32, y: f32, z: f32) -> (f32, f32, f32, f32) {
    if z.abs() >= x.abs() && z.abs() >= y.abs() {
        let neg = z < 0.0;
        (if neg { 5.0 } else { 4.0 }, if neg { -x } else { x }, -y, 2.0 * z)
    } else if y.abs() >= x.abs() {
        let neg = y < 0.0;
        (if neg { 3.0 } else { 2.0 }, x, if neg { -z } else { z }, 2.0 * y)
    } else {
        let neg = x < 0.0;
        (if neg { 1.0 } else { 0.0 }, if neg { z } else { -z }, -y, 2.0 * x)
    }
}

#[test]
fn cube_face_coordinates_map_back_to_the_rdna2_direction() {
    let dirs = [
        [0.9, 0.2, -0.3],
        [-0.8, -0.5, 0.1],
        [0.3, 0.7, -0.6],
        [-0.4, -0.9, 0.2],
        [0.1, -0.2, 0.95],
        [-0.6, 0.3, -0.85],
        [0.5, 0.5, 0.5],
    ];
    for [x, y, z] in dirs {
        let (face, sc, tc, ma) = rdna2_cube(x, y, z);
        let r = 1.0 / ma.abs();
        let (s, t) = (sc * r + 1.5, tc * r + 1.5);
        for slice in [0.0f32, 3.0] {
            let packed = slice * 8.0 + face;
            let layer = (packed * 0.125).floor();
            let f = (packed - layer * 8.0) as usize;
            let (u, v) = (2.0 * s - 3.0, 2.0 * t - 3.0);
            let term = |t: super::super::image_coords::CubeTerm| match t {
                super::super::image_coords::CubeTerm::One => 1.0,
                super::super::image_coords::CubeTerm::MinusOne => -1.0,
                super::super::image_coords::CubeTerm::U => u,
                super::super::image_coords::CubeTerm::NegU => -u,
                super::super::image_coords::CubeTerm::V => v,
                super::super::image_coords::CubeTerm::NegV => -v,
            };
            let d = super::super::image_coords::CUBE_DIRECTION.map(|row| term(row[f]));
            let major = x.abs().max(y.abs()).max(z.abs());
            for (got, want) in d.iter().zip([x, y, z]) {
                assert!((got - want / major).abs() < 1e-5, "{:?} face {face}: {d:?}", [x, y, z]);
            }
            assert_eq!(layer, slice);
        }
    }
}

/// Face-space gradients through `CUBE_DIRECTION` with the major terms zeroed equal the in-face change of the
/// unit-cube direction, the derivative Vulkan projects back to `(ds, dt)` on the same face.
#[test]
fn cube_face_gradients_map_to_direction_gradients() {
    let dirs: [[f32; 3]; 6] =
        [[0.9, 0.2, -0.3], [-0.8, -0.5, 0.1], [0.3, 0.7, -0.6], [-0.4, -0.9, 0.2], [0.1, -0.2, 0.95], [-0.6, 0.3, -0.85]];
    let face_st = |[x, y, z]: [f32; 3]| {
        let (face, sc, tc, ma) = rdna2_cube(x, y, z);
        let r = 1.0 / ma.abs();
        (face as usize, sc * r + 1.5, tc * r + 1.5)
    };
    for d in dirs {
        let major = d.iter().fold(0f32, |m, c| m.max(c.abs()));
        let axis = d.iter().position(|c| c.abs() == major).unwrap();
        let step: [f32; 3] = std::array::from_fn(|k| if k == axis { 0.0 } else { 0.01 * (k as f32 + 1.0) * major });
        let moved: [f32; 3] = std::array::from_fn(|k| d[k] + step[k]);
        let ((f0, s0, t0), (f1, s1, t1)) = (face_st(d), face_st(moved));
        assert_eq!(f0, f1);
        let (da, db) = (2.0 * (s1 - s0), 2.0 * (t1 - t0));
        let term = |t: super::super::image_coords::CubeTerm| match t {
            super::super::image_coords::CubeTerm::One | super::super::image_coords::CubeTerm::MinusOne => 0.0,
            super::super::image_coords::CubeTerm::U => da,
            super::super::image_coords::CubeTerm::NegU => -da,
            super::super::image_coords::CubeTerm::V => db,
            super::super::image_coords::CubeTerm::NegV => -db,
        };
        let g = super::super::image_coords::CUBE_DIRECTION.map(|row| term(row[f0]));
        for (got, want) in g.iter().zip(step) {
            assert!((got - want / major).abs() < 1e-5, "{d:?} face {f0}: {g:?} vs {step:?}");
        }
    }
}

/// A wave32 `image_sample_lz` of a heap cube SRV (arrayed when `arrayed`) at face coordinates `(1.25, 1.75, face)`.
fn cube_sample(arrayed: bool, face: u32) -> WavePlan {
    cube_sample_with(arrayed, face, LodMode::Zero, false)
}

/// `cube_sample` at `lod`, with face gradients `(ds, dt)` per axis when `Grad`, and a texel offset when `offset`.
fn cube_sample_with(arrayed: bool, face: u32, lod: LodMode, offset: bool) -> WavePlan {
    let cube = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::Cube, arrayed, msaa: false }));
    let texel = Ty::V(Scalar::F32, 4);
    let zero = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod, clamp: false });
    let f = |x: f32| Op::Bits(u64::from(x.to_bits()));
    let mut sample = image_access(zero, 1, 5, Some(6), [7, 8], &[], Some(texel));
    if let Op::Mem(a) = &mut sample
        && let Address::Image { coords, gradients, offset: o, .. } = &mut a.address
    {
        coords.push(ValueId(9));
        if lod == LodMode::Grad {
            *gradients = (10..14).map(ValueId).collect();
        }
        if offset {
            *o = Some(ValueId(3));
        }
    }
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::U32, Op::Bits(5)),
        value(Ty::U32, Op::Bits(2)),
        value(cube, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(3), kind: ResourceType::Srv })),
        value(Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler(CLAMP))),
        value(Ty::F32, f(1.25)),
        value(Ty::F32, f(1.75)),
        value(Ty::F32, f(face as f32)),
    ];
    values.extend([0.01f32, -0.02, 0.03, 0.005].map(|g| value(Ty::F32, f(g))));
    values.push(value(Ty::Effect, sample));
    compute_with(values, |_, _, _| {})
}

#[test]
fn cube_samples_take_face_gradients_but_refuse_a_texel_offset() {
    for arrayed in [false, true] {
        let p = cube_sample_with(arrayed, if arrayed { 8 + 4 } else { 1 }, LodMode::Grad, false);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("arrayed={arrayed}: {e:?}"));
        let (w, mut at, mut grad) = (&out.words, 5, false);
        while at < w.len() {
            let n = (w[at] >> 16) as usize;
            grad |= w[at] & 0xffff == 88 && n > 5 && w[at + 5] & 0x4 != 0;
            at += n.max(1);
        }
        assert!(grad, "arrayed={arrayed}: an OpImageSampleExplicitLod with Grad");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            p.emit(&Emitter).unwrap_or_else(|e| panic!("arrayed={arrayed}: {e:?}"));
        }
        let p = cube_sample_with(arrayed, 2, LodMode::Zero, true);
        let err = Emitter.encode(&p).err().map(|e| format!("{e:?}")).unwrap_or_default();
        assert!(err.contains("cube sampling with a texel offset"), "arrayed={arrayed}: {err}");
    }
}

#[test]
fn cube_and_cube_array_samples_take_a_direction_from_face_coordinates() {
    for arrayed in [false, true] {
        let p = cube_sample(arrayed, if arrayed { 8 * 2 + 3 } else { 3 });
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("arrayed={arrayed}: {e:?}"));
        let words = &out.words;
        let has_cube_image = words.windows(9).any(|w| w[0] == (9 << 16 | 25) && w[3] == 3 && w[5] == u32::from(arrayed));
        assert!(has_cube_image, "arrayed={arrayed}: a Cube image type");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            p.emit(&Emitter).unwrap_or_else(|e| panic!("arrayed={arrayed}: {e:?}"));
        }
    }
}

/// A wave32 pixel shader exporting `image_get_lod` of a heap `dim` SRV at `(1.25, 1.75[, z])`.
fn pixel_lod_query(dim: ImageDim, arrayed: bool, z: Option<f32>) -> WavePlan {
    use super::super::super::super::wave::{Wave, build::{Build, caps, export, options}};
    let mut b = Build::ps(Width::W32);
    let image = Ty::Desc(DescKind::Image(ImageShape { dim, arrayed, msaa: false }));
    let texel = Ty::V(Scalar::F32, 4);
    let index = b.value(0, Ty::U32, Op::Bits(5));
    let desc = b.value(0, image, Op::Descriptor(ResourceProvenance::Heap { index, kind: ResourceType::Srv }));
    let sampler = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler(CLAMP)));
    let mut float = |x: f32| b.value(0, Ty::F32, Op::Bits(u64::from(x.to_bits())));
    let (s, t) = (float(1.25), float(1.75));
    let z = z.map(float);
    let query = b.effect(0, |after| {
        let mut q = image_access(MemOp::Image(ImageOp::GetLod), after.0.0, desc.0, Some(sampler.0), [s.0, t.0], &[], Some(texel));
        if let Op::Mem(a) = &mut q
            && let Address::Image { coords, .. } = &mut a.address
        {
            coords.extend(z);
        }
        q
    });
    let lods = b.value(0, texel, Op::Loaded(EffectId(query)));
    let clamped = b.value(0, Ty::F32, Op::Extract { value: lods, index: 0 });
    let word = b.value(0, Ty::U32, Op::Bitcast(clamped));
    b.effect(0, |after| export(after, word));
    b.m.verify().unwrap();
    let mut opts = options(caps(Width::W32, true));
    opts.disable_opt = true;
    WavePlan::seal(Wave.lower(b.m, opts).unwrap_or_else(|e| panic!("{dim:?} arrayed={arrayed}: {e:?}")))
}

/// The components of constant-fed coordinate `id`, evaluated from its defining instructions.
fn coordinate_bits(all: &[(u16, Vec<u32>)], id: u32) -> Vec<u32> {
    const EVALUATED: [u16; 10] = [
        op::CONSTANT, op::F_MUL, op::F_SUB, op::F_NEGATE, op::CONVERT_F_TO_U, op::I_EQUAL, op::SELECT, op::BITCAST, op::EXT_INST,
        op::COMPOSITE_CONSTRUCT,
    ];
    let (code, a) = all
        .iter()
        .find(|(o, a)| EVALUATED.contains(o) && a[1] == id)
        .unwrap_or_else(|| panic!("%{id} is not computed from the constant coordinates"));
    if *code == op::COMPOSITE_CONSTRUCT {
        return a[2..].iter().flat_map(|&x| coordinate_bits(all, x)).collect();
    }
    let bits = |k: usize| coordinate_bits(all, a[k])[0];
    let f = |k: usize| f32::from_bits(bits(k));
    vec![match *code {
        op::CONSTANT => a[2],
        op::F_MUL => (f(2) * f(3)).to_bits(),
        op::F_SUB => (f(2) - f(3)).to_bits(),
        op::F_NEGATE => (-f(2)).to_bits(),
        op::CONVERT_F_TO_U => f(2) as u32,
        op::I_EQUAL => u32::from(bits(2) == bits(3)),
        op::SELECT => bits(if bits(2) != 0 { 3 } else { 4 }),
        op::BITCAST => bits(2),
        _ => {
            assert_eq!(a[3], super::super::super::types::glsl::FLOOR, "%{id}: only Floor is evaluated");
            f(4).floor().to_bits()
        }
    }]
}

#[test]
fn cube_lod_queries_take_the_face_direction_and_other_views_their_own_coordinates() {
    let queried = |dim, arrayed, z| {
        let p = pixel_lod_query(dim, arrayed, z);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{dim:?} arrayed={arrayed}: {e:?}"));
        checked_and_valid(&p, &out);
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        let coordinate = all.iter().find(|(o, _)| *o == op::IMAGE_QUERY_LOD).expect("a LOD query").1[3];
        coordinate_bits(&all, coordinate).into_iter().map(f32::from_bits).collect::<Vec<_>>()
    };
    for arrayed in [false, true] {
        for face in 0..6 {
            let slice = if arrayed { 2.0 } else { 0.0 };
            let direction = queried(ImageDim::Cube, arrayed, Some(slice * 8.0 + face as f32));
            let &[x, y, z] = direction.as_slice() else { panic!("a direction without a layer, got {direction:?}") };
            let (got, sc, tc, ma) = rdna2_cube(x, y, z);
            let r = 1.0 / ma.abs();
            assert_eq!((got, sc * r + 1.5, tc * r + 1.5), (face as f32, 1.25, 1.75), "arrayed={arrayed} face {face}: {direction:?}");
        }
    }
    assert_eq!(queried(ImageDim::D2, false, None), [1.25, 1.75]);
}

/// Wave64 `v = t[lane]` as `n` dwords of a table UAV, then `t[lane + 256] = v`, sealed as `LanePairs`.
fn wide_table_pairs(n: u8) -> WavePlan {
    let ty = Ty::V(Scalar::U32, n);
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Uav }),
        ),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(ty))),
        value(ty, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::U32, Op::Bits(256)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(8)]))),
        value(Ty::Effect, access(MemOp::Store, 6, 9, &[7], None)),
    ]);
    for at in [6, 10] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(5));
    }
    lane_pairs_with(values, |m| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    })
}

/// F-6E1: per-dword bounded `buffer_{load,store}_dwordx{2,3,4}` on a table slot bind each dword at `first + k`
/// on lane pairs; the later dwords' bounds are control flow, never a redirected address (`mem_paired_bounds_branch`).
#[test]
fn lane_pair_multi_dword_table_accesses_bound_each_dword_and_pass_the_emission_trace() {
    use super::super::super::super::host::SliceOwner;
    for n in 2..=4u8 {
        let p = wide_table_pairs(n);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("x{n}: {e:?}"));
        let w = usize::from(n);
        let got: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (l, owner_of(&p, v), k, n)).collect();
        assert_eq!(
            got,
            [
                (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Load, w),
                (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Load, w),
                (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Store, w),
                (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Store, w),
            ],
            "x{n}"
        );
        for pair in out.paired_effects.chunks_exact(2) {
            assert_ne!(pair[0].step.value, pair[1].step.value, "x{n}");
        }
        p.check_emission(&out).unwrap_or_else(|e| panic!("x{n}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            p.emit(&Emitter).unwrap_or_else(|e| panic!("x{n}: {e:?}"));
        }
        let mut reordered = Emitter.encode(&p).unwrap();
        reordered.paired_effects[0].words.swap(0, 1);
        assert!(p.check_emission(&reordered).is_err(), "x{n}: dwords bind in address order");
        let mut crossed = Emitter.encode(&p).unwrap();
        crossed.paired_effects[2].words = crossed.paired_effects[3].words.clone();
        assert!(p.check_emission(&crossed).is_err(), "x{n}: each half's stores are its own");
    }
}
