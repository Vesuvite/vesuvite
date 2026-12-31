use super::*;
use super::super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::super::Emitter;
use super::super::super::super::schedule::{EffectKind, Lanes};
use super::super::super::types::op;
use crate::ResourceType;

/// `t = img[lane, lane]; img[lane, lane] = t;` on a heap UAV, then an explicit-LOD sample of a heap SRV.
fn image_pairs() -> WavePlan {
    let d2 = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let texel = Ty::V(Scalar::F32, 4);
    let zero = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(5)),
        value(d2, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(4), kind: ResourceType::Uav })),
        value(Ty::Effect, image_access(MemOp::Image(ImageOp::Load { mip: false }), 1, 5, None, [3, 3], &[], Some(texel))),
        value(texel, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, image_access(MemOp::Image(ImageOp::Store { mip: false }), 6, 5, None, [3, 3], &[7], None)),
        value(d2, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(4), kind: ResourceType::Srv })),
        value(Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler(CLAMP))),
        value(Ty::F32, Op::Bits(u64::from(0.5f32.to_bits()))),
        value(Ty::Effect, image_access(zero, 8, 9, Some(10), [11, 11], &[], Some(texel))),
    ]);
    lane_pairs(values)
}

#[test]
fn paired_image_reads_writes_and_samples_bind_their_image_instruction() {
    use super::super::super::super::host::SliceOwner;
    let p = image_pairs();
    let out = Emitter.encode(&p).unwrap();
    let ops: Vec<_> = out
        .paired_effects
        .iter()
        .map(|b| match b.kind {
            EffectKind::Image { op, .. } => (b.step.lanes, owner_of(&p, b.step.value), op),
            other => panic!("image effect bound as {other:?}"),
        })
        .collect();
    assert_eq!(
        ops,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), op::IMAGE_READ),
            (Lanes::Native, Some(SliceOwner::Slice(1)), op::IMAGE_READ),
            (Lanes::Native, Some(SliceOwner::Slice(0)), op::IMAGE_WRITE),
            (Lanes::Native, Some(SliceOwner::Slice(1)), op::IMAGE_WRITE),
            (Lanes::Native, Some(SliceOwner::Slice(0)), op::IMAGE_SAMPLE_EXPLICIT_LOD),
            (Lanes::Native, Some(SliceOwner::Slice(1)), op::IMAGE_SAMPLE_EXPLICIT_LOD),
        ]
    );
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value, "each half has its own single-owner effect");
    }
    checked_and_valid(&p, &out);
    let mut crossed = Emitter.encode(&p).unwrap();
    let EffectKind::Image { texel, .. } = crossed.paired_effects[0].kind else { unreachable!() };
    if let EffectKind::Image { texel: t, .. } = &mut crossed.paired_effects[1].kind {
        *t = texel;
    }
    assert!(p.check_emission(&crossed).is_err(), "the high half reads its own texel");
    let mut wrong = Emitter.encode(&p).unwrap();
    if let EffectKind::Image { op: o, .. } = &mut wrong.paired_effects[2].kind {
        *o = op::IMAGE_READ;
    }
    assert!(p.check_emission(&wrong).is_err(), "a store binds a write");
}

/// Wave64 `image_gather4_l` of a heap SRV at `(lane, lane)` and LOD `0.25` through `sampler`, optionally under `lane < 7`.
fn gather_level_pairs(sampler: [u32; 4], guarded: bool) -> WavePlan {
    let d2 = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let level = MemOp::Image(ImageOp::Gather4 { kind: SampleKind::Plain, lod: LodMode::Lod, clamp: false });
    let mut gather = image_access(level, 1, 5, Some(6), [3, 3], &[], Some(Ty::V(Scalar::F32, 4)));
    if let Op::Mem(a) = &mut gather {
        a.dmask = 0x2;
        if let Address::Image { lod, .. } = &mut a.address {
            *lod = Some(ValueId(7));
        }
        a.guard = guarded.then_some(ValueId(9));
    }
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(5)),
        value(d2, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(4), kind: ResourceType::Srv })),
        value(Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler(sampler))),
        value(Ty::F32, Op::Bits(u64::from(0.25f32.to_bits()))),
        value(Ty::U32, Op::Bits(7)),
        value(Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(8)]))),
        value(Ty::Effect, gather),
    ]);
    lane_pairs(values)
}

#[test]
fn paired_explicit_level_gathers_bind_their_four_footprint_fetches_per_half() {
    let footprint = |b: &super::super::super::super::schedule::EffectBinding| match b.kind {
        EffectKind::ImageFootprint { image, fetches, result } => (image, fetches, result),
        other => panic!("explicit-level gather bound as {other:?}"),
    };
    for (sampler, guarded) in [(CLAMP, false), (WRAP, false), ([6 | 6 << 3 | 6 << 6, 0, 0, 0], false), (CLAMP, true)] {
        use super::super::super::super::host::SliceOwner;
        let p = gather_level_pairs(sampler, guarded);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{sampler:x?} guarded={guarded}: {e:?}"));
        let halves: Vec<_> = out
            .paired_effects
            .iter()
            .map(|b| (b.step.lanes, owner_of(&p, b.step.value), b.predicate != 0))
            .collect();
        assert_eq!(
            halves,
            [
                (Lanes::Native, Some(SliceOwner::Slice(0)), guarded),
                (Lanes::Native, Some(SliceOwner::Slice(1)), guarded),
            ]
        );
        assert_ne!(out.paired_effects[0].step.value, out.paired_effects[1].step.value);
        checked_and_valid(&p, &out);

        let mut crossed = Emitter.encode(&p).unwrap();
        let low = footprint(&crossed.paired_effects[0]);
        if let EffectKind::ImageFootprint { fetches, .. } = &mut crossed.paired_effects[1].kind {
            fetches[2] = low.1[2];
        }
        assert!(p.check_emission(&crossed).is_err(), "the high half fetches its own footprint");
        let mut stolen = Emitter.encode(&p).unwrap();
        if let EffectKind::ImageFootprint { result, .. } = &mut stolen.paired_effects[1].kind {
            *result = low.2;
        }
        assert!(p.check_emission(&stolen).is_err(), "the high half gathers into its own result");
        let mut reordered = Emitter.encode(&p).unwrap();
        if let EffectKind::ImageFootprint { fetches, .. } = &mut reordered.paired_effects[0].kind {
            fetches.swap(0, 3);
        }
        assert!(p.check_emission(&reordered).is_err(), "fetches bind in gather order");
        let mut single = Emitter.encode(&p).unwrap();
        single.paired_effects[0].kind =
            EffectKind::Image { op: op::IMAGE_FETCH, image: low.0, coord: low.1[0].0, texel: low.1[0].1 };
        assert!(p.check_emission(&single).is_err(), "one fetch never stands for the whole footprint");
        let mut rehandled = Emitter.encode(&p).unwrap();
        if let EffectKind::ImageFootprint { image, .. } = &mut rehandled.paired_effects[0].kind {
            *image = low.2;
        }
        assert!(p.check_emission(&rehandled).is_err(), "every fetch reads the bound image");
    }
}

/// A sample or gather of the heap image at value 3 at coordinates `(v7, v7)`, LOD and bias `v7`.
pub(super) fn image_sample(after: u32, sampler: u32, image: ImageOp) -> Op {
    let compare = matches!(
        image,
        ImageOp::Sample { kind: SampleKind::Compare, .. } | ImageOp::Gather4 { kind: SampleKind::Compare, .. }
    );
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(after)),
        op: MemOp::Image(image),
        space: MemSpace::Image,
        descriptor: Some(ValueId(3)),
        sampler: Some(ValueId(sampler)),
        address: Address::Image {
            coords: vec![ValueId(7), ValueId(7)],
            offset: None,
            bias: None,
            compare: compare.then_some(ValueId(7)),
            lod: Some(ValueId(7)),
            gradients: Vec::new(),
        },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::F32, 4)),
        format: None,
        dmask: if matches!(image, ImageOp::Gather4 { .. }) { 0x2 } else { 0xf },
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

fn try_image_atomic64_module(also_load: bool) -> Result<WavePlan, V2Error> {
    try_image_atomic_module(Scalar::U64, false, also_load)
}

/// `image_atomic_umax` with a `u64` operand on heap UAV image value 3 at `(lane, lane)`; `also_load` adds a 32-bit load of it.
fn image_atomic64_module(also_load: bool) -> WavePlan {
    try_image_atomic64_module(also_load).unwrap_or_else(|e| panic!("{e:?}"))
}

/// `image_atomic_umax` with a `data` operand on heap UAV image value 3 at `(lane, lane)`, plus sample `lane` when `msaa`.
fn image_atomic_module(data: Scalar, msaa: bool, also_load: bool) -> WavePlan {
    try_image_atomic_module(data, msaa, also_load).unwrap_or_else(|e| panic!("{e:?}"))
}

fn try_image_atomic_module(data: Scalar, msaa: bool, also_load: bool) -> Result<WavePlan, V2Error> {
    let image = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa }));
    let coords = if msaa { vec![ValueId(4); 3] } else { vec![ValueId(4); 2] };
    let at = |after: u32, op: MemOp, data: &[u32], result: Option<Ty>, dmask: u8| {
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(after)),
            op,
            space: MemSpace::Image,
            descriptor: Some(ValueId(3)),
            sampler: None,
            address: Address::Image {
                coords: coords.clone(),
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: Vec::new(),
            },
            data: Args::new(&data.iter().map(|&k| ValueId(k)).collect::<Vec<_>>()),
            result,
            format: None,
            dmask,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(5)),
        value(image, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Uav })),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::S(data), Op::Bits(7)),
        value(Ty::Effect, at(1, MemOp::Atomic { op: AtomicOp::UMax, returns: false }, &[5], None, 0x3)),
    ];
    if also_load {
        let load = at(6, MemOp::Image(ImageOp::Load { mip: false }), &[], Some(Ty::V(Scalar::U32, 4)), 0xf);
        values.push(value(Ty::Effect, load));
    }
    try_compute_w32(values)
}

#[test]
fn image_atomic64_uses_an_r64ui_texel_pointer() {
    let p = image_atomic64_module(false);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let has = |opcode: u16, w: &[u32]| all.iter().any(|(o, x)| *o == opcode && x.ends_with(w));
    let int64_atomics = super::super::super::types::cap::INT64_ATOMICS;
    assert!(has(op::CAPABILITY, &[super::super::x::INT64_IMAGE_EXT]) && has(op::CAPABILITY, &[int64_atomics]));
    assert!(all.iter().any(|(o, w)| *o == op::TYPE_IMAGE && w.last() == Some(&super::super::x::FORMAT_R64UI)));
    assert_eq!(all.iter().filter(|(o, _)| *o == op::ATOMIC_U_MAX).count(), 1);
    checked_and_valid(&p, &out);
}

#[test]
fn msaa_image_atomic_points_into_a_multisampled_view() {
    let p = image_atomic_module(Scalar::U32, true, false);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let r32ui: Vec<_> =
        all.iter().filter(|(o, w)| *o == op::TYPE_IMAGE && w.last() == Some(&super::super::x::FORMAT_R32UI)).collect();
    assert_eq!(r32ui.len(), 1, "{r32ui:?}");
    assert_eq!(r32ui[0].1[5], 1, "a Sample operand needs MS=1: {r32ui:?}");
    let multisample = super::super::super::types::cap::STORAGE_IMAGE_MULTISAMPLE;
    assert!(all.iter().any(|(o, w)| *o == op::CAPABILITY && w.as_slice() == [multisample]));
    assert_eq!(all.iter().filter(|(o, _)| *o == op::IMAGE_TEXEL_POINTER).count(), 1);
    checked_and_valid(&p, &out);
}

#[test]
fn image_atomic64_on_a_view_also_read_at_32_bits_refuses() {
    let e = try_image_atomic64_module(true)
        .and_then(|p| Emitter.encode(&p))
        .expect_err("one view cannot be R64 and R32");
    assert!(format!("{e:?}").contains("64-bit image atomic"), "{e:?}");
}

#[test]
fn image_atomic64_with_64bit_load_and_store_uses_r64ui_atomic_rw() {
    let image = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let at = |after: u32, op: MemOp, data: &[u32], result: Option<Ty>, dmask: u8| {
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(after)),
            op,
            space: MemSpace::Image,
            descriptor: Some(ValueId(3)),
            sampler: None,
            address: Address::Image {
                coords: vec![ValueId(4), ValueId(4)],
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: Vec::new(),
            },
            data: Args::new(&data.iter().map(|&k| ValueId(k)).collect::<Vec<_>>()),
            result,
            format: None,
            dmask,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(5)),
        value(image, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Uav })),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::S(Scalar::U64), Op::Bits(7)),
        value(Ty::Effect, at(1, MemOp::Image(ImageOp::Load { mip: false }), &[], Some(Ty::V(Scalar::U32, 2)), 0x3)),
        value(Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, at(6, MemOp::Atomic { op: AtomicOp::UMax, returns: false }, &[5], None, 0x3)),
        value(Ty::Effect, at(8, MemOp::Image(ImageOp::Store { mip: false }), &[7], None, 0x3)),
    ];
    let p = compute_w32(values);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    assert_eq!(all.iter().filter(|(o, _)| *o == op::ATOMIC_LOAD).count(), 1);
    assert_eq!(all.iter().filter(|(o, _)| *o == op::ATOMIC_U_MAX).count(), 1);
    assert_eq!(all.iter().filter(|(o, _)| *o == op::ATOMIC_STORE).count(), 1);
    assert_eq!(all.iter().filter(|(o, _)| *o == op::IMAGE_READ || *o == op::IMAGE_WRITE).count(), 0);
    checked_and_valid(&p, &out);
}

/// Wave32 compute: a heap image sampled through immediate samplers `[CLAMP, CLAMP, WRAP]`, then `CLAMP` compared.
pub(super) fn immediate_samplers() -> WavePlan {
    sampler_module(vec![sample(1, 4, false), sample(8, 5, false), sample(9, 6, false), sample(10, 4, true)])
}

/// Wave32 compute: values 0-7 are the entry, a heap image, samplers `[CLAMP, CLAMP, WRAP]` and `0.5`; `accesses` chain from value 8.
fn sampler_module(accesses: Vec<Op>) -> WavePlan {
    sampler_module_with([CLAMP, CLAMP, WRAP], accesses)
}

/// `sampler_module` with `samplers` as values 4-6.
fn sampler_module_with(samplers: [[u32; 4]; 3], accesses: Vec<Op>) -> WavePlan {
    compute_w32(sampler_values(samplers, accesses))
}

pub(super) fn sampler_values(samplers: [[u32; 4]; 3], accesses: Vec<Op>) -> Vec<Value> {
    let image = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let sampler = Ty::Desc(DescKind::Sampler);
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(5)),
        value(image, Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Srv })),
    ];
    values.extend(samplers.map(|w| value(sampler, Op::Descriptor(ResourceProvenance::ImmediateSampler(w)))));
    values.push(value(Ty::F32, Op::Bits(u64::from(0.5f32.to_bits()))));
    values.extend(accesses.into_iter().map(|a| value(Ty::Effect, a)));
    values
}

/// Wave32 compute: samplers `arms` (values 4-6) join at a uniform branch (v9) and the join samples the heap image.
fn joined_sampler(samplers: [[u32; 4]; 3], arms: [u32; 2]) -> WavePlan {
    use super::super::super::super::cfg::{Edge, EdgeId};
    let from = |successor| EdgeId { from: BlockId(0), successor };
    let to = Edge { to: BlockId(1), exec: ExecMask(ValueId(0)) };
    let mut values = sampler_values(samplers, vec![]);
    values.push(value(Ty::BOOL, Op::Bits(1)));
    let arm = |k: usize| (from(k), DescriptorArm::Bound(ValueId(arms[k])));
    values.push(value(Ty::Desc(DescKind::Sampler), Op::DescriptorPhi(vec![arm(0), arm(1)])));
    values.push(value(Ty::Effect, Op::Phi(vec![(from(0), ValueId(1)), (from(1), ValueId(1))])));
    values.push(value(Ty::Effect, sample(10, 9, false)));
    let ids = |r: std::ops::Range<u32>| r.map(ValueId).collect::<Vec<_>>();
    compute_with(values, |m, _, _| {
        m.blocks = vec![
            Block::new(ExecMask(ValueId(0)), ids(0..9), Terminator::If { condition: ValueId(8), yes: to.clone(), no: to }),
            Block::new(ExecMask(ValueId(0)), ids(9..12), Terminator::Return),
        ];
        m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![], no: vec![], merge: BlockId(1) },
            StructuredNode::Return(BlockId(1)),
        ];
    })
}

#[test]
fn a_join_of_one_immediate_sampler_samples_through_its_static_sampler() {
    let p = joined_sampler([CLAMP, CLAMP, WRAP], [4, 5]);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(out.reflection.samplers, [CLAMP], "one static sampler for both arms");
    checked_and_valid(&p, &out);
}

#[test]
fn a_join_of_two_distinct_immediate_samplers_refuses() {
    let e = Emitter.encode(&joined_sampler([CLAMP, CLAMP, WRAP], [4, 6])).err().expect("CLAMP and WRAP meet");
    assert!(format!("{e:?}").contains("immediate sampler read other than as a sampler operand"), "{e:?}");
}

#[test]
fn immediate_samplers_bind_deduplicated_static_samplers_in_reflection_order() {
    let p = immediate_samplers();
    let out = Emitter.encode(&p).unwrap();
    assert_eq!(out.reflection.samplers, [CLAMP, WRAP, CLAMP]);
    let decoded: Vec<_> = out
        .reflection
        .static_samplers
        .iter()
        .map(|s| (s.filter, s.address, s.comparison, s.max_lod))
        .collect();
    assert_eq!(
        decoded,
        [(0x15, [3; 3], 4, 15.0), (0, [1; 3], 1, 0.0), (0x95, [3; 3], 4, 15.0)],
        "trilinear clamp, point wrap without mips, and the compared clamp"
    );
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let decorations = |d: u32| -> std::collections::HashMap<u32, u32> {
        all.iter()
            .filter(|(o, a)| *o == super::super::super::types::op::DECORATE && a[1] == d)
            .map(|(_, a)| (a[0], a[2]))
            .collect()
    };
    let (sets, bindings) = (decorations(super::super::super::types::dec::DESCRIPTOR_SET), decorations(super::super::super::types::dec::BINDING));
    let mut statics: Vec<u32> = sets
        .iter()
        .filter(|&(_, &set)| set == super::super::SET_SAMPLERS_STAGE0)
        .map(|(var, _)| bindings[var])
        .collect();
    statics.sort();
    assert_eq!(statics, [0, 1, 2], "one binding per distinct sampler, never a duplicate");
    if crate::spirv_val::is_available_for("vulkan1.3") {
        p.emit(&Emitter).unwrap();
    }
}

#[test]
fn explicit_level_gathers_fetch_the_footprint_and_refuse_mirrored_borders_compare_and_clamp() {
    let gather = |kind, lod, clamp| ImageOp::Gather4 { kind, lod, clamp };
    let level = gather(SampleKind::Plain, LodMode::Lod, false);
    let mirror = [1 | 1 << 3 | 1 << 6, 0, 0, 0];
    let once = [3 | 3 << 3 | 3 << 6, 0, 0, 0];
    let half = [4 | 4 << 3 | 4 << 6, 0, 0, 2 << 30];
    let border = [6 | 6 << 3 | 6 << 6, 0, 0, 0];
    for words in [CLAMP, WRAP, mirror, once, half, border] {
        let p = sampler_module_with([words, CLAMP, WRAP], vec![image_sample(1, 4, level)]);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{words:x?}: {e:?}"));
        checked_and_valid(&p, &out);
    }
    let once_border = [7 | 7 << 3 | 7 << 6, 0, 0, 0];
    let custom = [6 | 6 << 3 | 6 << 6, 0, 0, 3 << 30];
    let refusals = [
        (sampler_module_with([once_border, CLAMP, WRAP], vec![image_sample(1, 4, level)]), "mirroring once into a border"),
        (sampler_module_with([custom, CLAMP, WRAP], vec![image_sample(1, 4, level)]), "custom sampler border colour"),
        (sampler_module(vec![image_sample(1, 4, gather(SampleKind::Compare, LodMode::Lod, false))]), "depth-compare gather"),
        (sampler_module(vec![image_sample(1, 4, gather(SampleKind::Plain, LodMode::Lod, true))]), "a gather at an explicit level"),
    ];
    for (p, why) in refusals {
        let err = format!("{:?}", Emitter.encode(&p).unwrap_err());
        assert!(err.contains(why), "{why}: {err}");
    }
}

#[test]
fn level_zero_gathers_carry_no_lod_operand_and_gradient_or_clamped_gathers_refuse() {
    let gather = |kind, lod, clamp| ImageOp::Gather4 { kind, lod, clamp };
    let p = sampler_module(vec![
        image_sample(1, 4, gather(SampleKind::Plain, LodMode::Zero, false)),
        image_sample(8, 4, gather(SampleKind::Compare, LodMode::Zero, false)),
    ]);
    let out = Emitter.encode(&p).unwrap();
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let gathers: Vec<_> = all
        .iter()
        .filter(|(o, _)| matches!(*o, op::IMAGE_GATHER | op::IMAGE_DREF_GATHER))
        .map(|(o, a)| (*o, a.len()))
        .collect();
    assert_eq!(
        gathers,
        [(op::IMAGE_GATHER, 5), (op::IMAGE_DREF_GATHER, 5)],
        "result type, id, sampled image, coordinate, component or Dref, no image operands"
    );
    if crate::spirv_val::is_available_for("vulkan1.3") {
        p.emit(&Emitter).unwrap();
    }
    for (lod, clamp) in [(LodMode::Grad, false), (LodMode::Zero, true)] {
        let p = sampler_module(vec![image_sample(1, 4, gather(SampleKind::Plain, lod, clamp))]);
        let err = format!("{:?}", Emitter.encode(&p).unwrap_err());
        assert!(err.contains("a gather at an explicit level"), "{lod:?} clamp={clamp}: {err}");
    }
}

/// `Depth` operand of every sampled `OpTypeImage`, sorted.
fn sampled_image_depths(all: &[(u16, Vec<u32>)]) -> Vec<u32> {
    let mut depths: Vec<u32> = all.iter().filter(|(o, a)| *o == op::TYPE_IMAGE && a[6] == 1).map(|(_, a)| a[3]).collect();
    depths.sort_unstable();
    depths
}

/// Set-0 sampled-image bindings are one variable per image type.
fn sampled_image_variables(all: &[(u16, Vec<u32>)]) -> usize {
    let decorated = |d: u32, value: u32| -> Vec<u32> {
        all.iter().filter(|(o, a)| *o == op::DECORATE && a[1] == d && a[2] == value).map(|(_, a)| a[0]).collect()
    };
    let (zero_sets, zero_bindings) = (decorated(super::super::dec::DESCRIPTOR_SET, 0), decorated(super::super::dec::BINDING, super::super::BIND_SAMPLED_IMAGE));
    zero_sets.iter().filter(|v| zero_bindings.contains(v)).count()
}

#[test]
fn compare_samples_use_depth_images_for_static_and_heap_samplers_and_plain_samples_stay_color() {
    let static_samplers = sampler_module(vec![sample(1, 4, false), sample(8, 4, true)]);
    let mut values = sampler_values([CLAMP, CLAMP, WRAP], vec![sample(1, 4, false), sample(8, 4, true)]);
    values[4].op = Op::Descriptor(ResourceProvenance::Heap { index: ValueId(2), kind: ResourceType::Sampler });
    for (what, p) in [("static sampler", static_samplers), ("heap sampler", compute_w32(values))] {
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        assert_eq!(sampled_image_depths(&all), [0, 1], "{what}: the compare sample reads a depth image, the plain one a color image");
        assert_eq!(sampled_image_variables(&all), 2, "{what}: two distinct set 0 binding 0 variables");
        checked_and_valid(&p, &out);
    }
    let only_plain = sampler_module(vec![sample(1, 4, false)]);
    let out = Emitter.encode(&only_plain).unwrap();
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    assert_eq!(sampled_image_depths(&all), [0], "a plain sample never declares a depth image");
}

#[test]
fn compare_gathers_use_depth_images() {
    let gather = ImageOp::Gather4 { kind: SampleKind::Compare, lod: LodMode::Zero, clamp: false };
    let p = sampler_module(vec![image_sample(1, 4, gather)]);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    assert_eq!(all.iter().filter(|(o, _)| *o == op::IMAGE_DREF_GATHER).count(), 1);
    assert_eq!(sampled_image_depths(&all), [1], "OpImageDrefGather reads a depth image");
    checked_and_valid(&p, &out);
}

#[test]
fn static_sampler_decodes_bias_anisotropy_border_and_reduction() {
    let w = [1 << 9 | 6 | 1 << 29, 0x10 | 0x200 << 12, 0x3f00 | 3 << 20 | 3 << 22 | 1 << 26, 2 << 30];
    let s = super::super::descriptors::static_sampler(w, false);
    assert_eq!((s.filter, s.max_anisotropy, s.border), (0x55 | 2 << 7, 2, 2));
    assert_eq!(s.address, [4, 1, 1]);
    assert_eq!(s.mip_lod_bias, -1.0);
    assert_eq!((s.min_lod, s.max_lod), (0.0625, 2.0));
}
