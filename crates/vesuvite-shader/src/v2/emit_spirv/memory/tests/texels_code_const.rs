use super::*;
use super::image_samplers::{image_sample, sampler_values};
use super::super::super::super::cfg::{Block, Terminator};
use super::super::super::Emitter;
use super::super::super::super::schedule::{EffectKind, Lanes};
use super::super::super::types::op;
use crate::ResourceType;

/// `(dim, sampled type)` of every storage `OpTypeImage`, and the module's `f32` id.
pub(super) fn storage_images(out: &Encoded) -> (Vec<(u32, u32)>, u32) {
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let f32_id = all.iter().find(|(o, a)| *o == op::TYPE_FLOAT && a[1] == 32).map(|(_, a)| a[0]).unwrap_or(0);
    let images = all.iter().filter(|(o, a)| *o == op::TYPE_IMAGE && a[6] == 2).map(|(_, a)| (a[2], a[1])).collect();
    (images, f32_id)
}

/// Cluster A (d4bc666022520dfd, 7296c2ae01dce03a): a d16 typed UAV and a 2D storage image read as `Uint`, written as `Float`.
pub(super) fn cluster_a() -> WavePlan {
    cluster_a_with(|_, _| {})
}

pub(super) fn cluster_a_with(edit: impl FnOnce(&mut Module, &mut V2Options)) -> WavePlan {
    let buffer = Ty::Desc(DescKind::TypedBuffer);
    let image = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let table = |ty, index| {
        value(ty, Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(index), bounds: TableBounds::Header, kind: ResourceType::Uav }))
    };
    let typed = |op, after, data: &[u32], result, comp, role| {
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(after)),
            op,
            space: MemSpace::Buffer,
            descriptor: Some(ValueId(5)),
            sampler: None,
            address: Address::Offset { index: Some(ValueId(2)), offset: None, soffset: None, constant: 0 },
            data: Args::new(&data.iter().copied().map(ValueId).collect::<Vec<_>>()),
            result,
            format: None,
            dmask: 0xf,
            flags: MemFlags { d16: true, ..MemFlags::default() },
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: view(0, DescKind::TypedBuffer, comp, role),
        }))
    };
    let with_view = |op: Op, comp, role| match op {
        Op::Mem(mut a) => {
            a.view = view(0, image, comp, role);
            Op::Mem(a)
        }
        op => op,
    };
    let half4 = Ty::V(Scalar::F16, 4);
    let word4 = Ty::V(Scalar::U32, 4);
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::U32, Op::Bits(0)),
        value(Ty::U32, Op::Bits(1)),
        table(buffer, 3),
        table(Ty::Desc(image), 4),
        value(Ty::Effect, typed(MemOp::Load, 1, &[], Some(half4), CompType::Uint, AccessRole::Read)),
        value(half4, Op::Loaded(EffectId(ValueId(7)))),
        value(Ty::Effect, typed(MemOp::Store, 7, &[8], None, CompType::Float, AccessRole::Write)),
        value(
            Ty::Effect,
            with_view(image_access(MemOp::Image(ImageOp::Load { mip: false }), 9, 6, None, [2, 2], &[], Some(word4)), CompType::Uint, AccessRole::Read),
        ),
        value(word4, Op::Loaded(EffectId(ValueId(10)))),
        value(
            Ty::Effect,
            with_view(image_access(MemOp::Image(ImageOp::Store { mip: false }), 10, 6, None, [2, 2], &[11], None), CompType::Unorm, AccessRole::Write),
        ),
    ];
    compute_with(values, |m, o, _| edit(m, o))
}

/// a06e/c41e/52a3/d4bc: a table entry only d16 formatted buffer accesses touch is a half place, as in v1: one `u32` texel
/// buffer the host shows as its 16-bit unsigned twin (`half_views`), so every half moves bit-exact (NaN payloads included).
#[test]
fn d16_typed_buffer_places_carry_halves_as_uint_and_report_the_half_view() {
    let p = cluster_a();
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (images, f32_id) = storage_images(&out);
    assert_eq!(images.len(), 2, "one storage texel buffer and one storage 2D image type: {images:?}");
    let buffer = images.iter().find(|&&(dim, _)| dim == super::super::image::DIM_BUFFER).expect("texel buffer");
    let image = images.iter().find(|&&(dim, _)| dim != super::super::image::DIM_BUFFER).expect("2D image");
    assert_ne!(buffer.1, f32_id, "the d16 place carries raw halves through a u32 texel buffer: {images:?}");
    assert_eq!(image.1, f32_id, "float evidence still wins for the 2D image view: {images:?}");
    assert_eq!(out.reflection.half_views, [(0, 0)], "entry 0 of table 0, as a table dword");
    assert_eq!(out.reflection.half_accesses, 2, "the load and the store");
    checked_and_valid(&p, &out);
}

/// How `format_read_as` reads component 0 of a non-d16 `buffer_load_format_xyzw`.
#[derive(Clone, Copy, Debug)]
enum HalfReader {
    /// `v_cvt_f32_f16` of its low half.
    Cvt,
    /// A `v_fma_mix_f32` source with `opsel_hi` set.
    MixHalf,
    /// A `v_fma_mix_f32` source read as a whole f32.
    MixWhole,
    /// `Cvt`, plus the whole dword stored as bits.
    CvtAndBits,
}

/// A non-d16 `buffer_load_format_xyzw` of table 0 entry 0 whose component 0 only `reader` reads, stored to a root UAV.
fn format_read_as(reader: HalfReader) -> WavePlan {
    let word4 = Ty::V(Scalar::F32, 4);
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::TypedBuffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Uav }),
        ),
        value(
            Ty::Effect,
            Op::Mem(Box::new(MemAccess {
                after: EffectId(ValueId(1)),
                op: MemOp::Load,
                space: MemSpace::Buffer,
                descriptor: Some(ValueId(5)),
                sampler: None,
                address: Address::Offset { index: Some(ValueId(3)), offset: None, soffset: None, constant: 0 },
                data: Args::new(&[]),
                result: Some(word4),
                format: None,
                dmask: 0xf,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: view(0, DescKind::TypedBuffer, CompType::Float, AccessRole::Read),
            })),
        ),
        value(word4, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::F32, Op::Extract { value: ValueId(7), index: 0 }),
    ]);
    let mode = super::super::super::helpers::fixture::mode(false, false);
    let mix = |lo| {
        let src = [if lo { MixSrc::Lo16 } else { MixSrc::F32 }, MixSrc::F32, MixSrc::F32];
        Op::Fp(FpOp::FmaMix(MixSel { src, dst: MixDst::F32, flush_half: false }), Args::new(&[ValueId(8), ValueId(9), ValueId(9)]), mode)
    };
    match reader {
        HalfReader::Cvt | HalfReader::CvtAndBits => values.extend([
            value(Ty::F16, Op::Extract { value: ValueId(8), index: 0 }),
            value(Ty::F32, Op::Cvt(CvtOp::Float, Args::new(&[ValueId(9)]), mode)),
        ]),
        HalfReader::MixHalf | HalfReader::MixWhole => values.extend([
            value(Ty::F32, Op::Bits(u64::from(1.0f32.to_bits()))),
            value(Ty::F32, mix(matches!(reader, HalfReader::MixHalf))),
        ]),
    }
    values.push(value(Ty::Effect, access(MemOp::Store, 6, 3, &[10], None)));
    if let HalfReader::CvtAndBits = reader {
        values.extend([
            value(Ty::U32, Op::Bitcast(ValueId(8))),
            value(Ty::Effect, access(MemOp::Store, 11, 3, &[12], None)),
        ]);
    }
    compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    })
}

/// v1 `moves_halves`' second arm: a non-d16 `buffer_load_format_*` whose result is only ever read as f16 (`v_cvt_f32_f16`
/// or an `opsel_hi` mix source) is a half place too; any whole-dword reader keeps it a float view.
#[test]
fn non_d16_format_loads_read_only_as_halves_are_half_places() {
    for reader in [HalfReader::Cvt, HalfReader::MixHalf, HalfReader::MixWhole, HalfReader::CvtAndBits] {
        let p = format_read_as(reader);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{reader:?}: {e:?}"));
        let (images, f32_id) = storage_images(&out);
        let half = matches!(reader, HalfReader::Cvt | HalfReader::MixHalf);
        if half {
            assert_eq!(out.reflection.half_views, [(0, 0)], "{reader:?}");
            assert!(!images.is_empty() && images.iter().all(|&(_, sampled)| sampled != f32_id), "{reader:?}: a Uint view moves the half bits: {images:?}");
        } else {
            assert!(out.reflection.half_views.is_empty(), "{reader:?}: {:?}", out.reflection.half_views);
        }
        checked_and_valid(&p, &out);
    }
}

/// An index chosen by lane may name the d16 entry too, so that is no half place (v1 `place_moves_halves`).
#[test]
fn a_d16_place_in_a_slot_a_varying_index_reaches_is_no_half_place() {
    let p = again(&cluster_a(), |m, _, _| {
        let first = ValueId(m.values.len() as u32);
        let chosen = ValueId(first.0 + 1);
        m.values.extend([
            value(Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(2), ValueId(4)]))),
            value(Ty::U32, Op::Select { condition: first, yes: ValueId(3), no: ValueId(4) }),
        ]);
        let block = &mut m.blocks[0].instructions;
        let image = block.iter().position(|&v| v == ValueId(6)).expect("the image descriptor");
        block.splice(image..image, [first, chosen]);
        let Op::Descriptor(ResourceProvenance::Table { index, .. }) = &mut m.values[6].op else { panic!("image descriptor") };
        *index = chosen;
    });
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (images, f32_id) = storage_images(&out);
    assert!(images.iter().all(|&(_, sampled)| sampled == f32_id), "float evidence decides again: {images:?}");
    assert!(out.reflection.half_views.is_empty());
    checked_and_valid(&p, &out);
}

#[test]
fn integer_only_views_keep_one_uint_image_type() {
    let mut p = cluster_a();
    let values: Vec<Value> = p
        .guest()
        .values
        .iter()
        .cloned()
        .map(|mut v| {
            if let Op::Mem(a) = &mut v.op
                && let Some(k) = &mut a.view
            {
                k.comp = CompType::Uint;
            }
            v
        })
        .collect();
    p = compute_w32(values);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (images, f32_id) = storage_images(&out);
    assert_eq!(images.len(), 2, "{images:?}");
    assert!(images.iter().all(|&(_, sampled)| sampled != f32_id && sampled == images[0].1), "{images:?}");
    checked_and_valid(&p, &out);
}

/// `buf[lane] = code[lane * 4 + 4 ..][..2]` through a root UAV over a three-dword code constant table.
fn code_const_module(words: &[u32]) -> WavePlan {
    let words: Box<[u32]> = words.into();
    compute_with(code_const_values(), |m, _, _| m.code_consts = Some(CodeConsts { base: 0x100, words }))
}

/// `code_const_module`'s values 0-6: the code constant load is value 4, the store value 6.
fn code_const_values() -> Vec<Value> {
    let mut values = pairs_prefix();
    let load = Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Load,
        space: MemSpace::CodeConst,
        descriptor: None,
        sampler: None,
        address: Address::Offset { index: None, offset: Some(ValueId(3)), soffset: None, constant: 4 },
        data: Args::new(&[]),
        result: Some(Ty::V(Scalar::U32, 2)),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }));
    values.extend([
        value(Ty::Effect, load),
        value(Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(ValueId(4)))),
        value(Ty::Effect, access(MemOp::Store, 4, 3, &[5], None)),
    ]);
    values
}

/// Paired code constant loads under a lane mask the predicate would otherwise test: `code[..]` where `lane < 7`.
fn paired_code_const(guarded: bool) -> WavePlan {
    let mut values = code_const_values();
    let bool_ty = Ty::BOOL;
    values.extend([
        value(Ty::U32, Op::Bits(7)),
        value(bool_ty, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(7)]))),
        value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(8)]))),
    ]);
    if let Op::Mem(a) = &mut values[4].op {
        a.lanes = ExecMask(ValueId(9));
        a.guard = guarded.then_some(ValueId(8));
    }
    let order = [0, 1, 2, 3, 7, 8, 9, 4, 5, 6];
    lane_pairs_routed(values, |m, _, _| {
        m.blocks[0] = Block::new(ExecMask(ValueId(0)), order.map(ValueId).to_vec(), Terminator::Return);
        m.code_consts = Some(CodeConsts { base: 0x100, words: Box::new([0x11, 0x22, 0x33]) });
    })
}

#[test]
fn paired_code_const_loads_are_pure_lookups_outside_the_emission_trace() {
    use super::super::super::super::host::SliceOwner;
    let p = paired_code_const(false);
    let code_loads: Vec<ValueId> = p
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(&v.op, Op::Mem(a) if a.space == MemSpace::CodeConst).then_some(ValueId(i as u32))
        })
        .collect();
    assert!(!code_loads.is_empty());
    assert!(code_loads.iter().all(|&v| super::super::super::super::schedule::pure_read(&p.module().values[v.index()].op)));
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(
        out.paired_effects.iter().all(|b| !code_loads.contains(&b.step.value)),
        "a table lookup binds no effect"
    );
    let got: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (l, owner_of(&p, v), k, n)).collect();
    assert_eq!(
        got,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Store, 2),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Store, 2),
        ]
    );
    assert_ne!(out.paired_effects[0].step.value, out.paired_effects[1].step.value);
    assert!(
        out.layout.guards.iter().all(|g| !code_loads.contains(&g.step.value)),
        "the lane mask gates nothing"
    );
    checked_and_valid(&p, &out);
}

#[test]
fn value_guarded_paired_code_const_loads_stay_effects() {
    let p = paired_code_const(true);
    let code_loads: Vec<ValueId> = p
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(&v.op, Op::Mem(a) if a.space == MemSpace::CodeConst).then_some(ValueId(i as u32))
        })
        .collect();
    assert!(!code_loads.is_empty());
    assert!(code_loads.iter().all(|&v| !super::super::super::super::schedule::pure_read(&p.module().values[v.index()].op)));
    let e = Emitter.encode(&p).err().expect("a guarded table read has no traceable paired shape");
    assert!(format!("{e:?}").contains("paired access without one whole-dword"), "{e:?}");
}

/// Wave64 CS `buf[lane] = quad_perm([1, 1, 3, 3])(lane)` sealed as `LanePairs` with linear derivative groups.
fn paired_quads() -> WavePlan {
    let quad = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 1, 3, 3])),
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Lane(quad, Args::new(&[ValueId(3), ValueId(3)]))),
        value(Ty::Effect, access(MemOp::Store, 1, 3, &[4], None)),
    ]);
    lane_pairs_routed(values, |_, o, r| {
        o.target.compute_derivative_group_linear = true;
        r.quad_derivatives = true;
    })
}

#[test]
fn lane_pair_compute_quads_emit_linear_derivative_groups() {
    let p = paired_quads();
    let e = p.execution();
    assert_eq!((e.model, e.physical, e.quad_derivatives), (WaveModel::LanePairs, Some([64, 1, 1]), true));
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let linear = all.iter().any(|(o, a)| *o == op::EXECUTION_MODE && a.get(1) == Some(&5290));
    assert!(linear, "DerivativeGroupLinearKHR");
    assert!(all.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == 5350), "ComputeDerivativeGroupLinearKHR");
    checked_and_valid(&p, &out);
}

#[test]
fn code_const_load_without_a_table_refuses() {
    let p = again(&code_const_module(&[1]), |m, _, _| m.code_consts = Some(CodeConsts { base: 0, words: Box::new([]) }));
    let e = Emitter.encode(&p).err().expect("an empty table refuses");
    assert!(format!("{e:?}").contains("code constant"), "{e:?}");
}

/// Descriptor words of a root UAV (value 2), a table buffer (entry 1) and a table 2D image (entry 0), summed and stored.
fn desc_word_module() -> WavePlan {
    let image = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let mut values = pairs_prefix();
    let table = |ty, index, kind| {
        value(ty, Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(index), bounds: TableBounds::Header, kind }))
    };
    let word = |desc, word| value(Ty::U32, Op::DescWord { desc: ValueId(desc), word });
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::U32, Op::Bits(1)),
        table(Ty::Desc(DescKind::Buffer), 5, ResourceType::Uav),
        table(image, 4, ResourceType::Srv),
        word(2, DescWord::BufferAddress(1)),
        word(2, DescWord::BufferRecords),
        word(6, DescWord::BufferAddress(0)),
        word(6, DescWord::BufferRecords),
        word(7, DescWord::Image(1)),
        word(7, DescWord::Image(2)),
        word(7, DescWord::Image(3)),
        word(7, DescWord::Image(4)),
    ]);
    let mut acc = 8;
    for w in 9..16 {
        values.push(value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(acc), ValueId(w)]))));
        acc = values.len() as u32 - 1;
    }
    values.push(value(Ty::Effect, access(MemOp::Store, 1, 3, &[acc], None)));
    compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    })
}

#[test]
fn typed_records_adopt_the_views_uint_carrier() {
    let load = |after: ValueId| {
        Op::Mem(Box::new(MemAccess {
            after: EffectId(after),
            op: MemOp::Load,
            space: MemSpace::Buffer,
            descriptor: Some(ValueId(6)),
            sampler: None,
            address: Address::Offset { index: Some(ValueId(3)), offset: None, soffset: None, constant: 0 },
            data: Args::new(&[]),
            result: Some(Ty::U32),
            format: None,
            dmask: 0x1,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: view(0, DescKind::TypedBuffer, CompType::Uint, AccessRole::Read),
        }))
    };
    let p = again(&desc_word_module(), |m, _, _| {
        m.values[6].ty = Ty::Desc(DescKind::TypedBuffer);
        let id = ValueId(m.values.len() as u32);
        let store = *m.blocks[0].instructions.last().expect("the store");
        m.values.push(value(Ty::Effect, load(store)));
        m.blocks[0].instructions.push(id);
    });
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (images, f32_id) = storage_images(&out);
    let buffers: Vec<u32> = images.iter().filter(|i| i.0 == super::super::image::DIM_BUFFER).map(|i| i.1).collect();
    assert_eq!(buffers.len(), 1, "the record query and the load share one texel view: {images:?}");
    assert_ne!(buffers[0], f32_id, "a query never forces Float onto a Uint view");
    checked_and_valid(&p, &out);
}

/// `written[lane] = view[lane]`, a `ty` value of table entry 0 (a raw SRV) of root slot 0.
pub(super) fn raw_table_load_of(ty: Ty) -> WavePlan {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 0,
                index: ValueId(4),
                bounds: TableBounds::Header,
                kind: ResourceType::Srv,
            }),
        ),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(ty))),
        value(ty, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, access(MemOp::Store, 6, 3, &[7], None)),
    ]);
    let Op::Mem(a) = &mut values[6].op else { unreachable!() };
    a.descriptor = Some(ValueId(5));
    compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    })
}

/// 0873f80dd84a3c5c's shape: table 0 entry 129 as a CBV, read by `s_buffer_load_dwordx4` at byte 68 and by one
/// lane-offset `buffer_load_dword`; `kind` is the view the table entry declares.
fn constant_view_module(kind: ResourceType) -> WavePlan {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(129)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind }),
        ),
        value(Ty::Effect, access_at(MemOp::Load, 1, 3, 68, &[], Some(Ty::V(Scalar::U32, 4)))),
        value(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, access(MemOp::Load, 6, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::Effect, access(MemOp::Store, 8, 3, &[9], None)),
    ]);
    for at in [6, 8] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(5));
    }
    let Op::Mem(a) = &mut values[6].op else { unreachable!() };
    a.space = MemSpace::Scalar;
    a.address = Address::Offset { index: None, offset: None, soffset: None, constant: 68 };
    compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    })
}

/// v1 `note_constants`: a table constant view's dword, the end of its fixed-offset reads and its computed-offset reads,
/// which the host's constant check and the replacement fixtures size the view's CBV from.
#[test]
fn table_constant_views_report_their_fixed_read_end_and_computed_reads() {
    let p = constant_view_module(ResourceType::Cbv);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(out.reflection.constant_reads, [(0, 129 * super::super::TABLE_ENTRY_DWORDS, 84, 1)], "68 + 16 bytes, one lane read");
    checked_and_valid(&p, &out);
    let p = constant_view_module(ResourceType::Srv);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(out.reflection.constant_reads.is_empty(), "no SRV view is a constant view: {:?}", out.reflection.constant_reads);
}

#[test]
fn buffer_address_of_a_dynamic_table_entry_refuses() {
    let refused = try_again(&desc_word_module(), |m, _, _| {
        let Op::Descriptor(ResourceProvenance::Table { index, .. }) = &mut m.values[6].op else { unreachable!() };
        *index = ValueId(3);
    });
    let e = refused.err().expect("a lane-indexed entry has no record");
    assert!(format!("{e:?}").contains("table entry at a computed index"), "{e:?}");
}

/// An implicit-LOD sample in a compute entry of `size`, certified for linear compute derivatives.
fn compute_derivative_module(size: [u32; 3]) -> WavePlan {
    let implicit = ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false };
    compute_with(sampler_values([CLAMP, CLAMP, WRAP], vec![image_sample(1, 4, implicit)]), |m, o, r| {
        m.workgroup_size = Some(size);
        r.physical = Some(size);
        r.quad_derivatives = true;
        o.target.compute_derivative_group_linear = true;
    })
}

#[test]
fn compute_derivatives_declare_only_the_linear_group() {
    for size in [[8, 8, 1], [4, 1, 1]] {
        let p = compute_derivative_module(size);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{size:?}: {e:?}"));
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        let modes: Vec<u32> = all.iter().filter(|(o, _)| *o == op::EXECUTION_MODE).map(|(_, a)| a[1]).collect();
        let caps: Vec<u32> = all.iter().filter(|(o, _)| *o == op::CAPABILITY).map(|(_, a)| a[0]).collect();
        assert!(modes.contains(&5290), "DerivativeGroupLinearKHR: {modes:?}");
        assert!(!modes.contains(&5289) && !modes.contains(&super::super::super::types::mode::QUAD_DERIVATIVES), "{modes:?}");
        assert!(caps.contains(&5350) && !caps.contains(&5288) && !caps.contains(&5087), "{caps:?}");
        checked_and_valid(&p, &out);
    }
}

/// Stores of `buf[lane] = lane` under `And(EntryExec, Ballot(lane < 7))`, `AndN2(EntryExec, Ballot(group < 7))` and `Ballot(group < 7)`.
fn ballot_guarded_stores() -> Vec<Value> {
    let cmp = |a, b| Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(a), ValueId(b)]));
    let mask = |op, args: &[u32]| value(Ty::Mask, Op::Mask(op, Args::new(&args.iter().copied().map(ValueId).collect::<Vec<_>>())));
    let store = |after, lanes| {
        let mut s = access(MemOp::Store, after, 3, &[3], None);
        if let Op::Mem(a) = &mut s {
            a.lanes = ExecMask(ValueId(lanes));
        }
        value(Ty::Effect, s)
    };
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(7)),
        value(Ty::BOOL, cmp(3, 4)),
        mask(MaskOp::Ballot, &[5]),
        mask(MaskOp::And, &[0, 6]),
        store(1, 7),
        value(Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
        value(Ty::BOOL, cmp(9, 4)),
        mask(MaskOp::Ballot, &[10]),
        mask(MaskOp::AndN2, &[0, 11]),
        store(8, 12),
        store(13, 11),
    ]);
    values
}

#[test]
fn ballot_lane_masks_guard_effects_through_lane_bools_without_ballots() {
    let plans = [
        ("LanePairs", lane_pairs(ballot_guarded_stores())),
        ("Native w32", compute_with(ballot_guarded_stores(), |_, _, r| r.convergence = Convergence::Maximal)),
    ];
    for (name, p) in plans {
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        assert!(!all.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_BALLOT), "{name}: no wave mask is built");
        let halves = if name == "LanePairs" { 2 } else { 1 };
        assert_eq!(out.layout.guards.len(), 3 * halves, "{name}: every store stays guarded per half");
        p.check_emission(&out).unwrap_or_else(|e| panic!("{name}: trace refused {e:?}"));
        checked_and_valid(&p, &out);
    }
}

#[test]
fn lane_bit_data_reads_lane_bools_without_ballots() {
    let cmp = Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(4)]));
    let mask = |op, args: &[u32]| value(Ty::Mask, Op::Mask(op, Args::new(&args.iter().copied().map(ValueId).collect::<Vec<_>>())));
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(7)),
        value(Ty::BOOL, cmp),
        mask(MaskOp::Ballot, &[5]),
        mask(MaskOp::And, &[0, 6]),
        mask(MaskOp::LaneBit, &[7]),
        value(Ty::U32, Op::Select { condition: ValueId(8), yes: ValueId(3), no: ValueId(4) }),
        value(Ty::Effect, access(MemOp::Store, 1, 3, &[9], None)),
    ]);
    values[8].ty = Ty::BOOL;
    let p = compute_with(values, |_, o, r| {
        o.disable_opt = true;
        r.convergence = Convergence::Maximal;
    });
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    assert!(!all.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_BALLOT), "LaneBit reads the lane's own condition");
    checked_and_valid(&p, &out);
}
