use super::*;
use super::super::super::Emitter;
use super::super::super::types::op;
use crate::ResourceType;

/// A 2D SRV read by one access `op` with view evidence `comp`, the result `ty` and `d16`.
fn one_srv_access(op: MemOp, comp: CompType, ty: Ty, d16: bool, dmask: u8) -> WavePlan {
    let shape = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let mut access = image_access(op, 1, 4, None, [2, 2], &[], Some(ty));
    if let Op::Mem(a) = &mut access {
        a.view = view(0, shape, comp, AccessRole::Read);
        a.flags.d16 = d16;
        a.dmask = dmask;
    }
    compute_w32(vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(shape),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(3), bounds: TableBounds::Header, kind: ResourceType::Srv }),
        ),
        value(Ty::Effect, access),
        value(ty, Op::Loaded(EffectId(ValueId(5)))),
    ])
}

/// `(sampled type of every sampled OpTypeImage, the f32 id)`.
fn sampled_images(out: &Encoded) -> (Vec<u32>, u32) {
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let f32_id = all.iter().find(|(o, a)| *o == op::TYPE_FLOAT && a[1] == 32).map(|(_, a)| a[0]).unwrap_or(0);
    (all.iter().filter(|(o, a)| *o == op::TYPE_IMAGE && a[6] == 1).map(|(_, a)| a[1]).collect(), f32_id)
}

/// L4: a group joins in v1's place priority, and a proven integer view is never widened to float behind bind's back.
#[test]
fn texel_groups_join_float_over_sint_over_uint_and_keep_proven_integer_views() {
    use super::super::Texel::{Float, Sint, Uint};
    use super::super::image::{access_texel, texel_join};
    for (a, b, want) in [(Uint, Float, Float), (Sint, Uint, Sint), (Sint, Float, Float), (Uint, Uint, Uint)] {
        assert_eq!((texel_join(a, b), texel_join(b, a)), (want, want), "{a:?} {b:?}");
    }
    let shape = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let Op::Mem(mut a) = image_access(MemOp::Image(ImageOp::Load { mip: false }), 1, 4, None, [2, 2], &[], None) else {
        unreachable!()
    };
    a.view = view(0, shape, CompType::Uint, AccessRole::Read);
    a.flags.d16 = true;
    assert_eq!(access_texel(&a), Some(Uint), "a d16 integer view bind proved stays integer");
}

/// a d16 image read (bind types it float) and a size-only query both take a float image.
#[test]
fn d16_image_reads_and_size_queries_without_integer_evidence_use_float_images() {
    let load = MemOp::Image(ImageOp::Load { mip: false });
    for (what, p) in [
        ("d16 load", one_srv_access(load, CompType::Float, Ty::V(Scalar::U16, 3), true, 7)),
        ("resinfo", one_srv_access(MemOp::Image(ImageOp::GetResinfo), CompType::Uint, Ty::V(Scalar::U32, 2), false, 3)),
    ] {
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let (images, f32_id) = sampled_images(&out);
        assert_eq!(images, [f32_id], "{what}");
        checked_and_valid(&p, &out);
    }
    let p = one_srv_access(load, CompType::Uint, Ty::V(Scalar::U32, 3), false, 7);
    let (images, f32_id) = sampled_images(&Emitter.encode(&p).unwrap());
    assert!(images.len() == 1 && images[0] != f32_id, "a full-width read keeps the bit-exact Uint carrier");
}

/// d16 image load texels narrow via exact RTZ rather than driver-dependent RTNE (`PackHalf2x16` / `OpFConvert`).
#[test]
fn d16_image_load_narrows_texel_channels_by_rtz() {
    let shape = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    // Three f32 values whose binary16 RTZ and RTNE results differ:
    //   0x3f80_3000 -> RTZ 0x3c01 (RTNE 0x3c02)
    //   0x4105_7000 -> RTZ 0x482b (RTNE 0x482c)
    //   0x477f_f000 -> RTZ 0x7bff (RTNE 0x7c00 +Inf)
    let texel = [0x3f80_3000u32, 0x4105_7000, 0x477f_f000, 0];
    let want0 = (0x482bu32 << 16) | 0x3c01;
    let want1 = 0x7bffu32;
    for half in [false, true] {
        let mut b = super::super::super::super::wave::build::Build::cs(Width::W32, [32, 1, 1]);
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let four = b.value(0, Ty::U32, Op::Bits(4));
        let zero_f16 = b.value(0, Ty::F16, Op::Bits(0));
        let img_desc = b.value(
            0,
            Ty::Desc(shape),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Srv }),
        );
        let dst_desc = b.value(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one, bounds: TableBounds::Header, kind: ResourceType::Uav }),
        );
        let load = b.effect(0, |after| {
            let mut op = image_access(
                MemOp::Image(ImageOp::Load { mip: false }),
                after.0.0,
                img_desc.0,
                None,
                [zero.0, zero.0],
                &[],
                Some(Ty::V(Scalar::F16, 3)),
            );
            if let Op::Mem(a) = &mut op {
                a.view = view(0, shape, CompType::Float, AccessRole::Read);
                a.flags.d16 = true;
                a.dmask = 7;
            }
            op
        });
        let loaded = b.value(0, Ty::V(Scalar::F16, 3), Op::Loaded(EffectId(load)));
        let c0 = b.value(0, Ty::F16, Op::Extract { value: loaded, index: 0 });
        let c1 = b.value(0, Ty::F16, Op::Extract { value: loaded, index: 1 });
        let c2 = b.value(0, Ty::F16, Op::Extract { value: loaded, index: 2 });
        let p01 = b.value(0, Ty::V(Scalar::F16, 2), Op::Compose(vec![c0, c1]));
        let w0 = b.value(0, Ty::U32, Op::Bitcast(p01));
        let p2z = b.value(0, Ty::V(Scalar::F16, 2), Op::Compose(vec![c2, zero_f16]));
        let w1 = b.value(0, Ty::U32, Op::Bitcast(p2z));
        let store_at = |after: EffectId, off: ValueId, word: ValueId| {
            let Op::Mem(mut a) = access(MemOp::Store, after.0.0, 0, &[word.0], None) else { unreachable!() };
            a.descriptor = Some(dst_desc);
            a.address = Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 };
            Op::Mem(a)
        };
        b.effect(0, |after| store_at(after, zero, w0));
        b.effect(0, |after| store_at(after, four, w1));
        b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        b.m.verify().unwrap_or_else(|e| panic!("half={half}: {e:?}"));
        let m = b.m;
        let values = m.values.clone();
        let p = compute_with(values, move |into, o, _| {
            *into = m;
            o.target.profile = SpirvProfile::new(true, false, true, half, false, false);
        });
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("half={half}: {e:?}"));
        checked_and_valid(&p, &out);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("half={half}: {e}"));
        }
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane: 0, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
        let tr = spv_eval::run_with_image_fetch(&out.words, &host, texel);
        assert_eq!(tr.writes, vec![(ssbo_host::DST, 0, want0), (ssbo_host::DST, 1, want1)], "half={half}: d16 image load must narrow by RTZ");
    }
}
