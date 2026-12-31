use super::*;
use super::super::super::super::cfg::{BlockId, StructuredNode};
use super::super::super::Emitter;
use super::super::super::super::schedule::Lanes;
use super::super::super::types::op;
use crate::{HwStage, ResourceType};

/// Ids a module decorates `NonUniform`, reading the view at the heap place `make` builds; the loaded word goes to a table entry.
fn non_uniform_ids(stage: HwStage, make: impl FnOnce(&mut super::super::super::super::wave::build::Build) -> ValueId) -> usize {
    use super::super::super::super::wave::{Wave, build::*};
    let mut b = if stage == HwStage::Ps { Build::ps(Width::W32) } else { Build::cs(Width::W32, [64, 1, 1]) };
    let index = make(&mut b);
    let off = b.value(0, Ty::U32, Op::Bits(16));
    let src = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Heap { index, kind: ResourceType::Srv }),
    );
    let ld = b.effect(0, |after| buffer_load(after, src, off, ValueId(0), false));
    if let Op::Mem(a) = &mut b.m.values[ld.index()].op {
        a.result = Some(Ty::U32);
    }
    let x = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
    let at = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
    b.effect(0, |after| global_store(after, at, x));
    crate::v2::records_fixture::lay_out(&mut b.m);
    b.m.verify().unwrap();
    let mut opts = options(caps(Width::W32, true));
    opts.disable_opt = true;
    let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap_or_else(|e| panic!("{stage:?}: {e:?}")));
    let out = Emitter.encode(&plan).unwrap_or_else(|e| panic!("{stage:?}: {e:?}"));
    checked_and_valid(&plan, &out);
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    all.iter().filter(|(o, a)| *o == op::DECORATE && a[1] == super::super::dec::NON_UNIFORM).count()
}

#[test]
fn only_workgroup_or_draw_uniform_slots_drop_non_uniform() {
    let user = |b: &mut super::super::super::super::wave::build::Build| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = |b: &mut super::super::super::super::wave::build::Build| b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave_only = |b: &mut super::super::super::super::wave::build::Build| {
        let l = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[l])))
    };
    let constant = |b: &mut super::super::super::super::wave::build::Build| b.value(0, Ty::U32, Op::Bits(3));
    assert_eq!(non_uniform_ids(HwStage::Cs, user), 0, "a user-data index is workgroup-uniform on compute");
    assert_eq!(non_uniform_ids(HwStage::Cs, constant), 0);
    assert!(non_uniform_ids(HwStage::Cs, lane) > 0, "a lane index stays NonUniform");
    assert!(non_uniform_ids(HwStage::Cs, wave_only) > 0, "a wave-uniform index is not workgroup-uniform");
    assert_eq!(non_uniform_ids(HwStage::Ps, user), 0, "a user-data index is one per draw");
    let primitive = |b: &mut super::super::super::super::wave::build::Build| {
        let face = b.value(0, Ty::U32, Op::Sys(SysValue::FrontFacing));
        b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[face])))
    };
    assert!(non_uniform_ids(HwStage::Ps, primitive) > 0, "the first lane's face is not the draw's");
    assert_eq!(non_uniform_ids(HwStage::Ps, constant), 0, "a constant place is uniform on every stage");
}

/// A divergent branch joining constant `0`/`1` descriptor indices at its post-dominator stays `NonUniform`, even in a single-subgroup workgroup.
#[test]
fn divergent_phi_descriptor_index_keeps_non_uniform_on_single_subgroup() {
    use super::super::super::super::wave::{Wave, build::*};
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sixteen = b.value(0, Ty::U32, Op::Bits(16));
    let cond = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, sixteen])));
    let then_b = b.block();
    let else_b = b.block();
    let merge_b = b.block();
    b.branch(0, cond, then_b, else_b);
    b.effect_phi(then_b);
    let idx0 = b.value(then_b, Ty::U32, Op::Bits(0));
    b.jump(then_b, merge_b);
    b.effect_phi(else_b);
    let idx1 = b.value(else_b, Ty::U32, Op::Bits(1));
    b.jump(else_b, merge_b);
    b.effect_phi(merge_b);
    let phi_idx = b.phi(merge_b, Ty::U32);
    b.set_phi(phi_idx, vec![(edge_id(then_b, 0), idx0), (edge_id(else_b, 0), idx1)]);
    b.close_effect_phis();
    let src = b.value(
        merge_b,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 0,
            index: phi_idx,
            bounds: TableBounds::Header,
            kind: crate::ResourceType::Srv,
        }),
    );
    let zero = b.value(merge_b, Ty::U32, Op::Bits(0));
    let ld = b.effect(merge_b, |after| buffer_load(after, src, zero, ValueId(0), false));
    let x = b.value(merge_b, Ty::U32, Op::Loaded(EffectId(ld)));
    let at = b.value(merge_b, Ty::S(Scalar::U64), Op::Bits(0x1000));
    b.effect(merge_b, |after| global_store(after, at, x));
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_b))],
            no: vec![StructuredNode::Block(BlockId(else_b))],
            merge: BlockId(merge_b),
        },
        StructuredNode::Return(BlockId(merge_b)),
    ];
    crate::v2::records_fixture::lay_out(&mut b.m);
    b.m.verify().unwrap();
    let mut opts = options(caps(Width::W32, true));
    opts.disable_opt = true;
    let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap());
    let out = Emitter.encode(&plan).unwrap();
    checked_and_valid(&plan, &out);
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let nu = all.iter().filter(|(o, a)| *o == op::DECORATE && a[1] == super::super::dec::NON_UNIFORM).count();
    assert!(nu > 0, "divergent Phi descriptor index at single-subgroup join must emit NonUniform");
}

/// Table 0 entry 0 read as `n` dwords at `LocalId << 4`; elements `picks` summed into entry 1 at `LocalId`.
fn extract_load_plan(n: u8, picks: &[u8], robust: bool) -> WavePlan {
    use super::super::super::super::wave::build::*;
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, four])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let src = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Srv }),
    );
    let ty = Ty::V(Scalar::U32, n);
    let ld = b.effect(0, |after| buffer_load(after, src, off, ValueId(0), false));
    if let Op::Mem(a) = &mut b.m.values[ld.index()].op {
        a.result = Some(ty);
    }
    let x = b.value(0, ty, Op::Loaded(EffectId(ld)));
    let mut sum = None;
    for &index in picks {
        let e = b.value(0, Ty::U32, Op::Extract { value: x, index });
        sum = Some(match sum {
            None => e,
            Some(s) => b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s, e]))),
        });
    }
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let dst = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one, bounds: TableBounds::Header, kind: ResourceType::Uav }),
    );
    let sum = sum.expect("a pick");
    b.effect(0, |after| super::device_barrier::on(dst.0, access(MemOp::Store, after.0.0, lid.0, &[sum.0], None)));
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    b.m.verify().unwrap();
    let m = b.m;
    compute_with(m.values.clone(), |into, o, _| {
        *into = m;
        o.robust_ssbo_loads = robust;
    })
}

#[test]
fn unpaired_multi_dword_loads_read_only_their_extracted_dwords() {
    for robust in [false, true] {
        for (n, picks) in [(4, &[0u8, 2][..]), (4, &[0, 1, 2, 3][..]), (12, &[9][..]), (12, &[1, 8][..])] {
            let p = extract_load_plan(n, picks, robust);
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
            checked_and_valid(&p, &out);
            for lane in [0u64, 5, 31] {
                let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &|_| 1 << 20, word: &ssbo_host::word, rba2: robust };
                let did = spv_eval::run(&out.words, &host);
                let dwords: Vec<u64> = picks.iter().map(|&pick| 4 * lane + u64::from(pick)).collect();
                let sum = dwords.iter().map(|&d| ssbo_host::word(ssbo_host::SRC, d)).sum();
                assert_eq!(did.reads, dwords.iter().map(|&d| (ssbo_host::SRC, d)).collect::<Vec<_>>(), "robust={robust} x{n} {picks:?} lane={lane}");
                assert_eq!(did.writes, [(ssbo_host::DST, lane / 4, sum)], "robust={robust} x{n} {picks:?} lane={lane}");
            }
        }
    }
}

#[test]
fn paired_multi_dword_loads_keep_every_dword_for_the_emission_trace() {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::V(Scalar::U32, 4)))),
        value(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(4)))),
        value(Ty::U32, Op::Extract { value: ValueId(5), index: 0 }),
        value(Ty::U32, Op::Bits(256)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(7)]))),
        value(Ty::Effect, access(MemOp::Store, 4, 8, &[6], None)),
    ]);
    let p = lane_pairs(values);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    use super::super::super::super::host::SliceOwner;
    let loads: Vec<_> = shapes(&out).into_iter().filter(|s| s.2 == EffectKind::Load).collect();
    let words: Vec<_> = loads.iter().map(|s| (s.1, owner_of(&p, s.0), s.3)).collect();
    assert_eq!(
        words,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), 4),
            (Lanes::Native, Some(SliceOwner::Slice(1)), 4),
        ],
        "both halves bind all four dwords"
    );
    assert_ne!(loads[0].0, loads[1].0, "each half has its own single-owner load");
    checked_and_valid(&p, &out);
}

#[test]
fn ssbo_load_cse_deduplicates_within_block_and_invalidates_on_store_or_barrier() {
    use super::super::super::super::wave::build::*;
    #[derive(Clone, Copy)]
    enum Mode {
        Plain,
        StoreBetween,
        BarrierBetween,
        Glc,
    }
    for robust in [false, true] {
        for mode in [Mode::Plain, Mode::StoreBetween, Mode::BarrierBetween, Mode::Glc] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let four = b.value(0, Ty::U32, Op::Bits(4));
            let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, four])));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let one = b.value(0, Ty::U32, Op::Bits(1));
            let src = b.value(
                0,
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Srv }),
            );
            let dst = b.value(
                0,
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one, bounds: TableBounds::Header, kind: ResourceType::Uav }),
            );
            let glc = matches!(mode, Mode::Glc);
            let ld1 = b.effect(0, |after| buffer_load(after, src, off, ValueId(0), false));
            if let Op::Mem(a) = &mut b.m.values[ld1.index()].op {
                a.result = Some(Ty::U32);
                a.flags.glc = glc;
            }
            let x1 = b.value(0, Ty::U32, Op::Loaded(EffectId(ld1)));
            let mut barrier_id = None;
            match mode {
                Mode::StoreBetween => {
                    b.effect(0, |after| {
                        let Op::Mem(mut a) = access(MemOp::Store, after.0.0, off.0, &[x1.0], None) else { unreachable!() };
                        a.descriptor = Some(dst);
                        Op::Mem(a)
                    });
                }
                Mode::BarrierBetween => {
                    let bar = b.effect(0, |after| {
                        Op::Io(Box::new(IoAccess {
                            after,
                            op: IoOp::Barrier { scope: BarrierScope::Workgroup },
                            lanes: ExecMask(ValueId(0)),
                            guard: None,
                        }))
                    });
                    barrier_id = Some(bar);
                }
                Mode::Plain | Mode::Glc => {}
            }
            let ld2 = b.effect(0, |after| buffer_load(after, src, off, ValueId(0), false));
            if let Op::Mem(a) = &mut b.m.values[ld2.index()].op {
                a.result = Some(Ty::U32);
                a.flags.glc = glc;
            }
            let x2 = b.value(0, Ty::U32, Op::Loaded(EffectId(ld2)));
            let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x1, x2])));
            b.effect(0, |after| {
                let Op::Mem(mut a) = access(MemOp::Store, after.0.0, off.0, &[sum.0], None) else { unreachable!() };
                a.descriptor = Some(dst);
                Op::Mem(a)
            });
            b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            b.m.verify().unwrap();
            let m = b.m;
            let p = compute_with(m.values.clone(), |into, o, req| {
                *into = m;
                o.robust_ssbo_loads = robust;
                if let Some(bar) = barrier_id {
                    req.barriers = BarrierTrace(vec![bar]);
                }
            });
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("robust={robust}: {e:?}"));
            checked_and_valid(&p, &out);
            if matches!(mode, Mode::Plain) {
                let lens = |_: u64| 1 << 20;
                for lane in [0u64, 3, 17] {
                    let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: robust };
                    let tr = spv_eval::run(&out.words, &host);
                    let want = ssbo_host::word(ssbo_host::SRC, 4 * lane).wrapping_mul(2);
                    assert_eq!(tr.writes, vec![(ssbo_host::DST, 4 * lane, want)]);
                }
            }
        }
    }
}

#[test]
fn guarded_phi_elides_zero_select_and_cross_block_idom_deduplicates_bitcasts() {
    use super::super::super::super::wave::build::*;
    let d2 = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let v4f = Ty::V(Scalar::F32, 4);
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let zero_u = b.value(0, Ty::U32, Op::Bits(0));
    let one_u = b.value(0, Ty::U32, Op::Bits(1));
    let sixteen = b.value(0, Ty::U32, Op::Bits(16));
    let pred = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, sixteen])));
    let branch_cond = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[wgid, zero_u])));
    let src_img = b.value(
        0,
        d2,
        Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero_u, bounds: TableBounds::Header, kind: ResourceType::Srv }),
    );
    let dst_img = b.value(
        0,
        d2,
        Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one_u, bounds: TableBounds::Header, kind: ResourceType::Uav }),
    );
    let ld = b.effect(0, |after| {
        let Op::Mem(mut a) = image_access(MemOp::Image(ImageOp::Load { mip: false }), after.0.0, src_img.0, None, [lid.0, zero_u.0], &[], Some(v4f)) else { unreachable!() };
        a.guard = Some(pred);
        Op::Mem(a)
    });
    let tex = b.value(0, v4f, Op::Loaded(EffectId(ld)));
    let ch0 = b.value(0, Ty::F32, Op::Extract { value: tex, index: 0 });
    let ch1 = b.value(0, Ty::F32, Op::Extract { value: tex, index: 1 });
    let pos_zero = b.value(0, Ty::F32, Op::Bits(u64::from(0.0f32.to_bits())));
    let neg_zero = b.value(0, Ty::F32, Op::Bits(u64::from((-0.0f32).to_bits())));
    let sel_pos = b.value(0, Ty::F32, Op::Select { condition: pred, yes: ch0, no: pos_zero });
    let sel_neg = b.value(0, Ty::F32, Op::Select { condition: pred, yes: ch1, no: neg_zero });
    let cast0 = b.value(0, Ty::F32, Op::Bitcast(lid));
    let px0 = b.value(0, v4f, Op::Compose(vec![sel_pos, sel_neg, cast0, cast0]));
    b.effect(0, |after| image_access(MemOp::Image(ImageOp::Store { mip: false }), after.0.0, dst_img.0, None, [lid.0, zero_u.0], &[px0.0], None));
    let [yes, no, merge] = [b.block(), b.block(), b.block()];
    b.branch(0, branch_cond, yes, no);
    b.effect_phi(yes);
    let cast1 = b.value(yes, Ty::F32, Op::Bitcast(lid));
    let px1 = b.value(yes, v4f, Op::Compose(vec![cast1, cast1, cast1, cast1]));
    b.effect(yes, |after| image_access(MemOp::Image(ImageOp::Store { mip: false }), after.0.0, dst_img.0, None, [lid.0, one_u.0], &[px1.0], None));
    b.jump(yes, merge);
    b.effect_phi(no);
    b.jump(no, merge);
    b.effect_phi(merge);
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    let m = b.m;
    let p = compute_with(m.values.clone(), |into, o, _| {
        *into = m;
        o.disable_opt = false;
    });
    let out = Emitter.encode(&p).unwrap();
    let id_of = |v: ValueId| {
        out.layout
            .values
            .iter()
            .find_map(|&(l, x, id)| (l == Lanes::Native && x == v).then_some(id))
            .unwrap_or_else(|| panic!("missing emitted id for {v:?}"))
    };
    let compose_in = |block: usize| {
        p.module().blocks[block]
            .instructions
            .iter()
            .find_map(|&v| match &p.module().values[v.index()].op {
                Op::Compose(parts) if p.module().values[v.index()].ty == v4f => Some(parts.as_slice()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing v4f Compose in block {block}"))
    };
    let select_yes = |v: ValueId| match &p.module().values[v.index()].op {
        Op::Select { yes, .. } => *yes,
        other => panic!("expected Select for {v:?}: {other:?}"),
    };
    let px0_parts = compose_in(0);
    let px1_parts = compose_in(yes);
    let (sel_pos, sel_neg, cast0) = (px0_parts[0], px0_parts[1], px0_parts[2]);
    let (ch0, ch1) = (select_yes(sel_pos), select_yes(sel_neg));
    assert_eq!(id_of(sel_pos), id_of(ch0), "+0.0 select after guarded load folds directly to ch0");
    assert_ne!(id_of(sel_neg), id_of(ch1), "-0.0 select after guarded load stays distinct");
    assert!(
        px1_parts[0] == cast0 && id_of(px1_parts[0]) == id_of(cast0),
        "cross-block OpBitcast of dominating lid deduplicates"
    );
    checked_and_valid(&p, &out);
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap();
    }
}

#[test]
fn ssbo_ro_decorates_ro_and_immutable_cbv_but_never_writable_ssbo() {
    /// Nearer constants are read by address, through no variable.
    const FAR: i32 = vesuvite_gpu_abi::push_plan::CONSTANT_END as i32;
    // Static-bounds CBV load alongside a writable UAV buffer store: CBV uses NonWritable SsboRo,
    // while the writable store uses writable Ssbo (never decorated NonWritable).
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Static(8), kind: ResourceType::Cbv }),
        ),
        value(Ty::Effect, access_at(MemOp::Load, 1, 3, FAR, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, access(MemOp::Store, 6, 3, &[7], None)),
    ]);
    if let Op::Mem(a) = &mut values[6].op {
        a.descriptor = Some(ValueId(5));
        a.space = MemSpace::Scalar;
        a.address = Address::Offset { index: None, offset: None, soffset: None, constant: FAR };
    }
    let p = compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    });
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let ro_vars: FxSet<u32> = all
        .iter()
        .filter(|(o, a)| *o == op::DECORATE && a[1] == super::super::dec::NON_WRITABLE)
        .map(|(_, a)| a[0])
        .collect();
    let ro_blocks: FxSet<u32> = all
        .iter()
        .filter(|(o, a)| *o == op::MEMBER_DECORATE && a[1] == 0 && a[2] == super::super::dec::NON_WRITABLE)
        .map(|(_, a)| a[0])
        .collect();
    assert!(!ro_vars.is_empty(), "static-bounds CBV load emits a NonWritable SSBO variable");
    assert!(!ro_blocks.is_empty(), "static-bounds CBV load emits a NonWritable SSBO block member");
    let stored_ptrs: FxSet<u32> = all.iter().filter(|(o, _)| *o == op::STORE).map(|(_, a)| a[0]).collect();
    for (o, a) in &all {
        if *o == op::ACCESS_CHAIN && stored_ptrs.contains(&a[1]) {
            assert!(!ro_vars.contains(&a[2]), "writable SSBO store must never target NonWritable variable");
        }
    }
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }

    // Purely read-only buffer shader (buffer load -> LDS store, zero buffer writes): uses NonWritable SsboRo.
    let mut ro_vals = pairs_prefix();
    ro_vals.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Srv }),
        ),
        value(Ty::Effect, access_at(MemOp::Load, 1, 3, 16, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(
            Ty::Effect,
            Op::Mem(Box::new(MemAccess {
                after: EffectId(ValueId(6)),
                op: MemOp::Store,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: ValueId(3), offsets: [0, 0] },
                data: Args::new(&[ValueId(7)]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            })),
        ),
    ]);
    if let Op::Mem(a) = &mut ro_vals[6].op {
        a.descriptor = Some(ValueId(5));
    }
    let p_ro = compute_with(ro_vals, |m, _, _| {
        m.lds_bytes = 256;
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    });
    let out_ro = Emitter.encode(&p_ro).unwrap_or_else(|e| panic!("{e:?}"));
    let all_ro = super::super::super::helpers::fixture::insts(&out_ro.words[5..]);
    assert!(
        all_ro.iter().any(|(o, a)| *o == op::DECORATE && a[1] == super::super::dec::NON_WRITABLE),
        "read-only buffer shader emits a NonWritable SSBO variable"
    );
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out_ro.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }

    let mut c = super::super::super::helpers::fixture::ctx(&p_ro);
    let rep_var = c.mem_loop_report(0, 0, [1, 2, 3, 4]);
    let rep_ann = super::super::super::helpers::fixture::insts(&c.s.annotations);
    assert!(
        !rep_ann.iter().any(|(o, a)| *o == op::DECORATE && a[0] == rep_var && a[1] == super::super::dec::NON_WRITABLE),
        "mem_loop_report must use writable VarKey::Ssbo"
    );
}
