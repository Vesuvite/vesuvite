use super::war::{War, war_shape};
use super::{lds_loop, table};
use crate::ResourceType;
use crate::v2::contracts::V2Error;
use crate::v2::ir::{EffectId, FxSet, Input, IntOp, MaskOp, MemOp, Module, Op, SysValue, Ty, ValueId, Width};
use crate::v2::schedule::Action;
use crate::v2::wave::barriers::fences::{aliasing_write_before, broadcast_load, stable_loads, war_load};
use crate::v2::wave::barriers::{BarrierPlan, NON_UNIFORM_CONTROL, Uniformity, Visit, positions};
use crate::v2::wave::build::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bcast {
    /// `x = uav[0]; if any(entry & ballot(x == 0)) { barrier }; uav[0] = lane`: the group writes what it read.
    SameAddrWritten,
    /// As `SameAddrWritten`, inside a uniform loop; the write follows the loop.
    InLoop,
    /// The group also writes the address before the read.
    WrittenBefore,
    /// The read runs under a lane-dependent branch.
    Divergent,
    /// Each lane reads its own address.
    PerLane,
    /// Only part of the wave reads.
    Partial,
    /// A uniform value guards the read.
    Guarded,
}

pub(super) fn store_at(b: &mut Build, block: usize, descriptor: ValueId, data: ValueId) -> ValueId {
    let zero = b.value(block, Ty::U32, Op::Bits(0));
    b.effect(block, |after| {
        let Op::Mem(mut a) = buffer_load(after, descriptor, zero, ValueId(0), false) else { unreachable!() };
        a.op = MemOp::Store;
        a.data = args(&[data]);
        a.result = None;
        Op::Mem(a)
    })
}

/// The `Bcast` shape at guest Wave64 over two waves; returns the module and the read.
fn broadcast_shape(shape: Bcast) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let half = b.value(0, Ty::U32, Op::Bits(64));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let d = table(&mut b, 1, ResourceType::Uav);
    if shape == Bcast::WrittenBefore {
        store_at(&mut b, 0, d, lane);
    }
    let mut skip = None;
    let lb = match shape {
        Bcast::Divergent => {
            let c = b.value(0, Ty::BOOL, cmp_lt(lane, half));
            let body = b.block();
            let rest = b.block();
            b.branch(0, c, body, rest);
            b.effect_phi(body);
            b.jump(body, rest);
            b.effect_phi(rest);
            skip = Some(rest);
            body
        }
        Bcast::InLoop => {
            let header = b.block();
            b.jump(0, header);
            b.effect_phi(header);
            header
        }
        _ => 0,
    };
    let address = match shape {
        Bcast::PerLane => b.value(lb, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, four]))),
        _ => zero,
    };
    let lanes = match shape {
        Bcast::Partial => {
            let lt = b.value(lb, Ty::BOOL, cmp_lt(lane, half));
            b.value(lb, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])))
        }
        _ => ValueId(0),
    };
    let guard = (shape == Bcast::Guarded).then(|| b.value(lb, Ty::BOOL, cmp_lt(zero, user)));
    let read = b.effect(lb, |after| {
        let Op::Mem(mut a) = buffer_load(after, d, address, lanes, false) else { unreachable!() };
        a.guard = guard;
        Op::Mem(a)
    });
    let x = b.value(lb, Ty::U32, Op::Loaded(EffectId(read)));
    let eq = b.value(lb, Ty::BOOL, cmp_eq(x, zero));
    let ballot = b.value(lb, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let masked = b.value(lb, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
    let any = b.value(lb, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
    let then = b.block();
    let join = b.block();
    b.branch(lb, any, then, join);
    b.effect_phi(then);
    b.effect(then, barrier);
    b.jump(then, join);
    b.effect_phi(join);
    let tail = if shape == Bcast::InLoop {
        let i = b.phi(lb, Ty::U32);
        let next = b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        let more = b.value(join, Ty::BOOL, cmp_lt(next, user));
        let exit = b.block();
        b.branch(join, more, lb, exit);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(join, 0), next)]);
        b.effect_phi(exit);
        exit
    } else if let Some(rest) = skip {
        b.jump(join, rest);
        rest
    } else {
        join
    };
    store_at(&mut b, tail, d, lane);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, read)
}

#[test]
fn leader_broadcast_stabilizes_a_uniform_load_the_group_later_writes() {
    for shape in [Bcast::SameAddrWritten, Bcast::InLoop] {
        let (m, read) = broadcast_shape(shape);
        let u = Uniformity::analyze(&m);
        let Err(V2Error::Refused(r)) = BarrierPlan::certify(&m, &u) else {
            panic!("{shape:?}: the later write keeps the read unstable on its own");
        };
        assert_eq!(r.obligation, NON_UNIFORM_CONTROL, "{shape:?}");
        let at = positions(&m);
        assert!(!war_load(&m, &at, &u, read), "{shape:?}: a buffer read is never a WAR load");
        let (u, plan) = BarrierPlan::plan(&m).unwrap_or_else(|e| panic!("{shape:?}: {e:?}"));
        assert_eq!(plan.broadcast_loads(&m), FxSet::from_iter([read]), "{shape:?}");
        assert!(plan.war_loads(&m).is_empty(), "{shape:?}");
        assert!(u.value[read.index()], "{shape:?}: the broadcast value is workgroup-uniform");
        let (_, visit) = plan.visits.iter().find(|(x, _)| *x == read).unwrap();
        let schedule = crate::v2::schedule::WaveSchedule::lower(
            &m,
            crate::v2::contracts::WaveModel::Native(Width::W64),
            &plan,
            None,
        );
        let steps: Vec<_> = schedule.blocks.iter().flat_map(|b| &b.steps).collect();
        let load = steps.iter().position(|s| s.value == read && s.action == Action::Load).unwrap();
        assert_eq!(steps[load].lanes, crate::v2::schedule::Lanes::Native, "{shape:?}: one leader load");
        let fences = match visit {
            Visit::Once => 1,
            Visit::Loop { .. } => 2,
        };
        assert_eq!(usize::from(shape == Bcast::InLoop) + 1, fences, "{shape:?}");
        for k in 1..=fences {
            assert_eq!((steps[load + k].action, steps[load + k].value), (Action::Barrier, read), "{shape:?}");
        }
        assert_ne!(steps.get(load + fences + 1).map(|s| s.value), Some(read), "{shape:?}");
    }
}

#[test]
fn leader_broadcast_refuses_written_divergent_per_lane_partial_and_guarded_reads() {
    for shape in [Bcast::WrittenBefore, Bcast::Divergent, Bcast::PerLane, Bcast::Partial, Bcast::Guarded] {
        let (m, read) = broadcast_shape(shape);
        let at = positions(&m);
        let u = Uniformity::analyze(&m);
        assert!(!broadcast_load(&m, &at, &u, read), "{shape:?}");
        let Err(V2Error::Refused(_)) = BarrierPlan::plan(&m) else {
            panic!("{shape:?} must stay refused");
        };
        assert!(BarrierPlan::certify_with(&m, &u, &[read]).is_err(), "{shape:?}: a forced broadcast fails closed");
    }
}

#[test]
fn leader_broadcast_is_never_used_where_uniformity_or_war_suffices() {
    for shape in [War::Unwritten, War::Clean, War::LoopFenced] {
        let (m, ..) = war_shape(shape);
        assert!(BarrierPlan::plan(&m).unwrap().1.broadcast_loads(&m).is_empty(), "{shape:?}");
    }
    let (m, ..) = lds_loop(true, true, false);
    assert!(BarrierPlan::plan(&m).unwrap().1.broadcast_loads(&m).is_empty());
}

#[test]
fn leader_broadcast_emits_and_passes_the_emission_trace() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{WaveLowering, WavePlan};
    use crate::v2::wave::Wave;
    for width in [Width::W64, Width::W32] {
        let (mut m, _) = broadcast_shape(Bcast::SameAddrWritten);
        m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(1))], no: vec![], merge: BlockId(2) },
            StructuredNode::Return(BlockId(2)),
        ];
        let mut target = caps(width, true);
        target.zero_init_workgroup_memory = true;
        let route = Wave.lower(on_records(m), options(target)).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        let plan = WavePlan::seal(route);
        assert!(
            plan.execution().barriers.0.iter().any(|id| {
                plan.schedule().broadcast_loads.contains(id)
                    && matches!(&plan.module().values[id.index()].op, Op::Mem(a) if a.op == MemOp::Load)
            }),
            "{width:?}"
        );
        let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.view().words, "vulkan1.3").unwrap_or_else(|e| panic!("{width:?}: {e}"));
        }
    }
}

#[test]
fn uniformity_keeps_bits_constant_uniform_in_divergent_block() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let head = b.block();
    let join = b.block();
    let arm = b.block();
    let exit = b.block();
    b.jump(0, head);
    b.effect_phi(head);
    let k2 = b.value(head, Ty::U32, Op::Bits(2));
    let div = b.value(head, Ty::BOOL, cmp_lt(lane, k2));
    b.branch(head, div, head, join);
    b.effect_phi(join);
    let uni_cond = b.value(join, Ty::BOOL, cmp_lt(user, k2));
    b.branch(join, uni_cond, arm, exit);
    b.effect_phi(arm);
    b.effect(arm, barrier);
    b.jump(arm, exit);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    let u = Uniformity::analyze(&b.m);
    assert!(!u.block[head], "divergent loop header block is non-uniform");
    assert!(u.value[k2.index()], "literal Op::Bits constant must remain workgroup-uniform in any block");
    assert!(u.value[uni_cond.index()] && u.block[arm], "branch on UserSgpr < Bits(2) must keep barrier block uniform");
    assert!(BarrierPlan::certify(&b.m, &u).is_ok());
}

pub(super) fn table_with_kind(b: &mut Build, entry: u64, kind: ResourceType, desc: DescKind) -> ValueId {
    let index = b.value(0, Ty::U32, Op::Bits(entry));
    let bounds = TableBounds::Header;
    b.value(0, Ty::Desc(desc), Op::Descriptor(ResourceProvenance::Table { slot: 0, index, kind, bounds }))
}

fn typed_image_access(
    after: EffectId,
    op: MemOp,
    descriptor: ValueId,
    zero: ValueId,
    data: &[ValueId],
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Image,
        descriptor: Some(descriptor),
        sampler: None,
        address: Address::Image {
            coords: vec![zero, zero],
            offset: None,
            bias: None,
            compare: None,
            lod: matches!(op, MemOp::Image(ImageOp::Load { .. })).then_some(zero),
            gradients: Vec::new(),
        },
        data: args(data),
        result: matches!(op, MemOp::Image(ImageOp::Load { .. })).then_some(Ty::U32),
        format: None,
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn f533_buffer_global_and_typed_buffer_writes_invalidate_buffer_loads() {
    #[derive(Clone, Copy, Debug)]
    enum ReadKind {
        CbvBuffer,
        SrvBuffer,
        DistinctUavBuffer,
        SrvScalar,
        SrvTypedBuffer,
    }
    #[derive(Clone, Copy, Debug)]
    enum WriteKind {
        None,
        DistinctUavBuffer,
        GlobalBda,
        DistinctUavTypedBuffer,
        Flat,
    }
    for read_kind in [
        ReadKind::CbvBuffer,
        ReadKind::SrvBuffer,
        ReadKind::DistinctUavBuffer,
        ReadKind::SrvScalar,
        ReadKind::SrvTypedBuffer,
    ] {
        for write_kind in [
            WriteKind::None,
            WriteKind::DistinctUavBuffer,
            WriteKind::GlobalBda,
            WriteKind::DistinctUavTypedBuffer,
            WriteKind::Flat,
        ] {
            let mut b = Build::cs(Width::W64, [128, 1, 1]);
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let ptr = b.value(0, Ty::U64, Op::Bits(0));
            match write_kind {
                WriteKind::None => {}
                WriteKind::DistinctUavBuffer => {
                    let w = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::Buffer);
                    store_at(&mut b, 0, w, lane);
                }
                WriteKind::GlobalBda => {
                    b.effect(0, |after| global_store(after, ptr, lane));
                }
                WriteKind::DistinctUavTypedBuffer => {
                    let w = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::TypedBuffer);
                    b.effect(0, |after| {
                        typed_image_access(after, MemOp::Image(ImageOp::Store { mip: false }), w, zero, &[lane])
                    });
                }
                WriteKind::Flat => {
                    b.effect(0, |after| {
                        let Op::Mem(mut a) = global_store(after, ptr, lane) else { unreachable!() };
                        a.space = MemSpace::Flat;
                        Op::Mem(a)
                    });
                }
            }
            let load = match read_kind {
                ReadKind::CbvBuffer => {
                    let d = table_with_kind(&mut b, 1, ResourceType::Cbv, DescKind::Buffer);
                    b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), false))
                }
                ReadKind::SrvBuffer => {
                    let d = table_with_kind(&mut b, 1, ResourceType::Srv, DescKind::Buffer);
                    b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), false))
                }
                ReadKind::DistinctUavBuffer => {
                    let d = table_with_kind(&mut b, 1, ResourceType::Uav, DescKind::Buffer);
                    b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), false))
                }
                ReadKind::SrvScalar => {
                    let d = table_with_kind(&mut b, 1, ResourceType::Srv, DescKind::Buffer);
                    b.effect(0, |after| buffer_load(after, d, zero, ValueId(0), true))
                }
                ReadKind::SrvTypedBuffer => {
                    let d = table_with_kind(&mut b, 1, ResourceType::Srv, DescKind::TypedBuffer);
                    b.effect(0, |after| {
                        typed_image_access(after, MemOp::Image(ImageOp::Load { mip: false }), d, zero, &[])
                    })
                }
            };
            b.close_effect_phis();
            b.m.verify().unwrap();
            let at = positions(&b.m);
            let expected_stable = matches!(write_kind, WriteKind::None);
            assert_eq!(
                stable_loads(&b.m, &at)[load.index()],
                expected_stable,
                "F533 stable_loads: {read_kind:?} with {write_kind:?}"
            );
            assert_eq!(
                aliasing_write_before(&b.m, &at, load),
                !expected_stable,
                "F533 aliasing_write_before: {read_kind:?} with {write_kind:?}"
            );
            if !matches!(read_kind, ReadKind::SrvTypedBuffer) {
                let u = Uniformity::analyze(&b.m);
                assert_eq!(
                    broadcast_load(&b.m, &at, &u, load),
                    expected_stable,
                    "F533 broadcast_load: {read_kind:?} with {write_kind:?}"
                );
            }
        }
    }
}

#[test]
fn f533_flat_write_invalidates_image_loads_while_uav_image_write_allows_srv_or_distinct_image() {
    let img = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    #[derive(Clone, Copy, Debug)]
    enum Case {
        SrvWithFlatBefore,
        UavWithFlatBefore,
        SrvWithSameBindingUavImage,
        SrvWithDistinctUavImage,
        UavWithDistinctUavImage,
        UavWithSameBindingUavImage,
        SrvWithDistinctUavImageAndFlatAfter,
    }
    for (case, expect_stable, expect_alias_before) in [
        (Case::SrvWithFlatBefore, false, true),
        (Case::UavWithFlatBefore, false, true),
        (Case::SrvWithSameBindingUavImage, true, false),
        (Case::SrvWithDistinctUavImage, true, false),
        (Case::UavWithDistinctUavImage, true, false),
        (Case::UavWithSameBindingUavImage, false, true),
        (Case::SrvWithDistinctUavImageAndFlatAfter, false, false),
    ] {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let ptr = b.value(0, Ty::U64, Op::Bits(0));
        let emit_flat = |b: &mut Build| {
            b.effect(0, |after| {
                let Op::Mem(mut a) = global_store(after, ptr, lane) else { unreachable!() };
                a.space = MemSpace::Flat;
                Op::Mem(a)
            });
        };
        let emit_img_store = |b: &mut Build, entry: u64| {
            let w = table_with_kind(b, entry, ResourceType::Uav, img);
            b.effect(0, |after| {
                typed_image_access(after, MemOp::Image(ImageOp::Store { mip: false }), w, zero, &[lane])
            });
        };
        match case {
            Case::SrvWithFlatBefore | Case::UavWithFlatBefore => emit_flat(&mut b),
            Case::SrvWithSameBindingUavImage | Case::UavWithSameBindingUavImage => emit_img_store(&mut b, 1),
            Case::SrvWithDistinctUavImage
            | Case::UavWithDistinctUavImage
            | Case::SrvWithDistinctUavImageAndFlatAfter => emit_img_store(&mut b, 2),
        }
        let read_res = match case {
            Case::SrvWithFlatBefore
            | Case::SrvWithSameBindingUavImage
            | Case::SrvWithDistinctUavImage
            | Case::SrvWithDistinctUavImageAndFlatAfter => ResourceType::Srv,
            Case::UavWithFlatBefore
            | Case::UavWithDistinctUavImage
            | Case::UavWithSameBindingUavImage => ResourceType::Uav,
        };
        let r = table_with_kind(&mut b, 1, read_res, img);
        let load = b.effect(0, |after| {
            typed_image_access(after, MemOp::Image(ImageOp::Load { mip: false }), r, zero, &[])
        });
        if matches!(case, Case::SrvWithDistinctUavImageAndFlatAfter) {
            emit_flat(&mut b);
        }
        b.close_effect_phis();
        b.m.verify().unwrap();
        let at = positions(&b.m);
        assert_eq!(stable_loads(&b.m, &at)[load.index()], expect_stable, "{case:?} stable_loads");
        assert_eq!(aliasing_write_before(&b.m, &at, load), expect_alias_before, "{case:?} aliasing_write_before");
    }
}
