use super::super::cfg::{BlockId, Edge, StructuredNode, Terminator};
use super::super::contracts::{
    CertifiedRoute, ComputeLimits, EntryFp32Mode, SpirvEmitter, TargetCaps, V2Error, WaveModel,
    WavePlan,
};
use super::super::host::{BlockImage, BlockRemap, PostRemap, SliceOwner};
use super::super::ir::{
    DescKind, DescriptorArm, DppCtrl, ExecMask, FetchGate, HostOp, Input, IntOp, Invalid, IoAccess, IoOp,
    LaneOp, MaskOp, Op, QuadPerm, ResourceProvenance, ScratchLoadKind, SysValue, Ty,
    UnlaunchedGate, ValueId, Width,
};
use super::super::wave::build;
use super::helpers::fixture::{ctx, insts, plan};
use super::types::{SCOPE_WORKGROUP, TypeKey, cap, dec, op, storage};
use super::{Ctx, Emitter, validate};
use crate::ResourceType;

fn strip_cap(words: &[u32], target: u32) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    let mut rest = &words[5..];
    while let Some(&w) = rest.first() {
        let n = (w >> 16) as usize;
        let (inst, next) = rest.split_at(n);
        rest = next;
        if (w as u16) == op::CAPABILITY && n == 2 && inst[1] == target {
            continue;
        }
        out.extend_from_slice(inst);
    }
    out
}

fn empty_ctx(p: &WavePlan) -> Ctx<'_> {
    let mut c = ctx(p);
    let entry = c.s.id();
    (c.entry_label, c.f.label, c.pre.label) = (entry, entry, entry);
    c
}

#[test]
fn verify_requires_regions_for_reachable_blocks_and_continue_targets() {
    let mut b = build::Build::cs(Width::W32, [32, 1, 1]);
    let condition = b.value(0, Ty::BOOL, Op::Bits(1));
    let head = b.block();
    let cont = b.block();
    let merge = b.block();
    b.jump(0, head);
    b.branch(head, condition, cont, merge);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge {
        to: BlockId(head),
        exec: ExecMask(ValueId(0)),
    });
    for block in [head, cont, merge] {
        b.effect_phi(block);
    }
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Return(BlockId(0))];
    assert_eq!(b.m.verify(), Err(Invalid::Region(BlockId(0))));
    b.m.regions.clear();
    assert_eq!(b.m.verify(), Err(Invalid::Region(BlockId(0))));
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    assert_eq!(b.m.verify(), Err(Invalid::Region(BlockId(cont))));
    b.m.regions.insert(2, StructuredNode::Block(BlockId(cont)));
    assert_eq!(b.m.verify(), Err(Invalid::Region(BlockId(cont))));
    b.m.regions.remove(2);
    let StructuredNode::Loop { body, .. } = &mut b.m.regions[1] else { unreachable!() };
    body.push(StructuredNode::Continue(BlockId(cont)));
    b.m.verify().unwrap();
}

#[test]
fn p0_5_loop_header_with_internal_cfg_split_emits_valid_trampoline() {
    let mut b = build::Build::ps(Width::W32);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, Op::Bits(4));
    let flag_word = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let cond = b.value(0, Ty::BOOL, build::cmp_eq(flag_word, zero));
    let [head, body, latch, brk, cont, merge] = std::array::from_fn(|_| b.block());
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    b.effect_phi(head);
    b.effect(head, |after| {
        Op::Io(Box::new(IoAccess {
            after,
            op: IoOp::Kill { condition: Some(cond) },
            lanes: ExecMask(ValueId(0)),
            guard: None,
        }))
    });
    b.jump(head, body);
    b.effect_phi(body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, build::args(&[i, one])));
    let stay = b.value(body, Ty::BOOL, build::cmp_lt(next, bound));
    b.branch(body, stay, latch, brk);
    b.effect_phi(latch);
    b.jump(latch, cont);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(i, vec![(build::edge_id(0, 0), zero), (build::edge_id(cont, 0), next)]);
    b.effect_phi(merge);
    b.effect(merge, |after| build::export(after, next));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: vec![],
                    no: vec![StructuredNode::Break(BlockId(brk))],
                    merge: BlockId(latch),
                },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    let opts = build::options(build::caps(Width::W32, true));
    let p = WavePlan::seal(CertifiedRoute::certify_selected(crate::v2::records_fixture::on_records(b.m), opts).unwrap());
    let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(insts(&enc.words[5..]).iter().any(|(o, _)| *o == op::LOOP_MERGE));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn single_block_loop_with_self_backedge_emits_valid_spirv() {
    let mut b = build::Build::cs(Width::W32, [32, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, Op::Bits(4));
    let head = b.block();
    let merge = b.block();
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    b.effect_phi(head);
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, build::args(&[i, one])));
    b.effect(head, |after| build::lds_store(after, zero, next));
    let stay = b.value(head, Ty::BOOL, build::cmp_lt(next, bound));
    b.branch(head, stay, head, merge);
    b.set_phi(i, vec![(build::edge_id(0, 0), zero), (build::edge_id(head, 0), next)]);
    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.lds_bytes = 4;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![],
            exit: vec![],
            continuing: BlockId(head),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();

    let mut opts = build::options(build::caps(Width::W32, true));
    opts.loops.limit = 0;
    let p = WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap());
    p.host().verify().unwrap();
    let check_emission = |plan: &WavePlan| {
        let enc = Emitter.encode(plan).unwrap();
        plan.check_emission(&enc).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    };
    let [_, StructuredNode::Loop { header, continuing, .. }, _] = p.module().regions.as_slice()
    else {
        panic!("expected a normalized loop");
    };
    let (header, continuing) = (*header, *continuing);
    assert_ne!(header, continuing);
    assert!(matches!(p.module().blocks[continuing.0].terminator, Terminator::Continue(e) if e.to == header));
    check_emission(&p);

    // Fuse the normalization bridge on the verified host to exercise the emitter's self-loop trampoline.
    let self_loop = p.rewrite_host_for_test(|host| {
        let m = &mut host.module;
        let bridge = m.blocks.pop().unwrap();
        assert_eq!(continuing.0, m.blocks.len());
        let &[token] = bridge.instructions.as_slice() else {
            panic!("expected a bridge with one effect phi");
        };
        let Op::Phi(incoming) = &m.values[token.index()].op else { panic!("expected effect phi") };
        let (original_edge, tail) = incoming[0];
        let Terminator::If { yes, .. } = &mut m.blocks[header.0].terminator else {
            panic!("expected the conditional backedge");
        };
        assert_eq!(yes.to, continuing);
        yes.to = header;
        let bridge_edge = build::edge_id(continuing.0, 0);
        for &id in &m.blocks[header.0].instructions {
            if let Op::Phi(arms) = &mut m.values[id.index()].op {
                let (edge, value) = arms.iter_mut().find(|(edge, _)| *edge == bridge_edge).unwrap();
                *edge = original_edge;
                if *value == token {
                    *value = tail;
                }
            }
        }
        let StructuredNode::Loop { continuing, body, .. } = &mut m.regions[1] else { unreachable!() };
        *continuing = header;
        body.clear();
        let mut dead = vec![false; m.values.len()];
        dead[token.index()] = true;
        let index = super::super::opt::remove_mapped(m, &dead).unwrap().unwrap();
        let block_count = m.blocks.len();
        host.apply_remap(&PostRemap::from_compaction(&index, &[])).unwrap();
        let images = (0..block_count).map(|b| BlockImage::Kept(BlockId(b)))
            .chain([BlockImage::Dropped]).collect();
        let blocks = BlockRemap::from_images(images, block_count).with_edge(bridge_edge, original_edge);
        host.apply_block_remap(&blocks).unwrap();
    }).unwrap();
    check_emission(&self_loop);
}

#[test]
fn p0_6_unsealed_lane_fetch_fails_closed_and_split_exchange_lanes_emit() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let dummy = [ValueId(0), ValueId(0), ValueId(0)];
    for lop in [
        LaneOp::Swizzle(0x041f),
        LaneOp::Bpermute,
        LaneOp::Dpp {
            ctrl: DppCtrl::RowMirror,
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: true,
            fetch_inactive: true,
        },
        LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true },
    ] {
        let Err(V2Error::Refused(r)) = c.lane(ValueId(0), lop, &dummy) else {
            panic!("{lop:?} must fail closed when unsealed");
        };
        assert_eq!(r.obligation, "unsealed lane fetch op");
    }

    let target = TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..build::caps(Width::W32, true)
    };
    let check_split = |m, label: &str, pred: fn(&ScratchLoadKind) -> bool| {
        let p = WavePlan::seal(CertifiedRoute::certify_selected(m, build::options(target)).unwrap());
        assert_eq!(p.execution().model, WaveModel::SplitExchange, "{label}");
        assert!(
            p.module().values.iter().any(|v| matches!(
                v.op,
                Op::Host(HostOp::ScratchLoad { ref kind, .. }) if pred(kind)
            )),
            "{label}: expected scratch load kind"
        );
        let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        p.check_emission(&enc).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{label}: {e}"));
        }
    };

    let lanes_read = {
        let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let mask63 = b.value(0, Ty::U32, Op::Bits(63));
        let rev = b.value(0, Ty::U32, Op::Int(IntOp::Xor, build::args(&[lane, mask63])));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, build::args(&[lane, rev])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[lane, two])));
        b.effect(0, |a| build::lds_store(a, addr, read));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check_split(lanes_read, "Lanes(Read)", |k| {
        matches!(k, ScratchLoadKind::Lanes { op: LaneOp::Read, .. })
    });

    let lanes_bpermute = {
        let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let mask63 = b.value(0, Ty::U32, Op::Bits(63));
        let rev = b.value(0, Ty::U32, Op::Int(IntOp::Xor, build::args(&[lane, mask63])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let byte_idx = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[rev, two])));
        let perm = b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, build::args(&[byte_idx, lane])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[lane, two])));
        b.effect(0, |a| build::lds_store(a, addr, perm));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check_split(lanes_bpermute, "Lanes(Bpermute)", |k| {
        matches!(k, ScratchLoadKind::Lanes { op: LaneOp::Bpermute, .. })
    });

    let mask_words = {
        let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c16 = b.value(0, Ty::U32, Op::Bits(16));
        let lt = b.value(0, Ty::BOOL, build::cmp_lt(lane, c16));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, build::args(&[lt])));
        let cnt = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, build::args(&[ballot])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[lane, two])));
        b.effect(0, |a| build::lds_store(a, addr, cnt));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check_split(mask_words, "MaskWords", |k| matches!(k, ScratchLoadKind::MaskWords { .. }));
}

#[test]
fn p0_7_orthogonal_fetch_gate_emits_and_invalid_exec_fails_closed() {
    let cs_plan = {
        let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let old = b.value(0, Ty::U32, Op::Bits(3));
        let dpp = LaneOp::Dpp {
            ctrl: DppCtrl::RowMirror,
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: false,
            fetch_inactive: false,
        };
        let r = b.value(0, Ty::U32, Op::Lane(dpp, build::args(&[lane, old])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[lane, two])));
        b.effect(0, |a| build::lds_store(a, addr, r));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        let opts = build::options(build::caps(Width::W64, true));
        WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap())
    };
    let mut cs_patched = false;
    let cs_both = cs_plan
        .rewrite_host_for_test(|h| {
            for v in &mut h.module.values {
                if let Op::Host(HostOp::LaneFetch { gate, .. }) = &mut v.op {
                    assert!(gate.exec.is_some(), "cs fetch_inactive=false must keep exec");
                    gate.unlaunched = UnlaunchedGate::Launched(7);
                    cs_patched = true;
                }
            }
        })
        .unwrap();
    assert!(cs_patched, "cs plan must contain a HostOp::LaneFetch");
    let enc = Emitter.encode(&cs_both).unwrap_or_else(|e| panic!("cs exchange: {e:?}"));
    cs_both.check_emission(&enc).unwrap_or_else(|e| panic!("cs exchange: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }

    let ps_plan = {
        let mut b = build::Build::ps(Width::W32);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::SampleId));
        let old = b.value(0, Ty::U32, Op::Bits(3));
        let dpp = LaneOp::Dpp {
            ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: false,
            fetch_inactive: false,
        };
        let r = b.value(0, Ty::U32, Op::Lane(dpp, build::args(&[x, old])));
        b.effect(0, |a| build::export(a, r));
        b.m.verify().unwrap();
        let opts = build::options(build::caps(Width::W32, true));
        WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap())
    };
    let mut ps_patched = false;
    let ps_both = ps_plan
        .rewrite_host_for_test(|h| {
            for v in &mut h.module.values {
                if let Op::Host(HostOp::LaneFetch { gate, .. }) = &mut v.op {
                    assert!(gate.exec.is_some(), "ps fetch_inactive=false must keep exec");
                    gate.unlaunched = UnlaunchedGate::Launched(5);
                    ps_patched = true;
                }
            }
        })
        .unwrap();
    assert!(ps_patched, "ps plan must contain a HostOp::LaneFetch");
    let enc_ps = Emitter.encode(&ps_both).unwrap_or_else(|e| panic!("ps quad: {e:?}"));
    ps_both.check_emission(&enc_ps).unwrap_or_else(|e| panic!("ps quad: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc_ps.words, "vulkan1.3").unwrap();
    }

    let (fetch_v, fetch_args) = ps_both
        .module()
        .values
        .iter()
        .enumerate()
        .find_map(|(i, v)| match v.op {
            Op::Host(HostOp::LaneFetch { args, .. }) => Some((ValueId(i as u32), args)),
            _ => None,
        })
        .unwrap();
    let mut c = empty_ctx(&ps_both);
    let s = fetch_args.as_slice();
    let permlane_args = [s[0], s[1], s[1]];
    let args_for = |lop| match lop {
        LaneOp::Permlane16 { .. } => permlane_args.as_slice(),
        LaneOp::Swizzle(_) => &s[..1],
        _ => s,
    };
    for lop in [
        LaneOp::Dpp {
            ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: false,
            fetch_inactive: false,
        },
        LaneOp::Dpp {
            ctrl: DppCtrl::RowMirror,
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: false,
            fetch_inactive: false,
        },
        LaneOp::Permlane16 { cross: true, fetch_inactive: false, bound_ctrl: true },
    ] {
        let Err(V2Error::Refused(r)) = c.lane_fetch(fetch_v, lop, args_for(lop), FetchGate::RUN) else {
            panic!("{lop:?} with missing exec must fail closed");
        };
        assert_eq!(r.obligation, "lane fetch missing exec mask");
    }
    let gate = FetchGate::exec(ValueId(0));
    for lop in [
        LaneOp::Swizzle(0x041f),
        LaneOp::Bpermute,
        LaneOp::Dpp {
            ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: true,
            fetch_inactive: true,
        },
        LaneOp::Dpp {
            ctrl: DppCtrl::RowMirror,
            row_mask: 0xf,
            bank_mask: 0xf,
            bound_ctrl: true,
            fetch_inactive: true,
        },
        LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true },
    ] {
        let Err(V2Error::Refused(r)) = c.lane_fetch(fetch_v, lop, args_for(lop), gate) else {
            panic!("{lop:?} with a spurious exec mask must fail closed");
        };
        assert_eq!(r.obligation, "lane fetch has spurious exec mask");
    }
}

#[test]
fn read_lane_refuses_missing_high_twin_in_single_owner_mode() {
    let mut b = build::Build::cs(Width::W64, [48, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let hi_lane = b.value(0, Ty::U32, Op::Bits(40));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, build::args(&[lane, hi_lane])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, build::args(&[lane, two])));
    b.effect(0, |after| build::lds_store(after, addr, read));
    b.m.lds_bytes = 256;

    let opts = build::paired(build::caps(Width::W32, true));
    let p = WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap());
    assert_eq!(p.execution().model, WaveModel::LanePairs);
    assert!(p.host().lowering_meta.single_owner_values);
    let lo = p
        .module()
        .values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.ty == Ty::U32)
        .map(|(i, _)| ValueId(i as u32))
        .find(|&id| p.host().origin_of(id).is_some_and(|o| o.owner == SliceOwner::Slice(0)))
        .expect("low-slice lane value");
    let p = p
        .rewrite_host_for_test(|h| {
            h.high_twin.remove(&lo);
        })
        .unwrap();
    let mut c = empty_ctx(&p);
    let Err(V2Error::Refused(r)) = c.lane(lo, LaneOp::Read, &[lo, lo]) else {
        panic!("cross-half read of an unpaired low-slice value must fail closed");
    };
    assert_eq!(r.obligation, "Slice(0) value missing high_twin");
    assert_eq!(r.offset, Some(p.module().values[lo.index()].offset));
}

#[test]
fn mem_plan_refuses_unsealed_metadata_even_with_a_plan() {
    let mut b = build::Build::cs(Width::W32, [32, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |after| build::lds_store(after, zero, lane));
    b.m.lds_bytes = 4;
    let opts = build::options(build::caps(Width::W32, true));
    let p = WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap());
    let store = p
        .module()
        .values
        .iter()
        .position(|v| matches!(v.op, Op::Mem(_)))
        .map(|i| ValueId(i as u32))
        .unwrap();
    assert!(ctx(&p).mem_plan_for(store).is_ok());

    let unsealed = p.rewrite_host_for_test(|h| h.mem_meta.sealed = false).unwrap();
    assert!(unsealed.host().mem_meta.mem_plan.contains_key(&store));
    let Err(V2Error::Refused(r)) = ctx(&unsealed).mem_plan_for(store) else {
        panic!("unsealed memory metadata with a plan must fail closed");
    };
    assert_eq!(r.obligation, "unsealed memory metadata");
    assert_eq!(r.offset, Some(unsealed.module().values[store.index()].offset));
}

#[test]
fn p1_2_missing_mem_plan_and_desc_repr_fail_closed() {
    let sealed = plan(EntryFp32Mode::Preserve);
    assert!(sealed.host().mem_meta.sealed);
    let c = ctx(&sealed);
    let Err(V2Error::Refused(r)) = c.mem_plan_for(ValueId(0)) else {
        panic!("missing mem_plan on sealed host must fail closed");
    };
    assert_eq!(r.obligation, "missing mem_plan for memory effect");

    let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let cond = b.value(0, Ty::BOOL, build::cmp_eq(u0, zero));
    let d0 = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Uav }),
    );
    let d1 = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: ResourceType::Uav }),
    );
    let [yes, no, merge] = std::array::from_fn(|_| b.block());
    b.branch(0, cond, yes, no);
    b.effect_phi(yes);
    b.jump(yes, merge);
    b.effect_phi(no);
    b.jump(no, merge);
    b.effect_phi(merge);
    let dphi = b.value(
        merge,
        Ty::Desc(DescKind::Buffer),
        Op::DescriptorPhi(vec![
            (build::edge_id(yes, 0), DescriptorArm::Bound(d0)),
            (build::edge_id(no, 0), DescriptorArm::Bound(d1)),
        ]),
    );
    let _ = dphi;
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    let opts = build::options(build::caps(Width::W64, true));
    let desc_plan = WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap());
    let unsealed = desc_plan.into_unlowered_for_test();
    let mut cu = ctx(&unsealed);
    assert!(cu.desc_repr(d0).is_none());
    let Err(V2Error::Refused(r)) = cu.value_ty(d0) else {
        panic!("descriptor value missing desc_repr must fail closed");
    };
    assert_eq!(r.obligation, "descriptor value missing desc_repr");
    let u = cu.s.u32();
    let Err(V2Error::Refused(r)) = cu.phi_null_val(dphi, u) else {
        panic!("descriptor phi missing desc_repr must fail closed");
    };
    assert_eq!(r.obligation, "descriptor phi missing desc_repr");
}

#[test]
fn p1_13_bitcast_memo_separates_entry_body_and_pre() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = empty_ctx(&p);
    let (u, f) = (c.s.u32(), c.s.f32());
    let var = c.s.global(storage::WORKGROUP, u);
    let x = c.pre.op(&mut c.s, op::LOAD, u, &[var]);
    let in_f = c.bitcast(f, x);
    let in_pre = c.mem_in_pre(|c| c.bitcast(f, x));
    assert_ne!(in_pre, in_f, "pre bitcast must not reuse a result emitted later in f");
    assert_eq!(c.mem_in_pre(|c| c.bitcast(f, x)), in_pre);
    assert_eq!(c.bitcast(f, x), in_f);
    assert!(insts(&c.pre.words).iter().any(|(o, a)| *o == op::BITCAST && a.get(1) == Some(&in_pre)));
    assert!(insts(&c.f.words).iter().any(|(o, a)| *o == op::BITCAST && a.get(1) == Some(&in_f)));
}

#[test]
fn p2_2_validate_catches_missing_capabilities() {
    let p = plan(EntryFp32Mode::Preserve);

    // Int64Atomics on OpAtomicStore
    let mut c = empty_ctx(&p);
    let u64_ty = c.s.u64();
    let var = c.s.global(storage::WORKGROUP, u64_ty);
    let (scope, sem) = (c.uc(SCOPE_WORKGROUP), c.uc(0));
    let val = c.s.constant(u64_ty, &[1, 0]);
    c.s.cap(cap::INT64_ATOMICS);
    c.f.raw(op::ATOMIC_STORE, &[var, scope, sem, val]);
    c.f.raw(op::RETURN, &[]);
    let words = c.assemble().unwrap();
    validate::check(&words, &c).unwrap();
    assert!(validate::check(&strip_cap(&words, cap::INT64_ATOMICS), &c).is_err());

    // StorageImageReadWithoutFormat on OpImageRead
    let mut c = empty_ctx(&p);
    let (f, i) = (c.s.f32(), c.s.i32());
    let (f4, i2) = (c.s.vec(f, 4), c.s.vec(i, 2));
    let z = c.s.ic(0);
    let coord = c.s.composite(i2, &[z, z]);
    let img = c.s.ty(TypeKey::Image {
        sampled: f,
        dim: 1,
        arrayed: false,
        ms: false,
        storage: true,
        depth: false,
    });
    let var = c.s.global(storage::UNIFORM_CONSTANT, img);
    let h = c.o(op::LOAD, img, &[var]);
    let _ = c.o(op::IMAGE_READ, f4, &[h, coord]);
    c.f.raw(op::RETURN, &[]);
    let words = c.assemble().unwrap();
    validate::check(&words, &c).unwrap();
    assert!(
        validate::check(&strip_cap(&words, cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT), &c).is_err()
    );

    // StorageImageWriteWithoutFormat on OpImageWrite
    let mut c = empty_ctx(&p);
    let (f, i) = (c.s.f32(), c.s.i32());
    let (f4, i2) = (c.s.vec(f, 4), c.s.vec(i, 2));
    let z = c.s.ic(0);
    let coord = c.s.composite(i2, &[z, z]);
    let texel = c.s.null(f4);
    let img = c.s.ty(TypeKey::Image {
        sampled: f,
        dim: 1,
        arrayed: false,
        ms: false,
        storage: true,
        depth: false,
    });
    let var = c.s.global(storage::UNIFORM_CONSTANT, img);
    let h = c.o(op::LOAD, img, &[var]);
    c.f.raw(op::IMAGE_WRITE, &[h, coord, texel]);
    c.f.raw(op::RETURN, &[]);
    let words = c.assemble().unwrap();
    validate::check(&words, &c).unwrap();
    assert!(
        validate::check(&strip_cap(&words, cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT), &c).is_err()
    );

    // ShaderNonUniform on NonUniform decoration (direct and implied)
    let mut c = empty_ctx(&p);
    let u = c.s.u32();
    let z = c.uc(0);
    let x = c.o(op::I_ADD, u, &[z, z]);
    c.s.decorate(x, dec::NON_UNIFORM, &[]);
    c.s.cap(cap::SHADER_NON_UNIFORM);
    c.f.raw(op::RETURN, &[]);
    let words = c.assemble().unwrap();
    validate::check(&words, &c).unwrap();
    assert!(validate::check(&strip_cap(&words, cap::SHADER_NON_UNIFORM), &c).is_err());

    let mut c_imp = empty_ctx(&p);
    let u = c_imp.s.u32();
    let z = c_imp.uc(0);
    let x = c_imp.o(op::I_ADD, u, &[z, z]);
    c_imp.s.decorate(x, dec::NON_UNIFORM, &[]);
    c_imp.s.cap(cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
    c_imp.f.raw(op::RETURN, &[]);
    let words_imp = c_imp.assemble().unwrap();
    validate::check(&words_imp, &c_imp).unwrap();

    // RuntimeDescriptorArray: single SSBO Block does not require it; runtime array of Block or Image does.
    let mut c_plain = empty_ctx(&p);
    let u = c_plain.s.u32();
    let rta_u = c_plain.s.ty(TypeKey::RuntimeArray(u, Some(4)));
    let block = c_plain.s.ty(TypeKey::Struct(vec![rta_u], true));
    let _ = c_plain.s.global(storage::STORAGE_BUFFER, block);
    c_plain.f.raw(op::RETURN, &[]);
    let words_plain = c_plain.assemble().unwrap();
    validate::check(&words_plain, &c_plain).unwrap();

    let mut c_ssbo = empty_ctx(&p);
    let u = c_ssbo.s.u32();
    let rta_u = c_ssbo.s.ty(TypeKey::RuntimeArray(u, Some(4)));
    let block = c_ssbo.s.ty(TypeKey::Struct(vec![rta_u], true));
    let desc_arr = c_ssbo.s.ty(TypeKey::RuntimeArray(block, None));
    let _ = c_ssbo.s.global(storage::STORAGE_BUFFER, desc_arr);
    c_ssbo.s.cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
    c_ssbo.f.raw(op::RETURN, &[]);
    let words_ssbo = c_ssbo.assemble().unwrap();
    validate::check(&words_ssbo, &c_ssbo).unwrap();
    assert!(validate::check(&strip_cap(&words_ssbo, cap::RUNTIME_DESCRIPTOR_ARRAY), &c_ssbo).is_err());

    let mut c_img = empty_ctx(&p);
    let f = c_img.s.f32();
    let img = c_img.s.ty(TypeKey::Image {
        sampled: f,
        dim: 1,
        arrayed: false,
        ms: false,
        storage: false,
        depth: false,
    });
    let img_arr = c_img.s.ty(TypeKey::RuntimeArray(img, None));
    let _ = c_img.s.global(storage::UNIFORM_CONSTANT, img_arr);
    c_img.s.cap(cap::RUNTIME_DESCRIPTOR_ARRAY);
    c_img.f.raw(op::RETURN, &[]);
    let words_img = c_img.assemble().unwrap();
    validate::check(&words_img, &c_img).unwrap();
    assert!(validate::check(&strip_cap(&words_img, cap::RUNTIME_DESCRIPTOR_ARRAY), &c_img).is_err());
}
