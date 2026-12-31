use super::super::super::cfg::{BlockId, Edge, StructuredNode as N, Terminator};
use super::super::super::contracts::*;
use super::super::super::wave::{Wave, build::*};
use super::super::helpers::fixture::insts;
use super::super::{Emitter, ProgramEmitter};
use super::op;
use crate::HwStage;

const HASH: u64 = 0x0123_4567_89ab_cdef;

/// `do { i += 1 } while (i < bound)` then a store of `i` after the loop; `nested` exits under a flag test, as an irreducible entry dispatch does.
fn loop_plan(stage: HwStage, bound: Op, nested: bool, loops: LoopPolicy) -> WavePlan {
    loop_plan_with(stage, bound, nested, loops, true)
}

/// `loop_plan`, reading `i` from LDS after the loop instead of writing it when `!writes`.
fn loop_plan_with(stage: HwStage, bound: Op, nested: bool, loops: LoopPolicy, writes: bool) -> WavePlan {
    let mut b = match stage {
        HwStage::Ps => Build::ps(Width::W32),
        _ => Build::cs(Width::W32, [32, 1, 1]),
    };
    b.m.lds_bytes = 4;
    let blocks: Vec<usize> = (0..if nested { 9 } else { 6 }).map(|_| b.block()).collect();
    let [head, body, brk, cont, merge, latch] = [blocks[0], blocks[1], blocks[2], blocks[3], blocks[4], blocks[5]];
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, bound);
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    b.jump(head, body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    b.jump(latch, cont);
    let (test_block, stay_to) = if nested {
        let [skip, inner, inner_merge] = [blocks[6], blocks[7], blocks[8]];
        let flag_word = b.value(body, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let flag = b.value(body, Ty::BOOL, cmp_eq(flag_word, zero));
        b.branch(body, flag, skip, inner);
        b.jump(skip, latch);
        b.jump(inner_merge, latch);
        (inner, inner_merge)
    } else {
        (body, latch)
    };
    let stay = b.value(test_block, Ty::BOOL, cmp_lt(next, bound));
    b.branch(test_block, stay, stay_to, brk);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    for &k in &blocks {
        b.effect_phi(k);
    }
    match stage {
        _ if !writes => b.effect(merge, |after| lds_load(after, next)),
        HwStage::Ps => b.effect(merge, |after| export(after, next)),
        _ => b.effect(merge, |after| lds_store(after, zero, next)),
    };
    b.close_effect_phis();
    let exit = |test: usize, merge_of: usize| N::If {
        header: BlockId(test),
        yes: vec![],
        no: vec![N::Break(BlockId(brk))],
        merge: BlockId(merge_of),
    };
    let body_nodes = if nested {
        vec![
            N::If {
                header: BlockId(body),
                yes: vec![N::Block(BlockId(blocks[6]))],
                no: vec![exit(blocks[7], blocks[8]), N::Block(BlockId(blocks[8]))],
                merge: BlockId(latch),
            },
            N::Block(BlockId(latch)),
            N::Continue(BlockId(cont)),
        ]
    } else {
        vec![exit(body, latch), N::Block(BlockId(latch)), N::Continue(BlockId(cont))]
    };
    b.m.regions = vec![
        N::Block(BlockId(0)),
        N::Loop {
            header: BlockId(head),
            body: body_nodes,
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        N::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    let mut o = options(caps(Width::W32, false));
    o.loops = loops;
    WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), o).unwrap_or_else(|e| panic!("{e:?}")))
}

fn dynamic() -> Op {
    Op::Input(Input::UserSgpr(0))
}

/// Encode with the program hash, check the trace, and validate when a validator is present.
fn encode(p: &WavePlan) -> Encoded {
    let enc = ProgramEmitter { report_hash: HASH, origins: false }.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("trace refused {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    enc
}

#[test]
fn stage_limits_follow_v1() {
    let d = LoopPolicy::DEFAULT;
    let limits = [HwStage::Ps, HwStage::Vs, HwStage::Ms, HwStage::Gs, HwStage::Cs].map(|s| d.stage_limit(s));
    assert_eq!(limits, [128, 256, 256, 256, 4096]);
    let named = LoopPolicy { limit: 77, ..d };
    assert_eq!(named.stage_limit(HwStage::Ps), 77);
    assert_eq!(LoopPolicy { limit: 0, ..d }.stage_limit(HwStage::Cs), 0);
}

#[test]
fn dynamic_loops_get_the_stage_cap_with_exact_provenance() {
    for (stage, limit) in [(HwStage::Cs, 4096), (HwStage::Ps, 128)] {
        let p = loop_plan(stage, dynamic(), false, LoopPolicy::DEFAULT);
        let enc = encode(&p);
        assert_eq!(enc.loop_caps.len(), 1, "{stage:?}");
        assert_eq!(enc.loop_caps[0].limit, limit, "{stage:?}");
        assert!(
            !p.module().values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LoopReport { .. }))),
            "{stage:?}: no report without a slot"
        );
    }
}

#[test]
fn nested_exits_are_steered_by_every_test_on_their_path() {
    let p = loop_plan(HwStage::Cs, dynamic(), true, LoopPolicy::DEFAULT);
    let enc = encode(&p);
    assert_eq!(enc.loop_caps.iter().map(|c| c.limit).collect::<Vec<_>>(), [4096]);
}

#[test]
fn counted_loops_and_limit_zero_emit_no_cap() {
    let counted = loop_plan(HwStage::Cs, Op::Bits(4), false, LoopPolicy::DEFAULT);
    let enc = encode(&counted);
    assert!(enc.loop_caps.is_empty(), "a literal count keeps no cap");
    let huge = loop_plan(HwStage::Cs, Op::Bits(u64::from(u32::MAX)), false, LoopPolicy::DEFAULT);
    assert_eq!(encode(&huge).loop_caps.len(), 1, "a count past 1 << 20 passes is capped");
    let off = LoopPolicy { limit: 0, ..LoopPolicy::DEFAULT };
    let enc = encode(&loop_plan(HwStage::Cs, dynamic(), false, off));
    assert!(enc.loop_caps.is_empty());
    let named = LoopPolicy { limit: 77, ..LoopPolicy::DEFAULT };
    let enc = encode(&loop_plan(HwStage::Ps, dynamic(), false, named));
    assert_eq!(enc.loop_caps.len(), 1);
    assert_eq!(enc.loop_caps[0].limit, 77);
}

#[test]
fn report_slot_stores_the_v1_entry_when_the_cap_hits() {
    let loops = LoopPolicy { report_slot: Some(3), ..LoopPolicy::DEFAULT };
    let p = loop_plan(HwStage::Cs, dynamic(), false, loops);
    let enc = encode(&p);
    assert_eq!(enc.loop_caps.len(), 1, "{:?}", enc.loop_caps);
    assert!(p.host().lowering_meta.loop_cap_guards[0].has_report);
    assert!(
        p.module()
            .values
            .iter()
            .any(|v| matches!(v.op, Op::Host(HostOp::LoopReport { slot: 3, .. }))),
        "loop report op lowered into module"
    );
    let quiet = loop_plan_with(HwStage::Cs, dynamic(), false, loops, false);
    let quiet_enc = encode(&quiet);
    assert_eq!(quiet_enc.loop_caps.len(), 1);
    assert!(quiet.host().lowering_meta.loop_cap_guards[0].has_report);
    assert!(
        quiet
            .module()
            .values
            .iter()
            .any(|v| matches!(v.op, Op::Host(HostOp::LoopReport { slot: 3, .. }))),
        "quiet loop report op lowered into module"
    );
    let unhashed = Emitter.encode(&p).unwrap();
    assert_eq!(unhashed.loop_caps, enc.loop_caps);
}

const OP_TYPE_BOOL: u16 = 20;

/// Every typed result id: (opcode, result type).
fn defs(all: &[(u16, Vec<u32>)]) -> std::collections::HashMap<u32, (u16, u32)> {
    let types: std::collections::HashSet<u32> = all.iter().filter(|(o, _)| (19..=39).contains(o)).map(|(_, a)| a[0]).collect();
    all.iter()
        .filter(|(o, a)| *o >= 41 && !matches!(*o, 71 | 72) && a.len() > 1 && types.contains(&a[0]))
        .map(|(o, a)| (a[1], (*o, a[0])))
        .collect()
}

fn type_id(all: &[(u16, Vec<u32>)], opcode: u16) -> u32 {
    all.iter().find(|(o, a)| *o == opcode && (opcode != op::TYPE_FLOAT || a[1] == 32)).map(|(_, a)| a[0]).expect("type declared")
}

#[test]
fn loop_back_edge_phis_name_their_definitions_without_copies() {
    for nested in [false, true] {
        let enc = encode(&loop_plan(HwStage::Cs, dynamic(), nested, LoopPolicy::DEFAULT));
        let all = insts(&enc.words[5..]);
        let defs = defs(&all);
        let adds: Vec<u32> = all.iter().filter(|(o, _)| *o == op::I_ADD).map(|(_, a)| a[1]).collect();
        let back = all.iter().filter(|(o, _)| *o == op::PHI).flat_map(|(_, a)| a[2..].iter().step_by(2).copied().collect::<Vec<_>>());
        for x in back {
            assert!(defs.contains_key(&x), "nested={nested}: phi operand {x} names a defined id");
        }
        assert!(
            all.iter().any(|(o, a)| *o == op::PHI && a[2..].iter().step_by(2).any(|x| adds.contains(x))),
            "nested={nested}: the counter phi reads the increment directly"
        );
    }
}

/// `p = phi(EXEC, w)` heading a loop whose header stores under `p`, `w` a word mask the body reads from a user SGPR.
fn word_mask_loop_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 4;
    let [head, body, brk, cont, merge, latch] = [(); 6].map(|_| b.block());
    for k in [head, body, brk, cont, merge, latch] {
        b.effect_phi(k);
    }
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let bound = b.value(0, Ty::U32, dynamic());
    b.jump(0, head);
    let i = b.phi(head, Ty::U32);
    let p = b.phi(head, Ty::Mask);
    b.effect(head, |after| {
        let mut store = lds_store(after, zero, i);
        if let Op::Mem(a) = &mut store {
            a.lanes = ExecMask(p);
        }
        store
    });
    b.jump(head, body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let bits = b.value(body, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let w = b.value(body, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bits])));
    let stay = b.value(body, Ty::BOOL, cmp_lt(next, bound));
    b.branch(body, stay, latch, brk);
    b.jump(latch, cont);
    let to = |t: usize| Edge { to: BlockId(t), exec: ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = Terminator::Break(to(merge));
    b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.set_phi(p, vec![(edge_id(0, 0), ValueId(0)), (edge_id(cont, 0), w)]);
    b.close_effect_phis();
    let exit = N::If { header: BlockId(body), yes: vec![], no: vec![N::Break(BlockId(brk))], merge: BlockId(latch) };
    b.m.regions = vec![
        N::Block(BlockId(0)),
        N::Loop {
            header: BlockId(head),
            body: vec![exit, N::Block(BlockId(latch)), N::Continue(BlockId(cont))],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        N::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), options(caps(Width::W32, false))).unwrap_or_else(|e| panic!("{e:?}")))
}

#[test]
fn a_word_mask_lane_bool_phi_reads_its_back_edge_bit_without_a_copy() {
    let enc = encode(&word_mask_loop_plan());
    let all = insts(&enc.words[5..]);
    let (bool_ty, defs) = (type_id(&all, OP_TYPE_BOOL), defs(&all));
    let bool_phis: Vec<&Vec<u32>> = all.iter().filter(|(o, a)| *o == op::PHI && a[0] == bool_ty).map(|(_, a)| a).collect();
    assert!(!bool_phis.is_empty(), "the store's lane mask joins as a per-lane bool");
    for phi in bool_phis {
        for x in phi[2..].iter().step_by(2) {
            assert!(defs.contains_key(x), "bool phi operand {x} names a defined id");
        }
    }
}
