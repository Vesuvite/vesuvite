use super::*;

#[test]
fn w7a_arm_has_barrier_loop_admits_barrier_free_loop_inside_rendezvous_if() {
    use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wg = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let cond = b.value(0, Ty::BOOL, cmp_eq(wg, zero));
    let (yes, lhead, lbody, llatch, lbrk, lcont, lmerge, merge) = (b.block(), b.block(), b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
    b.branch(0, cond, yes, merge);
    b.effect_phi(yes);
    let x = b.value(yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    b.jump(yes, lhead);
    b.effect_phi(lhead);
    let i = b.phi(lhead, Ty::U32);
    let acc = b.phi(lhead, Ty::U32);
    b.jump(lhead, lbody);
    b.effect_phi(lbody);
    let next = b.value(lbody, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let next_acc = b.value(lbody, Ty::U32, Op::Int(IntOp::Add, args(&[acc, x])));
    let stay = b.value(lbody, Ty::BOOL, cmp_lt(next, four));
    b.branch(lbody, stay, llatch, lbrk);
    b.effect_phi(llatch);
    b.jump(llatch, lcont);
    b.effect_phi(lbrk);
    b.m.blocks[lbrk].terminator = Terminator::Break(Edge { to: BlockId(lmerge), exec: ExecMask(ValueId(0)) });
    b.effect_phi(lcont);
    b.m.blocks[lcont].terminator = Terminator::Continue(Edge { to: BlockId(lhead), exec: ExecMask(ValueId(0)) });
    b.set_phi(i, vec![(edge_id(yes, 0), zero), (edge_id(lcont, 0), next)]);
    b.set_phi(acc, vec![(edge_id(yes, 0), zero), (edge_id(lcont, 0), next_acc)]);
    b.effect_phi(lmerge);
    b.jump(lmerge, merge);
    b.effect_phi(merge);
    let joined = b.phi(merge, Ty::U32);
    b.set_phi(joined, vec![(edge_id(0, 1), zero), (edge_id(lmerge, 0), next_acc)]);
    let two = b.value(merge, Ty::U32, Op::Bits(2));
    let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(merge, |a| lds_store(a, addr, joined));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::Block(BlockId(yes)),
                StructuredNode::Loop {
                    header: BlockId(lhead),
                    body: vec![
                        StructuredNode::If { header: BlockId(lbody), yes: vec![], no: vec![StructuredNode::Break(BlockId(lbrk))], merge: BlockId(llatch) },
                        StructuredNode::Block(BlockId(llatch)),
                        StructuredNode::Continue(BlockId(lcont)),
                    ],
                    exit: vec![],
                    continuing: BlockId(lcont),
                    merge: BlockId(lmerge),
                },
                StructuredNode::Block(BlockId(lmerge)),
            ],
            no: vec![],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    let (plan, _) = emitted_with(b.m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
    assert_eq!(plan.route().exchange.as_ref().unwrap().rendezvous.len(), 1);
}

#[test]
fn w7a_global_vmem_cross_instruction_device_fence_covers_forward_and_reverse_loop_paths() {
    use crate::ResourceType;
    use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
    use crate::v2::ir::{Address, DescKind, MemAccess, MemFlags, MemOp, MemSpace, ResourceProvenance, TableBounds};
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let uav = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Uav }));
    let (head, body, latch, brk, cont, exit) = (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let i = b.phi(head, Ty::U32);
    b.jump(head, body);
    b.effect_phi(body);
    let w = b.effect(body, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Store, space: MemSpace::Buffer, descriptor: Some(uav), sampler: None,
        address: Address::Offset { index: None, offset: Some(i), soffset: None, constant: 0 },
        data: args(&[lane]), result: None, format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let r = b.effect(body, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Load, space: MemSpace::Buffer, descriptor: Some(uav), sampler: None,
        address: Address::Offset { index: None, offset: Some(zero), soffset: None, constant: 0 },
        data: Args::new(&[]), result: Some(Ty::U32), format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let loaded = b.value(body, Ty::U32, Op::Loaded(EffectId(r)));
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let stay = b.value(body, Ty::BOOL, cmp_lt(next, four));
    b.branch(body, stay, latch, brk);
    b.effect_phi(latch);
    b.jump(latch, cont);
    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(exit), exec: ExecMask(ValueId(0)) });
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.effect_phi(exit);
    let two = b.value(exit, Ty::U32, Op::Bits(2));
    let laddr = b.value(exit, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(exit, |after| lds_store(after, laddr, loaded));
    b.m.lds_bytes = 256;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If { header: BlockId(body), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch) },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    let (plan, enc) = emitted_with(b.m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
    let ex = plan.route().exchange.as_ref().unwrap();
    let fenced: Vec<ValueId> = ex.sites.iter().filter(|s| s.exchange == Exchange::Fenced).map(|s| s.value).collect();
    assert!(fenced.contains(&r) && fenced.contains(&w), "both forward (w->r) and reverse backedge (r->w) must be fenced: {fenced:?}");
    let mut consts = std::collections::HashMap::new();
    let mut pos = 5usize;
    let mut device_fences = 0usize;
    while pos < enc.words.len() {
        let word = enc.words[pos];
        let (o, len) = ((word & 0xffff) as u16, (word >> 16) as usize);
        if o == 43 && len == 4 {
            consts.insert(enc.words[pos + 2], enc.words[pos + 3]);
        } else if o == 224 && len == 4 {
            let mem_scope = consts.get(&enc.words[pos + 2]).copied();
            let sem = consts.get(&enc.words[pos + 3]).copied();
            if mem_scope == Some(1) && sem == Some(0x848) {
                device_fences += 1;
            }
        }
        pos += len;
    }
    assert!(device_fences >= 2, "must emit Device-scoped AcquireRelease|UniformMemory|ImageMemory fences, got {device_fences}");
}

#[test]
fn w7a_rendezvous_loop_emits_and_validates_with_spirv_val() {
    use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wg = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let limit = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[wg, one])));
    let (head, body, latch, brk, cont, exit) = (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let i = b.phi(head, Ty::U32);
    let acc = b.phi(head, Ty::U32);
    b.jump(head, body);
    b.effect_phi(body);
    let x = b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let next_acc = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[acc, x])));
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let stay = b.value(body, Ty::BOOL, cmp_lt(next, limit));
    b.branch(body, stay, latch, brk);
    b.effect_phi(latch);
    b.jump(latch, cont);
    b.effect_phi(brk);
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(exit), exec: ExecMask(ValueId(0)) });
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.set_phi(acc, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next_acc)]);
    b.effect_phi(exit);
    let addr = b.value(exit, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(exit, |a| lds_store(a, addr, next_acc));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If { header: BlockId(body), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch) },
                StructuredNode::Block(BlockId(latch)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    let (plan, enc) = emitted_with(b.m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
    plan.host().verify().unwrap();
    let ex = plan.route().exchange.as_ref().unwrap();
    assert_eq!(ex.rendezvous_loops.len(), 1, "divergent loop with interior exchange must plan a RendezvousLoop");
    assert!(enc.layout.exchange_vote.is_some(), "RendezvousLoop must allocate vote_var");
    assert_eq!(enc.layout.rendezvous_loops.len(), 1);
    let host_m = plan.module();
    let body_next_acc = host_m.blocks[body]
        .instructions
        .iter()
        .copied()
        .find(|&id| {
            matches!(
                &host_m.values[id.index()].op,
                Op::Int(IntOp::Add, a)
                    if matches!(
                        a.as_slice(),
                        &[_, rhs] if matches!(host_m.values[rhs.index()].op, Op::Host(HostOp::ScratchLoad { .. }))
                    )
            )
        })
        .expect("post-opt body_next_acc in lowered HostModule");
    let exit_store_data = host_m.blocks[exit]
        .instructions
        .iter()
        .find_map(|&id| match &host_m.values[id.index()].op {
            Op::Mem(a) if a.op == MemOp::Store && a.space == MemSpace::Lds => a.data.as_slice().first().copied(),
            _ => None,
        })
        .expect("post-loop LDS store in lowered HostModule");
    assert_ne!(
        exit_store_data, body_next_acc,
        "lowered HostModule post-loop LDS store must read the SSA break-captured next_acc, not the live loop-body value"
    );
    let captured_in_brk = host_m.blocks[brk].instructions.iter().any(|&id| {
        matches!(
            host_m.values[id.index()].op,
            Op::Select { condition, yes, .. }
                if host_m.values[condition.index()].ty == Ty::BOOL
                    && !matches!(host_m.values[condition.index()].op, Op::Bits(_))
                    && yes == body_next_acc
        )
    });
    assert!(captured_in_brk, "break block must latch escaping next_acc via active-gated Op::Select");
}

#[test]
fn fence_reach_batches_consecutive_lds_and_ordered_lds_and_preserves_diamond_and_device_hazards() {
    // 1. Consecutive LDS loads after one cross-lane store need only ONE fence on the first load.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let k63 = b.value(0, Ty::U32, Op::Bits(63));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let dst = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |a| lds_store(a, dst, lane));
    let other = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, k32])));
    let src0 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[other, two])));
    let l1 = b.effect(0, |a| lds_load(a, src0));
    let v1 = b.value(0, Ty::U32, Op::Loaded(EffectId(l1)));
    let other2 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, k63])));
    let src1 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[other2, two])));
    let l2 = b.effect(0, |a| lds_load(a, src1));
    let v2 = b.value(0, Ty::U32, Op::Loaded(EffectId(l2)));
    let l3 = b.effect(0, |a| lds_load(a, src0));
    let v3 = b.value(0, Ty::U32, Op::Loaded(EffectId(l3)));
    let s1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v1, v2])));
    let s2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s1, v3])));
    let res = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Uav }));
    let Op::Mem(mut st) = buffer_load(EffectId(ValueId(1)), res, dst, ValueId(0), false) else { unreachable!() };
    st.op = MemOp::Store;
    st.result = None;
    st.data = args(&[s2]);
    b.effect(0, |a| { st.after = a; Op::Mem(st) });
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let plan = plan_of(&b.m).unwrap();
    let fenced: Vec<ValueId> = plan.sites.iter().filter(|s| s.exchange == Exchange::Fenced).map(|s| s.value).collect();
    assert_eq!(fenced, vec![l1], "consecutive LDS loads must share one fence on the first load");

    // 2. An ordered_lds store already ends with a WG barrier, so subsequent LDS loads need zero extra fences.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let s_ord = b.effect(0, |a| lds_store(a, zero, lane));
    let l_a = b.effect(0, |a| lds_load(a, zero));
    let v_a = b.value(0, Ty::U32, Op::Loaded(EffectId(l_a)));
    let l_b = b.effect(0, |a| lds_load(a, zero));
    let v_b = b.value(0, Ty::U32, Op::Loaded(EffectId(l_b)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v_a, v_b])));
    let res = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Uav }));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let Op::Mem(mut st) = buffer_load(EffectId(ValueId(1)), res, off, ValueId(0), false) else { unreachable!() };
    st.op = MemOp::Store;
    st.result = None;
    st.data = args(&[sum]);
    b.effect(0, |a| { st.after = a; Op::Mem(st) });
    b.m.lds_bytes = 16;
    b.m.verify().unwrap();
    let plan = maximal_plan_of(&b.m).unwrap();
    assert_eq!(plan.ordered_lds, vec![s_ord]);
    assert!(plan.sites.iter().all(|s| s.exchange != Exchange::Fenced), "ordered_lds exit barrier must subsume trailing LDS fences");

    // 3. Diamond CFG: one unfenced arm must keep the merge fence; both arms fenced eliminates the merge fence.
    for fence_no_arm in [false, true] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let k32 = b.value(0, Ty::U32, Op::Bits(32));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let cond_u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let cond = b.value(0, Ty::BOOL, cmp_eq(cond_u, zero));
        let dst = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let other = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, k32])));
        let src = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[other, two])));
        b.effect(0, |a| lds_store(a, dst, lane));
        let (yes_b, no_b, merge_b) = (b.block(), b.block(), b.block());
        b.branch(0, cond, yes_b, no_b);
        b.effect_phi(yes_b);
        let ly = b.effect(yes_b, |a| lds_load(a, src));
        let vy = b.value(yes_b, Ty::U32, Op::Loaded(EffectId(ly)));
        b.jump(yes_b, merge_b);
        b.effect_phi(no_b);
        let vn = if fence_no_arm {
            let ln = b.effect(no_b, |a| lds_load(a, src));
            b.value(no_b, Ty::U32, Op::Loaded(EffectId(ln)))
        } else {
            zero
        };
        b.jump(no_b, merge_b);
        b.effect_phi(merge_b);
        let p = b.phi(merge_b, Ty::U32);
        b.set_phi(p, vec![(edge_id(yes_b, 0), vy), (edge_id(no_b, 0), vn)]);
        let lm = b.effect(merge_b, |a| lds_load(a, src));
        let vm = b.value(merge_b, Ty::U32, Op::Loaded(EffectId(lm)));
        let tot = b.value(merge_b, Ty::U32, Op::Int(IntOp::Add, args(&[p, vm])));
        let res = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Uav }));
        let Op::Mem(mut st) = buffer_load(EffectId(ValueId(1)), res, dst, ValueId(0), false) else { unreachable!() };
        st.op = MemOp::Store;
        st.result = None;
        st.data = args(&[tot]);
        b.effect(merge_b, |a| { st.after = a; Op::Mem(st) });
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: vec![StructuredNode::Block(BlockId(no_b))],
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let plan = plan_of(&b.m).unwrap();
        let merge_fenced = plan.site(lm).is_some_and(|s| s.exchange == Exchange::Fenced);
        assert_eq!(merge_fenced, !fence_no_arm, "diamond merge fence must match whether an arm stayed unfenced");
    }

    // 4. Global write + guest WG barrier + two global reads: WG barrier does NOT fence Device, so first read gets Device fence and second shares it.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    let off0 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let other = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, k32])));
    let off1 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[other, two])));
    let res = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Uav }));
    let Op::Mem(mut st) = buffer_load(EffectId(ValueId(1)), res, off0, ValueId(0), false) else { unreachable!() };
    st.op = MemOp::Store;
    st.result = None;
    st.data = args(&[lane]);
    b.effect(0, |a| { st.after = a; Op::Mem(st) });
    b.effect(0, barrier);
    let r1 = b.effect(0, |a| buffer_load(a, res, off1, ValueId(0), false));
    let x1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
    let r2 = b.effect(0, |a| buffer_load(a, res, off1, ValueId(0), false));
    let x2 = b.value(0, Ty::U32, Op::Loaded(EffectId(r2)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x1, x2])));
    let out_res = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: ResourceType::Uav }));
    let Op::Mem(mut out_st) = buffer_load(EffectId(ValueId(1)), out_res, off0, ValueId(0), false) else { unreachable!() };
    out_st.op = MemOp::Store;
    out_st.result = None;
    out_st.data = args(&[sum]);
    let out_st = b.effect(0, |a| { out_st.after = a; Op::Mem(out_st) });
    b.m.verify().unwrap();
    let plan = plan_of(&b.m).unwrap();
    let fenced: Vec<ValueId> = plan.sites.iter().filter(|s| s.exchange == Exchange::Fenced).map(|s| s.value).collect();
    assert_eq!(
        fenced,
        vec![r1, out_st],
        "WG barrier must not drop Device fence on r1, r2 must reuse r1's Device fence, and WAR out_st keeps its Device fence"
    );
}

#[test]
fn known_mask_eliminates_agreed_mask_exchanges_and_keeps_varying_masks_exchanged() {
    // Positive: EntryExec FindLsb and FromBits(agreed u64) Half lower as KnownMask with 0 scratch and 0 barriers.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let comp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![u0, u1]));
    let bc = b.value(0, Ty::U64, Op::Bitcast(comp));
    let mk = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bc])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[mk])));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lsb, hi])));
    b.effect(0, |a| lds_store(a, off, sum));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let plan = plan_of(&b.m).unwrap();
    assert_eq!(site(&plan, lsb).exchange, Exchange::KnownMask);
    assert_eq!(site(&plan, hi).exchange, Exchange::KnownMask);
    assert_eq!(plan.bytes, 0, "KnownMask needs zero scratch bytes");

    // Negative: FromBits of a lane-varying u64 is NOT wave-agreed and must stay MaskWords.
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let comp = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lane, lane]));
    let bc = b.value(0, Ty::U64, Op::Bitcast(comp));
    let mk = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[bc])));
    let hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[mk])));
    b.effect(0, |a| lds_store(a, off, hi));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let plan = plan_of(&b.m).unwrap();
    assert_eq!(site(&plan, hi).exchange, Exchange::MaskWords, "varying FromBits must stay MaskWords");
}

#[test]
fn w18_empty_jump_only_arm_collapses_to_one_sided_without_after_yes_or_zero_phis() {
    for empty_is_yes in [false, true] {
        let mut b = Build::cs(Width::W64, [512, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let pred = b.value(0, Ty::BOOL, cmp_lt(lid, user));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
        let exec_in = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_in])));
        let (yes_b, no_b, merge_b) = (b.block(), b.block(), b.block());
        b.branch(0, cond, yes_b, no_b);

        let (active_b, empty_b) = if empty_is_yes { (no_b, yes_b) } else { (yes_b, no_b) };
        b.effect_phi(active_b);
        let rf = b.value(active_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
        b.jump(active_b, merge_b);

        // Empty jump-only bridge block (only a virtual Ty::Effect phi + Jump(merge)).
        b.effect_phi(empty_b);
        b.jump(empty_b, merge_b);

        b.effect_phi(merge_b);
        let joined = b.phi(merge_b, Ty::U32);
        b.set_phi(joined, vec![(edge_id(active_b, 0), rf), (edge_id(empty_b, 0), lid)]);
        let two = b.value(merge_b, Ty::U32, Op::Bits(2));
        let addr = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge_b, |a| lds_store(a, addr, joined));
        b.m.lds_bytes = 2048;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: vec![StructuredNode::Block(BlockId(no_b))],
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();

        let mut target = stage_target(1024, 1024, 32768, false, 16384, 128, 128);
        target.zero_init_workgroup_memory = true;
        let (plan, enc) = emitted_with(b.m, target);
        let ex = plan.route().exchange.as_ref().unwrap();
        assert_eq!(ex.rendezvous.len(), 1);
        assert!(!ex.rendezvous[0].two_sided(), "empty_is_yes={empty_is_yes}: must collapse to 1-sided");
        assert!(enc.layout.rendezvous[0].after_yes.is_none(), "empty_is_yes={empty_is_yes}: 0 after_yes blocks");
        if empty_is_yes {
            assert!(ex.rendezvous[0].yes_blocks.is_empty());
            assert_eq!(ex.rendezvous[0].yes_entry, ex.rendezvous[0].merge);
        } else {
            assert!(ex.rendezvous[0].no_blocks.is_empty());
            assert_eq!(ex.rendezvous[0].no_entry, ex.rendezvous[0].merge);
            // W=8 (512 threads, !per_wave_vote) + zero_init=true: collapsing empty `no` makes need_no=false,
            // unlocking fused Mask(Any) vote -> 1 header WorkgroupBarrier instead of 2!
            let hdr_bars = plan.module().blocks[0]
                .instructions
                .iter()
                .filter(|&&id| matches!(plan.module().values[id.index()].op, Op::Host(HostOp::WorkgroupBarrier { .. })))
                .count();
            assert_eq!(hdr_bars, 1, "1-sided Mask(Any) at W=8 must fuse vote with scratch barrier");
        }
        // No extra zero-phis: merge block keeps just the single value phi (plus effect phi).
        let val_phis = plan.module().blocks[merge_b]
            .instructions
            .iter()
            .filter(|&&id| {
                let v = &plan.module().values[id.index()];
                v.ty != Ty::Effect && matches!(v.op, Op::Phi(_))
            })
            .count();
        assert_eq!(val_phis, 1, "empty_is_yes={empty_is_yes}: no extra raw_phi/zero-phi in merge");
    }
}
