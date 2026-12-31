use super::*;

#[test]
fn w7a_wave_uniform_single_active_lane_and_f537_loop_invariance() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let first = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ValueId(0)])));
    let is_first = b.value(0, Ty::BOOL, cmp_eq(lane, first));
    let single = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[is_first])));
    let w = b.effect(0, |after| {
        let Op::Mem(mut a) = global_store(after, user, user) else { unreachable!() };
        a.lanes = ExecMask(single);
        Op::Mem(a)
    });
    let r = b.effect(0, |after| {
        let Op::Mem(mut a) = global_store(after, user, user) else { unreachable!() };
        a.op = MemOp::Load;
        a.data = Args::new(&[]);
        a.result = Some(Ty::U32);
        a.lanes = ExecMask(single);
        Op::Mem(a)
    });
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
    assert!(!pairs.contains(&(w, r)), "identical wave-uniform single-active-lane mask stays on one half: {pairs:?}");
    let mut lp = Build::cs(Width::W64, [64, 1, 1]);
    let llane = lp.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let luser = lp.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = lp.value(0, Ty::U32, Op::Bits(0));
    let one = lp.value(0, Ty::U32, Op::Bits(1));
    let head = lp.block();
    let exit = lp.block();
    lp.jump(0, head);
    lp.effect_phi(head);
    let i = lp.phi(head, Ty::U32);
    let eq_i = lp.value(head, Ty::BOOL, cmp_eq(llane, i));
    let step_mask = lp.value(head, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq_i])));
    let lw = lp.effect(head, |after| {
        let Op::Mem(mut a) = global_store(after, luser, i) else { unreachable!() };
        a.lanes = ExecMask(step_mask);
        Op::Mem(a)
    });
    let lr = lp.effect(head, |after| {
        let Op::Mem(mut a) = global_store(after, luser, i) else { unreachable!() };
        a.lanes = ExecMask(step_mask);
        Op::Mem(a)
    });
    let next = lp.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let more = lp.value(head, Ty::BOOL, cmp_lt(next, luser));
    lp.branch(head, more, head, exit);
    lp.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(head, 0), next)]);
    lp.effect_phi(exit);
    lp.close_effect_phis();
    lp.m.verify().unwrap();
    let ldep = Dependence::analyze(&lp.m, Mode::Halves);
    let lpairs = hazard_pairs_with(&lp.m, &ldep.observed, &ldep.reach, Some(&ldep.varying));
    assert!(lpairs.contains(&(lw, lr)), "F537: loop-varying single-active-lane mask must keep cross-iteration hazard: {lpairs:?}");
}

#[test]
fn w7a_address_image_2d_checkerboard_and_typed_buffer_index_lane_keys_with_f537_negative() {
    use crate::ResourceType;
    use crate::v2::ir::{DescKind, ImageDim, ImageOp, ImageShape, ResourceProvenance, TableBounds};
    let mut b = Build::cs(Width::W64, [8, 8, 1]);
    let lx = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let wgx = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let four = b.value(0, Ty::U32, Op::Bits(4));
    let bx = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[wgx, four])));
    let by = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let frame = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lx2 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lx, one])));
    let fy = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[frame, ly])));
    let par = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[fy, one])));
    let cx = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[lx2, par])));
    let cx_flip = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[cx, one])));
    let gx = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[bx, cx])));
    let gx_flip = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[bx, cx_flip])));
    let gy = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[by, ly])));
    let img = b.value(0, Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Uav }));
    let tbuf = b.value(0, Ty::Desc(DescKind::TypedBuffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one, bounds: TableBounds::Header, kind: ResourceType::Uav }));
    let w1 = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Image(ImageOp::Store { mip: false }), space: MemSpace::Image, descriptor: Some(img), sampler: None,
        address: Address::Image { coords: vec![gx, gy], offset: None, bias: None, compare: None, lod: None, gradients: vec![] },
        data: args(&[lx]), result: None, format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let r1 = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Image(ImageOp::Load { mip: false }), space: MemSpace::Image, descriptor: Some(img), sampler: None,
        address: Address::Image { coords: vec![gx, gy], offset: None, bias: None, compare: None, lod: None, gradients: vec![] },
        data: Args::new(&[]), result: Some(Ty::U32), format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let w2 = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Image(ImageOp::Store { mip: false }), space: MemSpace::Image, descriptor: Some(img), sampler: None,
        address: Address::Image { coords: vec![gx_flip, gy], offset: None, bias: None, compare: None, lod: None, gradients: vec![] },
        data: args(&[ly]), result: None, format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let ly8 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[ly, three])));
    let tid = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[lx, ly8])));
    let tw = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Store, space: MemSpace::Buffer, descriptor: Some(tbuf), sampler: None,
        address: Address::Offset { index: Some(tid), offset: None, soffset: None, constant: 0 },
        data: args(&[tid]), result: None, format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let tr = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Load, space: MemSpace::Buffer, descriptor: Some(tbuf), sampler: None,
        address: Address::Offset { index: Some(tid), offset: None, soffset: None, constant: 0 },
        data: Args::new(&[]), result: Some(Ty::U32), format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
    assert!(!pairs.contains(&(w1, r1)) && !pairs.contains(&(w1, w2)), "checkerboard 2D image coords are lane-disjoint: {pairs:?}");
    assert!(!pairs.contains(&(tw, tr)), "TypedBuffer Address::Offset index is lane-disjoint: {pairs:?}");
    let mut lp = Build::cs(Width::W64, [8, 8, 1]);
    let llx = lp.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let lly = lp.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let lzero = lp.value(0, Ty::U32, Op::Bits(0));
    let lone = lp.value(0, Ty::U32, Op::Bits(1));
    let luser = lp.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let limg = lp.value(0, Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: lzero, bounds: TableBounds::Header, kind: ResourceType::Uav }));
    let head = lp.block();
    let exit = lp.block();
    lp.jump(0, head);
    lp.effect_phi(head);
    let i = lp.phi(head, Ty::U32);
    let vx = lp.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[llx, i])));
    let lw = lp.effect(head, |after| Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Image(ImageOp::Store { mip: false }), space: MemSpace::Image, descriptor: Some(limg), sampler: None,
        address: Address::Image { coords: vec![vx, lly], offset: None, bias: None, compare: None, lod: None, gradients: vec![] },
        data: args(&[i]), result: None, format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
    })));
    let next = lp.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, lone])));
    let more = lp.value(head, Ty::BOOL, cmp_lt(next, luser));
    lp.branch(head, more, head, exit);
    lp.set_phi(i, vec![(edge_id(0, 0), lzero), (edge_id(head, 0), next)]);
    lp.effect_phi(exit);
    lp.close_effect_phis();
    lp.m.verify().unwrap();
    let ldep = Dependence::analyze(&lp.m, Mode::Halves);
    let lpairs = hazard_pairs_with(&lp.m, &ldep.observed, &ldep.reach, Some(&ldep.varying));
    assert!(lpairs.contains(&(lw, lw)), "F537: loop-varying Image base coordinate must keep self-hazard: {lpairs:?}");
}

#[test]
fn wave_nonempty_resolves_inverted_bool_select_facts_in_feasible() {
    let mut b = Build::ps(Width::W32);
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let c0 = b.value(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let empty = b.value(0, Ty::Mask, Op::Bits(0));
    let (left, right, join, arm, exit) = (b.block(), b.block(), b.block(), b.block(), b.block());
    b.branch(0, c0, left, right);
    b.effect_phi(left);
    b.jump(left, join);
    b.effect_phi(right);
    b.jump(right, join);
    b.effect_phi(join);
    let flag = b.phi(join, Ty::BOOL);
    let mask = b.phi(join, Ty::Mask);
    b.set_phi(flag, vec![(edge_id(left, 0), f), (edge_id(right, 0), t)]);
    b.set_phi(mask, vec![(edge_id(left, 0), empty), (edge_id(right, 0), ValueId(0))]);
    let inv = b.value(join, Ty::BOOL, Op::Select { condition: flag, yes: f, no: t });
    b.branch(join, inv, exit, arm);
    b.effect_phi(arm);
    b.jump(arm, exit);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    assert!(wave_nonempty(&b.m, mask, arm), "inv=Select(flag,0,1)==false refutes the left/empty arm");
}

#[test]
fn host_subgroup_any_preserves_pure_exec_skip_certification() {
    use crate::v2::cfg::StructuredNode;
    use crate::v2::ir::{BarrierScope, ExecMask, IoAccess};
    for kind in ["barrier", "readfirst", "leak_phi"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), mask])));
        let any = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: e }));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let taken_val = match kind {
            "barrier" => {
                b.effect(taken, |after| {
                    Op::Io(Box::new(IoAccess {
                        after,
                        op: IoOp::Barrier { scope: BarrierScope::Workgroup },
                        lanes: ExecMask(e),
                        guard: None,
                    }))
                });
                lid
            }
            "readfirst" => b.value(taken, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid]))),
            _ => b.value(taken, Ty::U32, Op::Bits(99)),
        };
        b.jump(taken, merge);
        b.effect_phi(merge);
        let joined = b.phi(merge, Ty::U32);
        b.set_phi(joined, vec![(edge_id(taken, 0), taken_val), (edge_id(0, 1), lid)]);
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, joined));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: vec![],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert!(!dep.pure_skip_anys.contains(&any), "{kind}: HostOp::SubgroupAny must not bypass proof");
        assert!(!dep.independent(), "{kind}: unsafe HostOp::SubgroupAny must stay an obstacle");
    }
}

/// Blocks `0..edges.len()`, block `b` jumping to its one successor or branching on a user bool to its two.
fn cfg(edges: &[Vec<usize>]) -> Module {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let c = b.value(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    for _ in 1..edges.len() {
        b.block();
    }
    for (from, to) in edges.iter().enumerate() {
        match *to.as_slice() {
            [] => {}
            [t] => b.jump(from, t),
            [yes, no] => b.branch(from, c, yes, no),
            _ => unreachable!("at most two successors"),
        }
    }
    b.m
}

fn assert_reach_table_matches(m: &Module, label: &str) {
    let table = ReachTable::new(m);
    let n = m.blocks.len();
    for a in 0..n {
        for b in 0..n {
            assert_eq!(table.reaches(a, b), reaches(m, a, b), "{label}: {a} -> {b}");
        }
        assert!(!table.reaches(a, n) && !table.reaches(n, a), "{label}: block {n} is out of range");
    }
}

#[test]
fn reach_table_matches_one_or_more_edge_reaches_on_every_block_pair() {
    let dag = cfg(&[vec![1, 2], vec![3], vec![3], vec![]]);
    assert_reach_table_matches(&dag, "diamond");
    let t = ReachTable::new(&dag);
    assert!(!t.reaches(0, 0) && !t.reaches(3, 3), "no block of a DAG reaches itself");
    let self_loop = cfg(&[vec![1], vec![1, 2], vec![]]);
    assert_reach_table_matches(&self_loop, "self loop");
    let t = ReachTable::new(&self_loop);
    assert!(t.reaches(1, 1) && !t.reaches(0, 0) && !t.reaches(2, 2) && !t.reaches(2, 1));
    let nested = cfg(&[vec![1], vec![2], vec![3], vec![2, 4], vec![1, 5], vec![]]);
    assert_reach_table_matches(&nested, "nested loops");
    let t = ReachTable::new(&nested);
    assert!(t.reaches(4, 2) && t.reaches(2, 1) && !t.reaches(5, 1) && !t.reaches(0, 0));
    // A three-block cycle, an unreachable self-loop feeding the entry, and an unreachable block into the exit.
    let scc = cfg(&[vec![1], vec![2], vec![3], vec![1, 4], vec![], vec![5, 0], vec![4]]);
    assert_reach_table_matches(&scc, "multi-block SCC");
    let t = ReachTable::new(&scc);
    assert!(t.reaches(1, 1) && t.reaches(3, 2) && t.reaches(5, 5) && t.reaches(5, 4) && !t.reaches(6, 6));
    // 70 blocks span two bit words: a ring through both with a side exit.
    let mut ring: Vec<Vec<usize>> = (0..69).map(|b| vec![b + 1]).collect();
    ring.push(vec![0, 70]);
    ring.push(vec![]);
    assert_reach_table_matches(&cfg(&ring), "70-block ring");
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |bound: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % bound
    };
    for graph in 0..300 {
        let n = 1 + next(24);
        let edges: Vec<Vec<usize>> = (0..n).map(|_| (0..next(3)).map(|_| next(n)).collect()).collect();
        assert_reach_table_matches(&cfg(&edges), &format!("random graph {graph}: {edges:?}"));
    }
}

#[test]
fn code_const_loads_at_uniform_addresses_are_uniform_while_lane_addresses_stay_lane() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    b.m.code_consts = Some(CodeConsts { base: 0, words: Box::new([1, 2, 3, 4]) });
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let load = |b: &mut Build, at: ValueId| {
        let e = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Load,
                space: MemSpace::CodeConst,
                descriptor: None,
                sampler: None,
                address: Address::Offset { index: None, offset: Some(at), soffset: None, constant: 0 },
                data: Args::new(&[]),
                result: Some(Ty::U32),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        (e, b.value(0, Ty::U32, Op::Loaded(EffectId(e))))
    };
    let (uniform_load, uniform_value) = load(&mut b, user);
    let (lane_load, lane_value) = load(&mut b, lane);
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[uniform_value, lane_value])));
    store_lane(&mut b, sum);
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    for x in [uniform_load, uniform_value] {
        assert_eq!(dep.reach[x.index()], Reach::Uniform, "a code constant at a uniform address is one value per wave");
        assert!(!dep.varying[x.index()]);
    }
    for x in [lane_load, lane_value] {
        assert_eq!(dep.reach[x.index()], Reach::Lane, "a code constant at a lane address stays per lane");
        assert!(dep.varying[x.index()]);
    }
}

#[derive(Clone, Copy, Debug)]
enum Binding {
    Root(u8),
    /// Table slot and constant entry, or a lane-uniform dynamic entry when `None`.
    Table(u8, Option<u64>),
    Heap,
}

/// Hazard pair between a read through `read` and a store through `write`, each `(view kind, resource type, binding)`.
fn read_write_hazard(read: (DescKind, ResourceType, Binding), write: (DescKind, ResourceType, Binding), flat_write: bool) -> bool {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let desc = |b: &mut Build, (kind, rt, binding): (DescKind, ResourceType, Binding)| {
        let p = match binding {
            Binding::Root(slot) => ResourceProvenance::Root { slot, kind: rt },
            Binding::Table(slot, entry) => {
                let index = entry.map_or(user, |k| b.value(0, Ty::U32, Op::Bits(k)));
                ResourceProvenance::Table { slot, index, kind: rt, bounds: TableBounds::Header }
            }
            Binding::Heap => ResourceProvenance::Heap { index: user, kind: rt },
        };
        b.value(0, Ty::Desc(kind), Op::Descriptor(p))
    };
    let (rd, wd) = (desc(&mut b, read), desc(&mut b, write));
    let access = |kind: DescKind, d: ValueId, store: bool, after: EffectId| {
        let (op, space, address) = match kind {
            DescKind::Image(_) => (
                MemOp::Image(if store { ImageOp::Store { mip: false } } else { ImageOp::Load { mip: false } }),
                MemSpace::Image,
                Address::Image { coords: vec![user, user], offset: None, bias: None, compare: None, lod: None, gradients: vec![] },
            ),
            _ => (
                if store { MemOp::Store } else { MemOp::Load },
                MemSpace::Buffer,
                Address::Offset { index: None, offset: Some(user), soffset: None, constant: 0 },
            ),
        };
        Op::Mem(Box::new(MemAccess {
            after,
            op,
            space,
            descriptor: Some(d),
            sampler: None,
            address,
            data: if store { args(&[lane]) } else { Args::new(&[]) },
            result: (!store).then_some(Ty::U32),
            format: None,
            dmask: 15,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let r = b.effect(0, |after| access(read.0, rd, false, after));
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(r)));
    let w = b.effect(0, |after| access(write.0, wd, true, after));
    b.effect(0, |after| global_store(after, user, loaded));
    if flat_write {
        b.effect(0, |after| {
            let Op::Mem(mut a) = global_store(after, user, user) else { unreachable!() };
            a.space = MemSpace::Flat;
            Op::Mem(a)
        });
    }
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(dep.observed[r.index()], "the read feeds a store");
    hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying)).contains(&(r, w))
}

#[test]
fn srv_image_reads_separate_from_uav_image_writes_only_at_distinct_bindings_without_flat_writes() {
    let image = DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false });
    let (srv, uav) = (ResourceType::Srv, ResourceType::Uav);
    let t0 = Binding::Table(0, Some(0));
    for (rb, wb) in [(t0, Binding::Table(1, Some(0))), (t0, Binding::Table(0, Some(1))), (Binding::Root(0), Binding::Root(1)), (Binding::Root(0), t0)] {
        assert!(!read_write_hazard((image, srv, rb), (image, uav, wb), false), "{rb:?} vs {wb:?}: an SRV image read never sees a distinct UAV image's writes");
    }
    assert!(read_write_hazard((image, srv, t0), (image, uav, Binding::Table(1, Some(0))), true), "a flat write may alias either view");
    for kind in [DescKind::TypedBuffer, DescKind::Buffer] {
        assert!(read_write_hazard((kind, srv, t0), (kind, uav, Binding::Table(1, Some(0))), false), "F533: {kind:?} views keep their hazard");
    }
    for (rb, wb) in [(t0, t0), (Binding::Root(0), Binding::Root(0)), (Binding::Heap, Binding::Heap), (Binding::Table(0, None), Binding::Table(0, None))] {
        assert!(read_write_hazard((image, srv, rb), (image, uav, wb), false), "{rb:?} vs {wb:?}: an unproven distinct binding keeps the hazard");
    }
    assert!(read_write_hazard((image, uav, t0), (image, uav, Binding::Table(1, Some(0))), false), "two UAV images may alias");
}

#[test]
fn disjoint_lds_spans_separate_non_overlapping_atomics_and_respect_flat_writes() {
    let build = |off_b: u16, flat_write: bool| {
        let mut b = Build::cs(Width::W64, [8, 8, 1]);
        let lx = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let even_mask = b.value(0, Ty::U32, Op::Bits(0x7fff_fffe));
        let x_shr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[lx, one])));
        let x_even = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[x_shr, even_mask])));
        let y_shr = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[ly, two])));
        let idx = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[y_shr, x_even])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[idx, two])));
        let mk_atomic = |after: EffectId, op: AtomicOp, off: u16| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Atomic { op, returns: false },
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: addr, offsets: [off, 0] },
                data: args(&[lx]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        };
        let a = b.effect(0, |after| mk_atomic(after, AtomicOp::Or, 16));
        let c = b.effect(0, |after| mk_atomic(after, AtomicOp::UMax, off_b));
        if flat_write {
            let ptr = b.value(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
            b.effect(0, |after| {
                let Op::Mem(mut f) = global_store(after, ptr, lx) else { unreachable!() };
                f.space = MemSpace::Flat;
                Op::Mem(f)
            });
        }
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
        (pairs.contains(&(a, c)) || pairs.contains(&(c, a)), value_range(&b.m, addr, 12))
    };
    assert_eq!(build(32, false), (false, Some((0, 12))), "[16, 32) and [32, 48) are disjoint");
    assert_eq!(build(28, false).0, true, "[16, 32) and [28, 44) overlap");
    assert_eq!(build(32, true).0, true, "flat write disables LDS span disjointness");

    // Sub-dword accesses sharing one backing u32 LDS word must remain hazardous; distinct u32 words stay disjoint.
    let build_b16 = |rd_off: u16| {
        let mut b = Build::cs(Width::W64, [8, 8, 1]);
        let lx = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let ly = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let pair = b.value(0, Ty::V(Scalar::U16, 2), Op::Bitcast(lx));
        let val16 = b.value(0, Ty::U16, Op::Extract { value: pair, index: 0 });
        let wr = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Store,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: zero, offsets: [0, 0] },
                data: args(&[val16]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let rd = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Load,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: zero, offsets: [rd_off, 0] },
                data: Args::new(&[]),
                result: Some(Ty::U16),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let loaded = b.value(0, Ty::U16, Op::Loaded(EffectId(rd)));
        let loaded_v2 = b.value(0, Ty::V(Scalar::U16, 2), Op::Compose(vec![loaded, loaded]));
        let wide = b.value(0, Ty::U32, Op::Bitcast(loaded_v2));
        let out_val = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[wide, ly])));
        let ptr = b.value(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
        b.effect(0, |after| global_store(after, ptr, out_val));
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
        let (Op::Mem(wr_a), Op::Mem(rd_a)) = (&b.m.values[wr.index()].op, &b.m.values[rd.index()].op) else {
            unreachable!()
        };
        (
            pairs.contains(&(wr, rd)) || pairs.contains(&(rd, wr)),
            lds_span(&b.m, wr_a),
            lds_span(&b.m, rd_a),
        )
    };
    assert_eq!(
        build_b16(2),
        (true, Some((0, 4)), Some((0, 4))),
        "16-bit write at 0 and 16-bit read at 2 share u32 word 0"
    );
    assert_eq!(
        build_b16(4),
        (false, Some((0, 4)), Some((4, 8))),
        "16-bit write at 0 and 16-bit read at 4 touch distinct u32 words"
    );
}
