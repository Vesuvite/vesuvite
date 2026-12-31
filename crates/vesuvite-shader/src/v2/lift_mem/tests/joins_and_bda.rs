use super::*;

fn edge_id(from: usize, successor: usize) -> EdgeId {
    EdgeId {
        from: BlockId(from),
        successor,
    }
}

fn push(values: &mut Vec<Value>, ty: Ty, op: Op) -> ValueId {
    values.push(v(ty, op));
    ValueId(values.len() as u32 - 1)
}

/// `base`, then condition, coordinates and the eight dwords of site 0's T#, all for block 0.
fn quad_values() -> (Vec<Value>, Vec<ValueId>, [ValueId; 8]) {
    let mut values = Vec::new();
    base(&mut values);
    push(&mut values, Ty::BOOL, Op::Bits(1));
    push(&mut values, Ty::V(Scalar::U32, 2), Op::Bits(0));
    let dw = std::array::from_fn(|k| {
        push(&mut values, Ty::U32, Op::Extract { value: def(0), index: k as u8 })
    });
    let b0 = (0..values.len() as u32).map(ValueId).collect();
    (values, b0, dw)
}

/// Site 0 fetches the T# in block 0; site 1 loads an image in block `at` through `merged`.
fn quad_lift(values: Vec<Value>, blocks: Vec<Block>, merged: ValueId, at: usize) -> Result<Skeleton, V2Error> {
    let (cond, coords) = (ValueId(13), ValueId(14));
    assert_eq!(values[cond.index()].ty, Ty::BOOL);
    let image_load = [0x3c << 26 | 1 << 3 | 0xf << 8, 12 | 20 << 8 | (8 / 4) << 16];
    let mut sites = vec![
        site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(&image_load, &[(role::BASE, merged), (role::addr(0), coords)], tail(0)),
    ];
    sites[1].block = at;
    let (s, _) = build(module(blocks, values), sites);
    lift(s)
}

fn quad_block(list: Vec<ValueId>, t: Terminator) -> Block {
    Block::new(ExecMask(ValueId(0)), list, t)
}

fn quad_jump(to: usize) -> Edge {
    Edge {
        to: BlockId(to),
        exec: ExecMask(ValueId(0)),
    }
}

fn quad_branch(yes: usize, no: usize) -> Terminator {
    Terminator::If {
        condition: ValueId(13),
        yes: quad_jump(yes),
        no: quad_jump(no),
    }
}

/// The image load's descriptor phi: the `fetch` edge binds table slot 0, the `data` edge stays pending.
fn fetch_or_data(s: &Skeleton, at: usize, fetch: EdgeId, data: EdgeId) -> ValueId {
    let m = s.module();
    let phi = mems(m)
        .into_iter()
        .find(|(_, a)| a.op == MemOp::Image(ImageOp::Load { mip: false }))
        .unwrap()
        .1
        .descriptor
        .unwrap();
    assert_eq!(s.queued_heads(BlockId(at)), [phi], "descriptor phi sits at the join head");
    let Op::DescriptorPhi(arms) = op(m, phi) else {
        panic!("{:?}", op(m, phi))
    };
    assert_eq!(arms.len(), 2, "{arms:?}");
    let arm = |e: EdgeId| arms.iter().find(|a| a.0 == e).unwrap_or_else(|| panic!("{e:?} in {arms:?}")).1.clone();
    let DescriptorArm::Bound(t) = arm(fetch) else {
        panic!("{arms:?}")
    };
    assert!(matches!(
        desc_of(m, t).0,
        ResourceProvenance::Table {
            slot: 0,
            kind: ResourceType::Srv,
            ..
        }
    ));
    assert!(matches!(arm(data), DescriptorArm::Pending(_)), "{arms:?}");
    phi
}

/// b0: T# fetch -> b2 | b1; b1 overwrites the `clobbered` dwords with data -> b2; b2 reads those dwords' phis
/// and the rest straight from the fetch. With `late`, dword 4 is instead data placed by `late` (block, or none).
fn partial_quad(clobbered: &[usize], late: Option<Option<usize>>) -> Result<Skeleton, V2Error> {
    let (mut values, b0, dw) = quad_values();
    let (mut b1, mut b2) = (Vec::new(), Vec::new());
    let mut srcs = dw.to_vec();
    for &k in clobbered {
        let data = push(&mut values, Ty::U32, Op::Bits(7 + k as u64));
        b1.push(data);
        srcs[k] = push(
            &mut values,
            Ty::U32,
            Op::Phi(vec![(edge_id(0, 0), dw[k]), (edge_id(1, 0), data)]),
        );
        b2.push(srcs[k]);
    }
    if let Some(place) = late {
        srcs[4] = push(&mut values, Ty::U32, Op::Bits(5));
        match place {
            Some(1) => b1.push(srcs[4]),
            Some(_) => b2.push(srcs[4]),
            None => {}
        }
    }
    let merged = push(&mut values, Ty::V(Scalar::U32, 8), Op::Compose(srcs));
    b2.push(merged);
    let blocks = vec![
        quad_block(b0, quad_branch(2, 1)),
        quad_block(b1, Terminator::Jump(quad_jump(2))),
        quad_block(b2, Terminator::Return),
    ];
    quad_lift(values, blocks, merged, 2)
}

#[test]
fn partially_clobbered_descriptor_join_binds_the_fetch_edge() {
    for clobbered in [&[0, 1][..], &[2, 3], &[6]] {
        let s = partial_quad(clobbered, None).unwrap_or_else(|e| panic!("{clobbered:?}: {e:?}"));
        fetch_or_data(&s, 2, edge_id(0, 0), edge_id(1, 0));
    }
}

#[test]
fn partially_clobbered_descriptor_join_with_a_dword_from_the_join_or_an_arm_stays_pending() {
    for place in [Some(2), Some(1), None] {
        let r = partial_quad(&[0, 1], Some(place));
        assert_eq!(obligation(r), "descriptor from an unresolved uniform load", "dword 4 in {place:?}");
    }
}

/// b0 -> b2 | b1; b1 overwrites dword 0 -> b2; b2: q0 = phi -> b4 | b3; b3 overwrites dword 2 -> b4; b4 reads
/// `(q0, d1, r2, d3..)` with r2 its own phi, so the later join anchors the tuple and q0 is invariant there.
#[test]
fn nested_partially_clobbered_descriptor_joins_bind_the_fetch_edge() {
    let (mut values, b0, dw) = quad_values();
    let c0 = push(&mut values, Ty::U32, Op::Bits(7));
    let q0 = push(&mut values, Ty::U32, Op::Phi(vec![(edge_id(0, 0), dw[0]), (edge_id(1, 0), c0)]));
    let c2 = push(&mut values, Ty::U32, Op::Bits(9));
    let r2 = push(&mut values, Ty::U32, Op::Phi(vec![(edge_id(2, 0), dw[2]), (edge_id(3, 0), c2)]));
    let mut srcs = dw.to_vec();
    (srcs[0], srcs[2]) = (q0, r2);
    let merged = push(&mut values, Ty::V(Scalar::U32, 8), Op::Compose(srcs));
    let blocks = vec![
        quad_block(b0, quad_branch(2, 1)),
        quad_block(vec![c0], Terminator::Jump(quad_jump(2))),
        quad_block(vec![q0], quad_branch(4, 3)),
        quad_block(vec![c2], Terminator::Jump(quad_jump(4))),
        quad_block(vec![r2, merged], Terminator::Return),
    ];
    let s = quad_lift(values, blocks, merged, 4).unwrap_or_else(|e| panic!("{e:?}"));
    let m = s.module();
    let outer = mems(m)
        .into_iter()
        .find(|(_, a)| a.op == MemOp::Image(ImageOp::Load { mip: false }))
        .unwrap()
        .1
        .descriptor
        .unwrap();
    assert_eq!(s.queued_heads(BlockId(4)), [outer]);
    let Op::DescriptorPhi(arms) = op(m, outer) else {
        panic!("{:?}", op(m, outer))
    };
    assert_eq!(arms.len(), 2, "{arms:?}");
    assert_eq!(arms[0].0, edge_id(2, 0));
    let DescriptorArm::Bound(inner) = arms[0].1 else {
        panic!("{arms:?}")
    };
    assert_eq!(s.queued_heads(BlockId(2)), [inner], "the inner join sits at b2's head");
    let Op::DescriptorPhi(inner_arms) = op(m, inner) else {
        panic!("{:?}", op(m, inner))
    };
    assert_eq!(inner_arms[0].0, edge_id(0, 0));
    let DescriptorArm::Bound(t) = inner_arms[0].1 else {
        panic!("{inner_arms:?}")
    };
    assert!(matches!(desc_of(m, t).0, ResourceProvenance::Table { slot: 0, .. }));
    assert_eq!(inner_arms[1].0, edge_id(1, 0));
    assert!(matches!(inner_arms[1].1, DescriptorArm::Pending(_)), "{inner_arms:?}");
    assert_eq!(arms[1].0, edge_id(3, 0));
    assert!(matches!(arms[1].1, DescriptorArm::Pending(_)), "{arms:?}");
}

/// b0 -> b1 (header): d0/d1 phis over (b0: fetch, b2: data) -> b2 | b3; b2 defines dword 4 and reads the tuple
/// there, then loops back. Dword 4 lives inside the loop body, so the header phis do not anchor it.
#[test]
fn partially_clobbered_descriptor_with_a_loop_body_dword_stays_pending() {
    let (mut values, b0, dw) = quad_values();
    let c0 = push(&mut values, Ty::U32, Op::Bits(7));
    let c1 = push(&mut values, Ty::U32, Op::Bits(8));
    let p0 = push(&mut values, Ty::U32, Op::Phi(vec![(edge_id(0, 0), dw[0]), (edge_id(2, 0), c0)]));
    let p1 = push(&mut values, Ty::U32, Op::Phi(vec![(edge_id(0, 0), dw[1]), (edge_id(2, 0), c1)]));
    let x = push(&mut values, Ty::U32, Op::Bits(5));
    let mut srcs = dw.to_vec();
    (srcs[0], srcs[1], srcs[4]) = (p0, p1, x);
    let merged = push(&mut values, Ty::V(Scalar::U32, 8), Op::Compose(srcs));
    let blocks = vec![
        quad_block(b0, Terminator::Jump(quad_jump(1))),
        quad_block(vec![p0, p1], quad_branch(2, 3)),
        quad_block(vec![c0, c1, x, merged], Terminator::Jump(quad_jump(1))),
        quad_block(vec![], Terminator::Return),
    ];
    assert_eq!(
        obligation(quad_lift(values, blocks, merged, 2)),
        "descriptor from an unresolved uniform load"
    );
}


/// F234: one shared Table 35 predicate per access, controlling it; F254: hardware's 32-bit offset wrap.
#[test]
fn bda_guard_controls_branch_not_select() {
    let words = mubuf(0x0c, true, false, 4, 0, 1, 8);
    let (s, _) = build(
        one_block(),
        vec![site(
            &words,
            &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))],
            ValueId(1),
        )],
    );
    let s = lift(s).unwrap();
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    let guard = a.guard.expect("root buffer access is guarded");
    assert_eq!(
        count(m, |o| matches!(
            o,
            Op::Int(IntOp::Cmp { op: CmpOp::Le, .. }, _)
        )),
        1
    );
    assert!(
        !m.values
            .iter()
            .any(|v| matches!(v.op, Op::Select { yes, no, .. }
            if [yes, no].iter().any(|x| matches!(op(m, *x), Op::Loaded(_))))),
        "no access result is selected after the fact"
    );
    let Address::Offset {
        offset: Some(off),
        constant: 0,
        ..
    } = a.address
    else {
        panic!("{:?}", a.address)
    };
    let run = |lo: u128, hi: u128, records: u128, vaddr: u128| {
        let env = HashMap::from([
            (ValueId(5), lo),
            (ValueId(6), hi),
            (ValueId(8), records),
            (ValueId(12), vaddr),
        ]);
        (eval(m, &env, guard) == 1, eval(m, &env, off))
    };
    assert_eq!(run(0x1000, 0, 8, 0), (true, 4), "last legal aligned dword");
    assert!(!run(0x1000, 0, 7, 0).0, "sub-dword extent");
    assert!(!run(0x1000, 0, 8, 4).0, "one past the end");
    assert!(run(0, 0, 8, 0).0, "a null root reads the host's null buffer; its address is never data");
    assert!(!run(0x1000, 0, 8, 0xffff_fffc).0, "fuzz oob_select_wrap: voffset + 4 carries past 32 bits, out of range");
    assert!(!run(0x1000, 0, 1024, 0xffff_fff0).0, "a carried sum never wraps back below NUM_RECORDS");
}

/// A raw pointer `saddr` (user data outside the root layout, so no root descriptor's address).
#[test]
fn global_pointer_guard_rejects_reachable_wraparound() {
    let words = [
        0x37 << 26 | 2 << 14 | 0x0c << 18 | (-4i32 as u32 & 0xfff),
        12 | 2 << 16 | 1 << 24,
    ];
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.extend([
        v(Ty::U32, Op::Input(Input::UserSgpr(10))),
        v(Ty::U32, Op::Input(Input::UserSgpr(11))),
        v(Ty::U64, Op::Compose(vec![ValueId(n), ValueId(n + 1)])),
    ]);
    m.blocks[0].instructions.extend((n..n + 3).map(ValueId));
    let (s, _) = build(
        m,
        vec![site(
            &words,
            &[(role::BASE, ValueId(n + 2)), (role::addr(0), ValueId(12))],
            ValueId(1),
        )],
    );
    let s = lift(s).unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    assert_eq!(a.space, MemSpace::Global);
    assert!(matches!(a.address, Address::Pointer { constant: -4, .. }));
    let guard = a.guard.unwrap();
    let run = |base: u128, vaddr: u128| {
        let env = HashMap::from([
            (ValueId(n), base & 0xffff_ffff),
            (ValueId(n + 1), base >> 32),
            (ValueId(12), vaddr),
        ]);
        eval(m, &env, guard) == 1
    };
    assert!(run(0x1000, 8));
    assert!(run(0x1000, 0), "a negative offset that stays above zero");
    assert!(!run(2, 0), "wraps below address zero");
    assert!(!run(0xffff_ffff_ffff_fff0, 0x20), "wraps past the top");
    assert!(
        !run(0xffff_ffff_ffff_fff8, 8),
        "the end carries past the top"
    );
    assert!(!run(0, 8), "null base");
}

/// A raw pointer base (user data outside the root layout); a root descriptor's address refuses instead.
#[test]
fn smem_pointer_load_is_guarded_and_wave_level() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.extend([
        v(Ty::U32, Op::Input(Input::UserSgpr(10))),
        v(Ty::U32, Op::Input(Input::UserSgpr(11))),
        v(Ty::U64, Op::Compose(vec![ValueId(n), ValueId(n + 1)])),
    ]);
    m.blocks[0].instructions.extend((n..n + 3).map(ValueId));
    let (s, _) = build(m, vec![site(&smem(1, 20, 2, 8, NULL), &[(role::BASE, ValueId(n + 2))], ValueId(1))]);
    let s = lift(s).unwrap();
    let m = s.module();
    let (eff, a) = &mems(m)[0];
    assert!(m.values[eff.index()].op.traits().wave_level);
    assert_eq!(a.result, Some(Ty::V(Scalar::U32, 2)));
    assert!(a.guard.is_some() && a.descriptor.is_none());
    assert!(matches!(a.address, Address::Pointer { constant: 8, .. }), "{:?}", a.address);
    let (s, _) = build(one_block(), vec![site(&smem(1, 20, 2, 8, NULL), &[(role::BASE, ValueId(7))], ValueId(1))]);
    assert_eq!(obligation(lift(s)), "a descriptor word read as data", "s[2:3] is a root descriptor");
}

