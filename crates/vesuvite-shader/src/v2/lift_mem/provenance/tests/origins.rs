use super::*;

#[test]
fn constant_structure_dword3_reads_title_memory_by_address() {
    let d3 = crate::bvh::DESCRIPTOR_TYPE << 28 | crate::bvh::RETURN_BARYCENTRICS;
    let desc = |dword3: Op| Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return)],
        values: vec![
            v(Ty::U32, Op::Input(Input::UserSgpr(0))),
            v(Ty::U32, Op::Bits(u64::from(crate::bvh::BOX_SORT))),
            v(Ty::U32, Op::Bits(0)),
            v(Ty::U32, dword3),
            v(
                Ty::V(Scalar::U32, 4),
                Op::Compose(vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)]),
            ),
        ],
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let bvh = AccessUse {
        kind: DescKind::Bvh,
        writes: false,
        scalar: false,
    };
    let m = desc(Op::Bits(u64::from(d3)));
    assert_eq!(
        ray_memory(&m, ValueId(4), bvh, 4),
        Some(Origin::RayMemory { dword3: d3 })
    );
    let buffer = AccessUse {
        kind: DescKind::Buffer,
        ..bvh
    };
    assert_eq!(ray_memory(&m, ValueId(4), buffer, 4), None, "not a ray test");
    assert_eq!(ray_memory(&m, ValueId(4), bvh, 8), None, "not a 128-bit descriptor");
    let image = desc(Op::Bits(u64::from(d3 & 0x0fff_ffff)));
    assert_eq!(ray_memory(&image, ValueId(4), bvh, 4), None, "not the structure type");
    let loaded = desc(Op::Input(Input::UserSgpr(3)));
    assert_eq!(ray_memory(&loaded, ValueId(4), bvh, 4), None, "dword 3 is data");
}

/// `s[k:k+3]` = four constants, then the same with dword 3 a user SGPR.
pub(super) fn sampler_words(dword3: Op) -> Module {
    Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return)],
        values: vec![
            v(Ty::U32, Op::Bits(0x3000)),
            v(Ty::U32, Op::Bits(0x00f0_0000)),
            v(Ty::U32, Op::Bits(0x0950_0000)),
            v(Ty::U32, dword3),
            v(
                Ty::V(Scalar::U32, 4),
                Op::Compose(vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3)]),
            ),
        ],
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

pub(super) fn phi_join(phi: ValueId, block: BlockId, arms: Vec<(EdgeId, Origin)>) -> Origin {
    Origin::join(OriginId(0), Shape::Phi { phi, block, arms }, &FxMap::default())
}

pub(super) fn trace(m: &Module, v: ValueId, dwords: u8) -> Origin {
    let native = native();
    let fetches = FxMap::default();
    Tracer::new(m, &native, &fetches, FxMap::default()).origin(v, dwords, ValueId(0))
}

#[test]
fn four_constant_dwords_trace_to_an_immediate_sampler_and_joins_stay_fail_closed() {
    let words = [0x3000, 0x00f0_0000, 0x0950_0000, 0];
    let m = sampler_words(Op::Bits(0));
    let imm = trace(&m, ValueId(4), 4);
    assert_eq!(imm, Origin::Immediate(words));
    let data = trace(&sampler_words(Op::Input(Input::UserSgpr(3))), ValueId(4), 4);
    assert_eq!(data, Origin::Pending("descriptor register holds data"));
    assert_eq!(
        trace(&m, ValueId(4), 8),
        Origin::Pending("descriptor register holds data"),
        "an eight-dword image descriptor is never an immediate"
    );
    let select = |yes: Origin, no: Origin| {
        let shape = Shape::Select { condition: ValueId(0), anchor: ValueId(0), yes, no };
        Origin::join(OriginId(0), shape, &FxMap::default())
    };
    let other = Origin::Immediate([1, 0, 0, 0]);
    let fetched = Origin::Fetch { def: ValueId(0), dword: 0 };
    assert_eq!(immediate(&imm), Constant::One(words));
    assert_eq!(immediate(&select(imm.clone(), imm.clone())), Constant::One(words));
    assert_eq!(immediate(&select(imm.clone(), other)), Constant::Distinct);
    assert_eq!(immediate(&select(imm.clone(), fetched.clone())), Constant::Mixed);
    assert_eq!(immediate(&fetched), Constant::None);
    let phi = |arms: Vec<Origin>| {
        let arms = arms.into_iter().map(|a| (from(0), a)).collect();
        phi_join(ValueId(0), BlockId(0), arms)
    };
    assert_eq!(immediate(&phi(vec![imm.clone(), imm.clone()])), Constant::One(words));
    assert_eq!(
        immediate(&phi(vec![imm.clone(), Origin::Pending("dead")])),
        Constant::Mixed,
        "an unresolved arm never collapses into the immediate"
    );
}

/// A sampler waterfall (0183e5d33b3eec8f @0x2c40): `s_i = Read(x_i, lane)` over four constant dwords `x` (1-4),
/// u64 compares (`cmp`) of dwords 0-1 (Ballot 15) and 2-3 (Ballot 21), EXEC `guard` (23), and the sampler operand (24).
fn waterfall(cmp: CmpOp, guard: fn(ValueId, ValueId) -> Op) -> (Module, ValueId) {
    let mut values = vec![v(Ty::Mask, Op::EntryExec)];
    values.extend([0x3000u64, 0x00f0_0000, 0x0950_0000, 0].map(|w| v(Ty::U32, Op::Bits(w))));
    values.push(v(Ty::U32, Op::Input(Input::UserSgpr(9))));
    values.extend((1..5).map(|x| v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(x), ValueId(5)])))));
    for (s, x) in [(6, 1), (8, 3)] {
        let at = values.len() as u32;
        let pair = |a: u32| Op::Compose(vec![ValueId(a), ValueId(a + 1)]);
        values.push(v(Ty::V(Scalar::U32, 2), pair(s)));
        values.push(v(Ty::U64, Op::Bitcast(ValueId(at))));
        values.push(v(Ty::V(Scalar::U32, 2), pair(x)));
        values.push(v(Ty::U64, Op::Bitcast(ValueId(at + 2))));
        let eq = Op::Int(IntOp::Cmp { op: cmp, signed: false }, Args::new(&[ValueId(at + 1), ValueId(at + 3)]));
        values.push(v(Ty::BOOL, eq));
        values.push(v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(at + 4)]))));
    }
    values.push(v(Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ValueId(15), ValueId(0)]))));
    values.push(v(Ty::Mask, guard(ValueId(21), ValueId(22))));
    values.push(v(Ty::V(Scalar::U32, 4), Op::Compose((6..10).map(ValueId).collect())));
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    (m, ValueId(23))
}

#[test]
fn a_waterfall_guard_reads_each_lanes_own_descriptor_and_fails_closed_otherwise() {
    let and = |a, b| Op::Mask(MaskOp::And, Args::new(&[a, b]));
    let words = Origin::Immediate([0x3000, 0x00f0_0000, 0x0950_0000, 0]);
    let origin = |m: &Module, lanes: u32| {
        let native = native();
        let fetches = FxMap::default();
        Tracer::new(m, &native, &fetches, FxMap::default()).origin(ValueId(24), 4, ValueId(lanes))
    };
    let (m, guard) = waterfall(CmpOp::Eq, and);
    assert_eq!(origin(&m, guard.0), words, "both dword pairs equal under the access EXEC");
    let data = Origin::Pending("descriptor register holds data");
    assert_eq!(origin(&m, 0), data, "an unguarded readfirstlane is lane 0's descriptor for every lane");
    assert_eq!(origin(&m, 22), data, "dwords 2-3 unguarded");
    let (m, guard) = waterfall(CmpOp::Eq, |a, b| Op::Mask(MaskOp::Or, Args::new(&[a, b])));
    assert_eq!(origin(&m, guard.0), data, "a disjunction proves neither compare");
    let (m, guard) = waterfall(CmpOp::Le, and);
    assert_eq!(origin(&m, guard.0), data, "only equality pins the read to the lane's own value");
}

#[test]
fn pending_arms_neither_mix_with_an_immediate_sampler_nor_bind_a_carrier() {
    let sampler = Origin::Immediate([0x3000, 0x00f0_0000, 0x0950_0000, 0]);
    let phi = |arms: Vec<Origin>| {
        let arms = arms.into_iter().enumerate().map(|(k, a)| (from(k), a)).collect();
        phi_join(ValueId(0), BlockId(0), arms)
    };
    let Origin::Join(j) = phi(vec![Origin::Pending("skip"), sampler.clone()]) else { unreachable!() };
    assert_eq!(j.live, Some(immediate(&sampler)), "a skip arm is discharged or refused, never mixed");
    assert!(zero_arms_only(&Origin::Join(j.clone())));
    assert_eq!(j.pending, None);
    let all = phi(vec![Origin::Pending("a"), Origin::Immediate([0; 4]), Origin::Pending("b")]);
    assert_eq!(pending_arm(&all), Some("a"), "an all-pending phi is one pending arm");
    let outer = phi(vec![all.clone(), Origin::Fetch { def: ValueId(0), dword: 0 }]);
    let Origin::Join(o) = &outer else { unreachable!() };
    assert_eq!((o.pending, o.live), (None, Some(Constant::None)), "the bound arm stays the only carrier");
    let fetched = phi(vec![Origin::Pending("a"), Origin::Fetch { def: ValueId(0), dword: 0 }]);
    assert_eq!(pending_arm(&fetched), None);
    assert_eq!(pending_arm(&phi(vec![Origin::Immediate([0; 4])])), None, "zero arms alone are a constant");
    let select = |yes: Origin, no: Origin| {
        Origin::join(OriginId(0), Shape::Select { condition: ValueId(0), anchor: ValueId(0), yes, no }, &FxMap::default())
    };
    let stale = select(Origin::Pending("a"), Origin::Pending("b"));
    assert_eq!(pending_arm(&stale), Some("a"), "every lane of an all-stale select is stale");
    let fetch = Origin::Fetch { def: ValueId(0), dword: 0 };
    assert_eq!(pending_arm(&select(Origin::Pending("a"), fetch)), None, "a bound lane keeps the select live");
    let Origin::Join(mixed) = phi(vec![sampler, Origin::Fetch { def: ValueId(0), dword: 0 }]) else { unreachable!() };
    assert_eq!(mixed.live, Some(Constant::Mixed), "a bound arm beside an immediate still refuses");
}

/// Loop phis 10-12 over two four-dword immediates A (4) and B (9), as 94d6166050773465's five-phi web at 0x36ac;
/// `arms` gives each phi's two arms.
fn phi_web(arms: [[u32; 2]; 3]) -> Origin {
    let edge = |from: usize, successor: usize| EdgeId { from: BlockId(from), successor };
    let quad = Ty::V(Scalar::U32, 4);
    let mut values: Vec<Value> = Vec::new();
    for base in [0x3000u64, 0x4000] {
        let at = values.len() as u32;
        values.extend((0..4).map(|k| v(Ty::U32, Op::Bits(base + k))));
        values.push(v(quad, Op::Compose((at..at + 4).map(ValueId).collect())));
    }
    for (k, [a, b]) in arms.into_iter().enumerate() {
        values.push(v(quad, Op::Phi(vec![(edge(k, 0), ValueId(a)), (edge(k, 1), ValueId(b))])));
    }
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let native = native();
    let fetches = FxMap::default();
    let blocks = (10..13).map(|p| (ValueId(p), BlockId(1))).collect();
    Tracer::new(&m, &native, &fetches, blocks).origin(ValueId(10), 4, ValueId(0))
}

#[test]
fn a_phi_cycle_with_one_outside_origin_collapses_to_it() {
    let a = Origin::Immediate([0x3000, 0x3001, 0x3002, 0x3003]);
    assert_eq!(phi_web([[4, 12], [10, 12], [11, 10]]), a, "three phis, only A enters");
    assert_eq!(phi_web([[4, 11], [12, 4], [11, 10]]), a, "A enters twice");
    let two = phi_web([[4, 12], [9, 12], [11, 10]]);
    assert_ne!(two, a, "B also enters: the cycle varies");
    assert!(format!("{two:?}").contains("descriptor varies around a cycle"), "{two:?}");
    let none = phi_web([[11, 12], [10, 12], [11, 10]]);
    let text = format!("{none:?}");
    assert!(
        text.contains("descriptor varies around a cycle") && !text.contains("Immediate"),
        "no origin enters the cycle: {none:?}"
    );
}

/// Witnesses 14b31cc7/53c898f8/736f6474/060053cd build sampler dword 2 with `s_brev_b32 s, 40`.
#[test]
fn scalar_alu_constants_fold_into_an_immediate_sampler() {
    let brev = |x: u32| {
        let mut m = sampler_words(Op::Bits(0));
        m.values[2] = v(Ty::U32, Op::Int(IntOp::BitReverse, Args::new(&[ValueId(5)])));
        m.values.push(v(Ty::U32, Op::Bits(u64::from(x))));
        m
    };
    assert_eq!(
        trace(&brev(40), ValueId(4), 4),
        Origin::Immediate([0x3000, 0x00f0_0000, 0x1400_0000, 0])
    );
    let mut data = brev(40);
    data.values[5] = v(Ty::U32, Op::Input(Input::UserSgpr(3)));
    assert_eq!(
        trace(&data, ValueId(4), 4),
        Origin::Pending("descriptor register holds data"),
        "an ALU op over data is still data"
    );
    let mut shifted = sampler_words(Op::Bits(0));
    shifted.values[3] = v(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(5), ValueId(5)])));
    shifted.values.push(v(Ty::U32, Op::Bits(32)));
    assert_eq!(
        trace(&shifted, ValueId(4), 4),
        Origin::Pending("descriptor register holds data"),
        "an out-of-range shift is not folded"
    );
    assert_eq!(const_u32(&brev(40), ValueId(2), 0), None, "depth bounds the fold");
}

/// `s[0:7]` joined from two `s_load_dwordx8` fetches: one phi per register at the join (witness 04be1ad6).
fn per_register_join(edges: [EdgeId; 2], second_block: usize) -> (Module, FxMap<ValueId, BlockId>) {
    let mut values = vec![
        v(Ty::V(Scalar::U32, 8), Op::Bits(0)),
        v(Ty::V(Scalar::U32, 8), Op::Bits(0)),
    ];
    for f in 0..2u32 {
        for k in 0..8u8 {
            values.push(v(Ty::U32, Op::Extract { value: ValueId(f), index: k }));
        }
    }
    let mut phi_block = FxMap::default();
    for k in 0..8u32 {
        let id = ValueId(values.len() as u32);
        let arms = vec![(edges[0], ValueId(2 + k)), (edges[1], ValueId(10 + k))];
        values.push(v(Ty::U32, Op::Phi(arms)));
        let b = if k == 7 { second_block } else { 1 };
        phi_block.insert(id, BlockId(b));
    }
    values.push(v(Ty::V(Scalar::U32, 8), Op::Compose((18..26).map(ValueId).collect())));
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W32,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    (m, phi_block)
}

pub(super) fn fetch8() -> Fetch {
    Fetch {
        slot: 0,
        heap: Heap::Table,
        kind: Some(ResourceType::Uav),
        stride: None,
        dwords: 8,
        terms: Vec::new(),
        constant: 0x40,
    }
}

fn trace_join(m: &Module, phi_block: FxMap<ValueId, BlockId>, v: ValueId) -> Origin {
    let native = native();
    let fetches = FxMap::from_iter([(ValueId(0), fetch8()), (ValueId(1), fetch8())]);
    Tracer::new(m, &native, &fetches, phi_block).origin(v, 8, ValueId(0))
}

#[test]
fn per_register_phis_of_two_fetches_trace_to_one_descriptor_phi() {
    let (m, blocks) = per_register_join([from(1), from(2)], 1);
    assert_eq!(
        trace_join(&m, blocks, ValueId(26)),
        phi_join(
            ValueId(18),
            BlockId(1),
            vec![
                (from(1), Origin::Fetch { def: ValueId(0), dword: 0 }),
                (from(2), Origin::Fetch { def: ValueId(1), dword: 0 }),
            ],
        )
    );
    let (m, blocks) = per_register_join([from(1), from(2)], 3);
    assert_eq!(
        trace_join(&m, blocks, ValueId(26)),
        Origin::Pending("descriptor register holds data"),
        "registers joined at different blocks are not one descriptor"
    );
    let (mut m, blocks) = per_register_join([from(1), from(2)], 1);
    if let Op::Phi(arms) = &mut m.values[25].op {
        arms.swap(0, 1);
    }
    assert_eq!(
        trace_join(&m, blocks, ValueId(26)),
        Origin::Pending("descriptor register holds data"),
        "registers whose edges disagree are not one descriptor"
    );
    let (mut m, blocks) = per_register_join([from(1), from(2)], 1);
    if let Op::Phi(arms) = &mut m.values[25].op {
        arms[1].1 = ValueId(9);
    }
    let Origin::Join(j) = trace_join(&m, blocks, ValueId(26)) else {
        panic!("the join is still a phi")
    };
    let Shape::Phi { arms, .. } = &j.shape else {
        panic!("the join is still a phi")
    };
    assert_eq!(
        arms[1].1,
        Origin::Pending("descriptor register holds data"),
        "an arm mixing two fetches stays unresolved"
    );
}

/// A 40-level ladder where both arms of each phi reach the previous phi: 2^40 paths as a tree.
#[test]
fn diamond_ladder_traces_to_a_linear_shared_dag() {
    const LEVELS: u32 = 40;
    let quad = Ty::V(Scalar::U32, 4);
    let mut vals = vec![
        v(quad, Op::Bits(0)),
        v(quad, Op::Bits(0)),
        v(Ty::BOOL, Op::Bits(0)),
        v(Ty::BOOL, Op::Bits(1)),
        v(quad, Op::Phi(vec![(from(1), ValueId(0)), (from(2), ValueId(1))])),
    ];
    for _ in 0..LEVELS {
        let prev = ValueId(vals.len() as u32 - 1);
        let at = vals.len() as u32;
        vals.push(v(quad, Op::Select { condition: ValueId(2), yes: prev, no: ValueId(0) }));
        vals.push(v(quad, Op::Select { condition: ValueId(3), yes: prev, no: ValueId(1) }));
        vals.push(v(quad, Op::Phi(vec![(from(1), ValueId(at)), (from(2), ValueId(at + 1))])));
    }
    let top = ValueId(vals.len() as u32 - 1);
    let phi_block = (vals.iter().enumerate())
        .filter(|(_, x)| matches!(x.op, Op::Phi(_)))
        .map(|(i, _)| (ValueId(i as u32), BlockId(1)))
        .collect();
    let m = values(vals);
    let native = native();
    let fetch = Fetch { dwords: 4, stride: Some(16), ..fetch8() };
    let fetches = FxMap::from_iter([(ValueId(0), fetch.clone()), (ValueId(1), fetch)]);
    let start = std::time::Instant::now();
    let mut t = Tracer::new(&m, &native, &fetches, phi_block);
    let origin = t.origin(top, 4, ValueId(0));
    let took = start.elapsed();
    assert_eq!(t.joins, 3 * LEVELS + 1, "every phi and select is built once");
    assert!(took < std::time::Duration::from_millis(5), "{took:?}");
    assert_eq!(stride(&origin, &fetches), Some(16));
    assert_eq!(immediate(&origin), Constant::None);
    let fetched = |def: u32| Origin::Fetch { def: ValueId(def), dword: 0 };
    let mut at = origin;
    for level in (0..LEVELS).rev() {
        let Origin::Join(j) = &at else { panic!("level {level} is a join") };
        let Shape::Phi { phi, block, arms } = &j.shape else { panic!("level {level} is a phi") };
        assert_eq!((*phi, *block), (ValueId(4 + 3 * (level + 1)), BlockId(1)));
        let arm = |k: usize| match &arms[k].1 {
            Origin::Join(s) => match &s.shape {
                Shape::Select { condition, yes, no, .. } => (*condition, yes.clone(), no.clone()),
                _ => panic!("arm {k} is a select"),
            },
            _ => panic!("arm {k} is a select"),
        };
        let ((c0, y0, n0), (c1, y1, n1)) = (arm(0), arm(1));
        assert_eq!((c0, c1, n0, n1), (ValueId(2), ValueId(3), fetched(0), fetched(1)));
        let (Origin::Join(a), Origin::Join(b)) = (&y0, &y1) else { panic!("both arms reach the previous phi") };
        assert!(Rc::ptr_eq(a, b), "the previous phi is one shared node");
        at = y0;
    }
    let base = phi_join(ValueId(4), BlockId(1), vec![(from(1), fetched(0)), (from(2), fetched(1))]);
    assert_eq!(at, base);
}

#[test]
fn per_register_selects_on_one_condition_trace_to_one_select() {
    let (mut m, blocks) = per_register_join([from(1), from(2)], 1);
    for k in 0..8u32 {
        m.values[18 + k as usize].op = Op::Select {
            condition: ValueId(30),
            yes: ValueId(2 + k),
            no: ValueId(10 + k),
        };
    }
    assert_eq!(
        trace_join(&m, blocks.clone(), ValueId(26)),
        Origin::join(
            OriginId(0),
            Shape::Select {
                condition: ValueId(30),
                anchor: ValueId(18),
                yes: Origin::Fetch { def: ValueId(0), dword: 0 },
                no: Origin::Fetch { def: ValueId(1), dword: 0 },
            },
            &FxMap::default(),
        )
    );
    m.values[25].op = Op::Select {
        condition: ValueId(31),
        yes: ValueId(9),
        no: ValueId(17),
    };
    assert_eq!(
        trace_join(&m, blocks, ValueId(26)),
        Origin::Pending("descriptor register holds data"),
        "selects on different conditions are not one descriptor"
    );
}

#[test]
fn immediate_sampler_keys_by_its_words() {
    let words = [0x3000, 0, 0, 0];
    let mut m = sampler_words(Op::Bits(0));
    m.values[0] = v(Ty::Mask, Op::EntryExec);
    m.values.truncate(1);
    m.values.push(v(
        Ty::Desc(DescKind::Sampler),
        Op::Descriptor(ResourceProvenance::ImmediateSampler(words)),
    ));
    m.blocks[0].instructions = vec![ValueId(0), ValueId(1)];
    assert_eq!(
        origin_key(&m, ValueId(1)),
        Some(OriginKey::ImmediateSampler(words))
    );
    m.verify().unwrap();
    m.values[1].ty = Ty::Desc(DescKind::Buffer);
    assert!(m.verify().is_err(), "an immediate sampler is only ever a sampler");
}

