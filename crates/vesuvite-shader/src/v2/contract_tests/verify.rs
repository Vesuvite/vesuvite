use super::super::cfg::{BlockId, StructuredNode, Terminator};
use super::super::contracts::{Phase, V2Error};
use super::super::ir::{
    Address, Args, AtomicOp, CmpOp, CodeConsts, DescKind, DescWord, DescriptorArm, EffectId,
    ExecMask, FpOp, ImageDim, ImageShape, Input, IntOp, Invalid, MaskOp, MemAccess, MemOp,
    MemSpace, Module, Op, ResourceProvenance, Scalar, SysValue, TableBounds, Ty, UseSite, Value,
    ValueId, Width,
};
use super::super::lift_cfg::{
    DefClass, DefSpec, Implicit, ModeState, Operand, Owner, SiteSpec, Skeleton, Use,
};
use super::fixtures::{args, barrier, block, desc, edge, exec, fp32, from, ids, mem, simple, value};
use crate::ResourceType;

/// Two blocks: `0` (entry) branches on `cond` to `1`; `1` returns. Value 1 is a mask defined in block 1.
fn two_blocks() -> Module {
    let mut m = simple();
    m.values.extend([
        value(Ty::Mask, Op::Mask(MaskOp::Not, args(&[0]))),
        value(Ty::U32, Op::Bits(3)),
        value(Ty::U32, Op::Int(IntOp::Add, args(&[2, 2]))),
    ]);
    m.blocks = vec![
        block(&[0, 2], Terminator::Jump(edge(1))),
        block(&[1, 3], Terminator::Return),
    ];
    m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Return(BlockId(1)),
    ];
    m
}

#[test]
fn verify_rejects_use_not_dominated() {
    two_blocks().verify().unwrap();
    let check = |edit: fn(&mut Module), want: UseSite| {
        let mut m = two_blocks();
        edit(&mut m);
        match m.verify() {
            Err(Invalid::Dominance(_, site)) => assert_eq!(site, want),
            other => panic!("{want:?}: {other:?}"),
        }
    };
    check(
        |m| m.values[2].op = Op::Int(IntOp::Add, args(&[3, 3])),
        UseSite::Operand(ValueId(2), 0),
    );
    check(
        |m| m.values[2].guard = Some(ExecMask(ValueId(1))),
        UseSite::Guard(ValueId(2)),
    );
    check(
        |m| m.blocks[0].exec = ExecMask(ValueId(1)),
        UseSite::BlockExec(BlockId(0)),
    );
    check(
        |m| m.blocks[1].exec = ExecMask(ValueId(1)),
        UseSite::BlockExec(BlockId(1)),
    );
    check(
        |m| {
            if let Terminator::Jump(e) = &mut m.blocks[0].terminator {
                e.exec = ExecMask(ValueId(1));
            }
        },
        UseSite::EdgeExec(from(0, 0)),
    );
    check(
        |m| {
            m.values
                .push(value(Ty::BOOL, Op::Input(Input::UserSgpr(0))));
            m.blocks[1].instructions.push(ValueId(4));
            m.blocks.push(block(&[], Terminator::Return));
            m.blocks.push(block(&[], Terminator::Return));
            m.blocks[0].terminator = Terminator::If {
                condition: ValueId(4),
                yes: edge(2),
                no: edge(3),
            };
            m.blocks[1].terminator = Terminator::Return;
        },
        UseSite::Condition(BlockId(0)),
    );
    check(
        |m| {
            m.values
                .push(value(Ty::U32, Op::Phi(vec![(from(0, 0), ValueId(3))])));
            m.blocks[1].instructions.insert(0, ValueId(4));
        },
        UseSite::PhiArm(ValueId(4), from(0, 0)),
    );
    check(
        |m| {
            m.values.push(value(
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Heap {
                    index: ValueId(3),
                    kind: ResourceType::Srv,
                }),
            ));
            m.blocks[0].instructions.push(ValueId(4));
        },
        UseSite::ProvenanceIndex(ValueId(4)),
    );
    check(
        |m| {
            m.values.extend([
                value(Ty::Effect, Op::EntryEffect),
                value(
                    Ty::Desc(DescKind::Buffer),
                    Op::Descriptor(ResourceProvenance::Root {
                        slot: 0,
                        kind: ResourceType::Uav,
                    }),
                ),
                value(Ty::Effect, mem(MemOp::Store, 4, 5, 2, &[2], 1)),
            ]);
            m.blocks[0].instructions.extend(ids(&[4, 5, 6]));
            m.values
                .push(value(Ty::Effect, Op::Phi(vec![(from(0, 0), ValueId(6))])));
            m.blocks[1].instructions.insert(0, ValueId(7));
        },
        UseSite::MemLanes(ValueId(6)),
    );
}

#[test]
fn block_exec_may_be_defined_in_its_own_block_only_by_entry_or_phi() {
    let mut m = two_blocks();
    m.blocks[0].exec = ExecMask(ValueId(0));
    m.verify().unwrap();
    m.values
        .push(value(Ty::Mask, Op::Phi(vec![(from(0, 0), ValueId(0))])));
    m.blocks[1].instructions.insert(0, ValueId(4));
    m.blocks[1].exec = ExecMask(ValueId(4));
    m.verify().unwrap();
    let mut late = two_blocks();
    late.blocks[1].exec = ExecMask(ValueId(1));
    assert_eq!(
        late.verify(),
        Err(Invalid::Dominance(
            ValueId(1),
            UseSite::BlockExec(BlockId(1))
        ))
    );
    let mut moved = two_blocks();
    moved.blocks[0].instructions.retain(|&v| v != ValueId(0));
    moved.blocks[1].instructions.insert(0, ValueId(0));
    assert_eq!(moved.verify(), Err(Invalid::Definition(ValueId(0))));
}

#[test]
fn replace_all_uses_rewrites_guard_terminator_edge_exec() {
    let mut m = simple();
    m.values.extend([
        value(Ty::Mask, Op::Mask(MaskOp::Launch, args(&[]))),
        value(Ty::BOOL, Op::Mask(MaskOp::Any, args(&[0]))),
        value(Ty::U32, Op::Bits(1)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 0,
                index: ValueId(3),
                kind: ResourceType::Uav,
                bounds: TableBounds::Header,
            }),
        ),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::Effect, mem(MemOp::Store, 5, 4, 3, &[3], 0)),
        value(
            Ty::U32,
            Op::Phi(vec![(from(0, 0), ValueId(3)), (from(0, 1), ValueId(3))]),
        ),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::DescriptorPhi(vec![
                (from(0, 0), DescriptorArm::Bound(ValueId(4))),
                (from(0, 1), DescriptorArm::Bound(ValueId(4))),
            ]),
        ),
        value(
            Ty::Effect,
            Op::Phi(vec![(from(0, 0), ValueId(6)), (from(0, 1), ValueId(6))]),
        ),
    ]);
    if let Op::Mem(access) = &mut m.values[6].op {
        access.guard = Some(ValueId(2));
    }
    m.values[3].guard = Some(exec());
    m.blocks = vec![
        block(
            &[0, 1, 2, 3, 4, 5, 6],
            Terminator::If {
                condition: ValueId(2),
                yes: edge(1),
                no: edge(1),
            },
        ),
        block(&[7, 8, 9], Terminator::Return),
    ];
    m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![],
            no: vec![],
            merge: BlockId(1),
        },
        StructuredNode::Return(BlockId(1)),
    ];
    m.verify().unwrap();
    let mut sites = Vec::new();
    m.for_each_use_mut(|site, v| sites.push((site, *v)));
    for want in [
        (UseSite::Guard(ValueId(3)), ValueId(0)),
        (UseSite::BlockExec(BlockId(1)), ValueId(0)),
        (UseSite::Condition(BlockId(0)), ValueId(2)),
        (UseSite::EdgeExec(from(0, 1)), ValueId(0)),
        (UseSite::PhiArm(ValueId(7), from(0, 1)), ValueId(3)),
        (UseSite::DescArm(ValueId(8), from(0, 0)), ValueId(4)),
        (UseSite::ProvenanceIndex(ValueId(4)), ValueId(3)),
        (UseSite::MemLanes(ValueId(6)), ValueId(0)),
        (UseSite::MemGuard(ValueId(6)), ValueId(2)),
        (UseSite::Operand(ValueId(6), 0), ValueId(5)),
    ] {
        assert!(sites.contains(&want), "{want:?}");
    }
    m.replace_all_uses(ValueId(0), ValueId(1));
    m.replace_all_uses(ValueId(2), ValueId(1));
    let mut left = Vec::new();
    m.for_each_use_mut(|site, v| {
        if *v == ValueId(0) || *v == ValueId(2) {
            left.push(site);
        }
    });
    assert!(left.is_empty(), "{left:?}");
    assert_eq!(m.blocks[1].exec, ExecMask(ValueId(1)));
    assert!(matches!(
        m.blocks[0].terminator,
        Terminator::If {
            condition: ValueId(1),
            ..
        }
    ));
    let Op::Mem(access) = &m.values[6].op else {
        panic!()
    };
    assert_eq!(
        (access.lanes, access.guard),
        (ExecMask(ValueId(1)), Some(ValueId(1)))
    );
}

#[test]
fn loaded_projection_is_single_and_typed() {
    let mut m = simple();
    let mut load = mem(MemOp::Load, 1, 2, 3, &[], 0);
    if let Op::Mem(access) = &mut load {
        access.result = Some(Ty::V(Scalar::U32, 4));
    }
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(
            desc(),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 0,
                kind: ResourceType::Srv,
            }),
        ),
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Effect, load),
        value(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(4)))),
        value(
            Ty::U32,
            Op::Extract {
                value: ValueId(5),
                index: 3,
            },
        ),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5, 6]));
    m.verify().unwrap();
    m.values[6].op = Op::Extract {
        value: ValueId(5),
        index: 4,
    };
    assert_eq!(m.verify(), Err(Invalid::Projection(ValueId(6))));
    m.values[6].op = Op::Loaded(EffectId(ValueId(4)));
    m.values[6].ty = Ty::V(Scalar::U32, 4);
    assert_eq!(m.verify(), Err(Invalid::Projection(ValueId(4))));
}

fn cmpx_skeleton() -> (Skeleton, super::super::lift_cfg::SiteId) {
    let word: u32 = (0x3e << 25) | (0xd2 << 17) | (1 << 9) | 256;
    let bytes: Vec<u8> = [word, 0xbf81_0000]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let code = crate::gfx10::decode(&bytes).unwrap();
    assert!(code[0].name().is_some_and(|n| n.starts_with("v_cmpx")));
    let fields = code[0].fields(false);
    let mut m = simple();
    m.guest = Width::W32;
    m.values.push(value(Ty::U32, Op::Input(Input::UserSgpr(0))));
    m.blocks[0].instructions.push(ValueId(1));
    let mut s = Skeleton::new(m, vec![(code[0].clone(), fields)]);
    let site = s
        .add_site(SiteSpec {
            block: BlockId(0),
            inst: 0,
            exec: exec(),
            mode: ModeState::CONSOLE_ENTRY,
            uses: vec![
                Use {
                    operand: Operand::Src(0),
                    value: ValueId(1),
                },
                Use {
                    operand: Operand::Implicit(Implicit::Exec),
                    value: ValueId(0),
                },
            ],
            defs: &[
                DefSpec {
                    operand: Operand::Implicit(Implicit::CmpResult),
                    owner: Owner::B,
                    dwords: 1,
                    class: DefClass::Mask,
                    lane_masked: false,
                },
                DefSpec {
                    operand: Operand::Implicit(Implicit::Exec),
                    owner: Owner::A,
                    dwords: 1,
                    class: DefClass::Mask,
                    lane_masked: false,
                },
            ],
            effects: &[],
            after: None,
        })
        .unwrap();
    (s, site)
}

#[test]
fn vcmpx_has_two_definitions_with_their_own_owners() {
    let (mut s, site) = cmpx_skeleton();
    assert_eq!(s.sites_for(Owner::A).collect::<Vec<_>>(), [site]);
    assert_eq!(s.sites_for(Owner::B).collect::<Vec<_>>(), [site]);
    assert_eq!(s.sites_for(Owner::C).count(), 0);
    let exec_def = Operand::Implicit(Implicit::Exec);
    let cmp_def = Operand::Implicit(Implicit::CmpResult);
    {
        let mut a = s.cx(site, Owner::A);
        let cmp = a.def_value(cmp_def).unwrap();
        let cur = a.read(exec_def, Ty::Mask).unwrap();
        a.fill(
            exec_def,
            Ty::Mask,
            Op::Mask(MaskOp::And, Args::new(&[cur, cmp])),
        )
        .unwrap();
        assert!(matches!(
            a.fill(cmp_def, Ty::Mask, Op::Bits(0)),
            Err(V2Error::Invalid(Invalid::Owner(_)))
        ));
    }
    let unfilled = match cmpx_skeleton().0.seal() {
        Err(V2Error::Refused(r)) => r,
        other => panic!("{other:?}"),
    };
    assert_eq!(unfilled.phase, Phase::Lift);
    assert_eq!(unfilled.offset, Some(0));
    assert!(unfilled.obligation.contains("owned by B"));
    {
        let mut b = s.cx(site, Owner::B);
        assert!(matches!(
            b.fill(exec_def, Ty::Mask, Op::Bits(0)),
            Err(V2Error::Invalid(Invalid::Owner(_)))
        ));
        let x = b.read(Operand::Src(0), Ty::F32).unwrap();
        let again = b.read(Operand::Src(0), Ty::F32).unwrap();
        assert_eq!(x, again);
        let zero = b.konst(Ty::F32, 0);
        let lt = b.push(
            Ty::BOOL,
            Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, zero]), fp32()),
        );
        b.fill(
            cmp_def,
            Ty::Mask,
            Op::Mask(MaskOp::Ballot, Args::new(&[lt])),
        )
        .unwrap();
        assert!(b.fill(cmp_def, Ty::Mask, Op::Bits(0)).is_err());
    }
    let m = s.seal().unwrap();
    let order = &m.blocks[0].instructions;
    let pos = |v: ValueId| order.iter().position(|&x| x == v).unwrap();
    let cast = order
        .iter()
        .copied()
        .find(|&v| matches!(m.values[v.index()].op, Op::Bitcast(ValueId(1))))
        .unwrap();
    assert!(pos(ValueId(1)) < pos(cast));
    let defs: Vec<_> = order
        .iter()
        .copied()
        .filter(|&v| {
            matches!(
                m.values[v.index()].op,
                Op::Mask(MaskOp::And | MaskOp::Ballot, _)
            )
        })
        .collect();
    assert!(matches!(
        m.values[defs[0].index()].op,
        Op::Mask(MaskOp::Ballot, _)
    ));
    assert!(matches!(
        m.values[defs[1].index()].op,
        Op::Mask(MaskOp::And, _)
    ));
    assert_eq!(m.blocks[0].sites, 0..1);
}

#[test]
fn effect_slots_chain_in_order_and_check_their_token() {
    let mut m = simple();
    m.values.push(value(Ty::Effect, Op::EntryEffect));
    m.blocks[0].instructions.push(ValueId(1));
    let word: u32 = 0xbf81_0000;
    let code = crate::gfx10::decode(&word.to_le_bytes()).unwrap();
    let fields = code[0].fields(false);
    let mut s = Skeleton::new(m, vec![(code[0].clone(), fields)]);
    let site = s
        .add_site(SiteSpec {
            block: BlockId(0),
            inst: 0,
            exec: exec(),
            mode: ModeState::CONSOLE_ENTRY,
            uses: vec![],
            defs: &[],
            effects: &[Owner::D, Owner::D],
            after: Some(EffectId(ValueId(1))),
        })
        .unwrap();
    let slots: Vec<_> = s.site(site).unwrap().effects.clone();
    assert_eq!(slots[0].after, EffectId(ValueId(1)));
    assert_eq!(slots[1].after, EffectId(slots[0].value));
    let mut d = s.cx(site, Owner::D);
    assert!(d.fill_effect(barrier(5)).is_err());
    let first = d.fill_effect(barrier(1)).unwrap();
    d.fill_effect(barrier(first.0.0)).unwrap();
    assert!(d.fill_effect(barrier(first.0.0)).is_err());
    let m = s.seal().unwrap();
    assert_eq!(m.blocks[0].instructions.len(), 4);
}

fn root_desc(kind: DescKind) -> Value {
    value(
        Ty::Desc(kind),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 0,
            kind: ResourceType::Srv,
        }),
    )
}

#[test]
fn desc_word_checks_descriptor_kind_word_and_result() {
    let image = DescKind::Image(ImageShape {
        dim: ImageDim::D2,
        arrayed: false,
        msaa: false,
    });
    let mut m = simple();
    m.values.extend([
        root_desc(DescKind::Buffer),
        root_desc(image),
        value(Ty::U32, Op::DescWord { desc: ValueId(1), word: DescWord::BufferAddress(1) }),
        value(Ty::U32, Op::DescWord { desc: ValueId(1), word: DescWord::BufferRecords }),
        value(Ty::U32, Op::DescWord { desc: ValueId(2), word: DescWord::Image(4) }),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5]));
    m.verify().unwrap();
    let traits = m.values[3].op.traits();
    assert!(!traits.volatile && !traits.collective && !traits.derivative && traits.effect.is_none());
    assert_eq!(m.values[3].op.operands().collect::<Vec<_>>(), ids(&[1]));
    for (at, desc, word) in [
        (3, 1, DescWord::Image(1)),
        (3, 1, DescWord::BufferAddress(2)),
        (5, 2, DescWord::BufferRecords),
        (5, 2, DescWord::Image(0)),
        (5, 2, DescWord::Image(5)),
        (4, 3, DescWord::BufferRecords),
    ] {
        let good = m.values[at].op.clone();
        m.values[at].op = Op::DescWord { desc: ValueId(desc), word };
        assert_eq!(m.verify(), Err(Invalid::Type(ValueId(desc))), "{word:?}");
        m.values[at].op = good;
    }
    m.values[3].ty = Ty::U64;
    assert_eq!(m.verify(), Err(Invalid::Type(ValueId(3))));
}

#[test]
fn pc_sys_value_is_u64_only() {
    let mut m = simple();
    m.values.push(value(Ty::U64, Op::Sys(SysValue::Pc(4))));
    m.blocks[0].instructions.push(ValueId(1));
    m.verify().unwrap();
    m.values[1].ty = Ty::U32;
    assert_eq!(m.verify(), Err(Invalid::Type(ValueId(1))));
}

#[test]
fn code_const_accepts_only_descriptorless_loads() {
    let mut m = simple();
    let mut load = mem(MemOp::Load, 1, 2, 3, &[], 0);
    if let Op::Mem(a) = &mut load {
        a.space = MemSpace::CodeConst;
        a.descriptor = None;
        a.address = Address::Pointer {
            address: ValueId(2),
            offset: None,
            constant: 0,
        };
        a.result = Some(Ty::U32);
    }
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U64, Op::Bits(0)),
        value(Ty::Effect, load),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(3)))),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4]));
    m.code_consts = Some(CodeConsts { base: 0, words: Box::new([1, 2]) });
    m.verify().unwrap();
    let edits: [fn(&mut MemAccess); 3] = [
        |a| a.op = MemOp::Atomic { op: AtomicOp::Add, returns: true },
        |a| a.descriptor = Some(ValueId(2)),
        |a| a.result = None,
    ];
    for edit in edits {
        let mut bad = Module { code_consts: None, ..simple() };
        bad.values = m.values.clone();
        bad.blocks[0].instructions = m.blocks[0].instructions.clone();
        if let Op::Mem(a) = &mut bad.values[3].op {
            edit(a);
        }
        assert!(bad.verify().is_err());
    }
}
