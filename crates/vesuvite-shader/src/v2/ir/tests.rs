use super::*;
use crate::v2::cfg::{Block, BlockId, Edge, StructuredNode, Terminator};

fn minimal_cs(extra: Vec<(Ty, Op)>) -> Module {
    let mut values = vec![
        Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
        Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
    ];
    for (i, (ty, op)) in extra.into_iter().enumerate() {
        values.push(Value { offset: (i + 1) * 4, ty, op, guard: None });
    }
    let instructions: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
    Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), instructions, Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

#[test]
fn host_subgroup_any_verifies_mask_operand_bool_result_and_dominance() {
    let ok = minimal_cs(vec![(Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }))]);
    assert!(ok.verify().is_ok());

    let non_mask_u32 = minimal_cs(vec![
        (Ty::U32, Op::Bits(7)),
        (Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(2) })),
    ]);
    assert_eq!(non_mask_u32.verify(), Err(Invalid::Type(ValueId(2))));

    let non_mask_bool = minimal_cs(vec![
        (Ty::BOOL, Op::Bits(1)),
        (Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(2) })),
    ]);
    assert_eq!(non_mask_bool.verify(), Err(Invalid::Type(ValueId(2))));

    let wrong_result = minimal_cs(vec![(Ty::U32, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }))]);
    assert_eq!(wrong_result.verify(), Err(Invalid::Type(ValueId(2))));

    let bad_dom = minimal_cs(vec![
        (Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(3) })),
        (Ty::Mask, Op::Bits(1)),
    ]);
    assert_eq!(bad_dom.verify(), Err(Invalid::Dominance(ValueId(3), UseSite::Operand(ValueId(2), 0))));
}

#[test]
fn has_host_ops_tracks_presence_without_module_fields() {
    let guest = minimal_cs(vec![(Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[ValueId(0)])))]);
    assert!(!guest.has_host_ops());

    let host = minimal_cs(vec![(Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }))]);
    assert!(host.has_host_ops());
}

#[test]
fn host_subgroup_any_uses_rewrite_and_traits() {
    let mut m = minimal_cs(vec![
        (Ty::Mask, Op::Bits(3)),
        (Ty::Mask, Op::Bits(5)),
        (Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(2) })),
    ]);
    let host_id = ValueId(4);
    assert_eq!(m.values[host_id.index()].op.operands().collect::<Vec<_>>(), vec![ValueId(2)]);
    assert_eq!(
        m.values[host_id.index()].op.traits(),
        OpTraits { collective: true, ..OpTraits::default() }
    );
    assert!(m.values[host_id.index()].op.traits().effect.is_none());

    let mut sites = Vec::new();
    m.for_each_value_use_mut(host_id, |site, v| sites.push((site, *v)));
    assert_eq!(sites, vec![(UseSite::Operand(host_id, 0), ValueId(2))]);

    m.replace_all_uses(ValueId(2), ValueId(3));
    assert_eq!(m.values[host_id.index()].op, Op::Host(HostOp::SubgroupAny { exec: ValueId(3) }));
    assert!(m.verify().is_ok());
}

#[test]
fn host_subgroup_and_scratch_ops_verify_types_effects_and_semantics() {
    let u4 = Ty::V(Scalar::U32, 4);
    let ok_subgroup = minimal_cs(vec![
        (Ty::BOOL, Op::Bits(1)),
        (u4, Op::Host(HostOp::SubgroupBallot { pred: ValueId(2) })),
        (Ty::BOOL, Op::Host(HostOp::Elect)),
        (Ty::U32, Op::Host(HostOp::BallotFindMsb { ballot: ValueId(3) })),
    ]);
    assert!(ok_subgroup.verify().is_ok());
    assert!(ok_subgroup.values[3].op.traits().collective);
    assert!(ok_subgroup.values[3].op.traits().helper_sensitive);
    assert!(ok_subgroup.values[4].op.traits().collective);
    assert!(ok_subgroup.values[5].op.traits().collective);

    let bad_ballot = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (u4, Op::Host(HostOp::SubgroupBallot { pred: ValueId(2) })),
    ]);
    assert_eq!(bad_ballot.verify(), Err(Invalid::Type(ValueId(2))));

    let bad_msb = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Host(HostOp::BallotFindMsb { ballot: ValueId(2) })),
    ]);
    assert_eq!(bad_msb.verify(), Err(Invalid::Type(ValueId(2))));

    let ok_scratch = minimal_cs(vec![
        (Ty::U32, Op::Bits(42)),
        (
            Ty::U32,
            Op::Host(HostOp::ScratchStore {
                site: 0,
                slot: 0,
                kind: ScratchStoreKind::FirstLane { src: ValueId(2), exec: ValueId(0), dwords: 1 },
            }),
        ),
        (
            Ty::Effect,
            Op::Host(HostOp::WorkgroupBarrier {
                after: EffectId(ValueId(1)),
                slot: Some(ValueId(3)),
                scope: HostScope::Workgroup,
                semantics: BARRIER_WORKGROUP_SEMANTICS,
            }),
        ),
        (
            Ty::U32,
            Op::Host(HostOp::ScratchLoad {
                site: 0,
                slot: ValueId(3),
                kind: ScratchLoadKind::FirstLane { dwords: 1 },
            }),
        ),
    ]);
    assert!(ok_scratch.verify().is_ok());
    assert_eq!(ok_scratch.values[4].op.traits().effect, Some(EffectId(ValueId(1))));
    assert!(ok_scratch.values[4].op.traits().volatile);

    let ok_device_fence = minimal_cs(vec![(
        Ty::Effect,
        Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(ValueId(1)),
            slot: None,
            scope: HostScope::Device,
            semantics: BARRIER_DEVICE_FENCE_SEMANTICS,
        }),
    )]);
    assert!(ok_device_fence.verify().is_ok());

    let bad_device_sem = minimal_cs(vec![(
        Ty::Effect,
        Op::Host(HostOp::WorkgroupBarrier {
            after: EffectId(ValueId(1)),
            slot: None,
            scope: HostScope::Device,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        }),
    )]);
    assert_eq!(bad_device_sem.verify(), Err(Invalid::Type(ValueId(2))));

    let bad_slot_align = minimal_cs(vec![(
        Ty::U32,
        Op::Host(HostOp::ScratchStore {
            site: 0,
            slot: 2,
            kind: ScratchStoreKind::MaskWords { mask: ValueId(0) },
        }),
    )]);
    assert_eq!(bad_slot_align.verify(), Err(Invalid::Type(ValueId(2))));
}

fn jump(to: usize) -> Terminator {
    Terminator::Jump(Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) })
}

fn edge(from: usize, successor: usize) -> EdgeId {
    EdgeId { from: BlockId(from), successor }
}

/// Value 0 is the entry EXEC in block 0; `vals` append in order to their block (no effect tokens).
fn multi_block(terms: Vec<Terminator>, vals: Vec<(usize, Ty, Op)>) -> Module {
    let mut values = vec![Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None }];
    let mut insts = vec![Vec::new(); terms.len()];
    insts[0].push(ValueId(0));
    for (i, (block, ty, op)) in vals.into_iter().enumerate() {
        insts[block].push(ValueId(values.len() as u32));
        values.push(Value { offset: (i + 1) * 4, ty, op, guard: None });
    }
    let blocks = terms
        .into_iter()
        .zip(insts)
        .map(|(t, ins)| Block::new(ExecMask(ValueId(0)), ins, t))
        .collect();
    Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        blocks,
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: Some([64, 1, 1]),
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

/// Entry (1: u32, 2: mask, 3: desc) switches: default -> merge, case k -> block k (1..=fan), each jumping to merge.
fn fan_in(fan: usize, merge_vals: Vec<(Ty, Op)>) -> Module {
    let merge = fan + 1;
    let cases = (1..=fan).map(|k| (k as u32, Edge { to: BlockId(k), exec: ExecMask(ValueId(0)) })).collect();
    let mut terms = vec![Terminator::Switch {
        selector: ValueId(1),
        default: Edge { to: BlockId(merge), exec: ExecMask(ValueId(0)) },
        cases,
    }];
    terms.extend((1..=fan).map(|_| jump(merge)));
    terms.push(Terminator::Return);
    let mut vals = vec![
        (0, Ty::U32, Op::Bits(7)),
        (0, Ty::Mask, Op::Bits(1)),
        (0, Ty::Desc(DescKind::Buffer), Op::Refused("desc")),
    ];
    vals.extend(merge_vals.into_iter().map(|(t, op)| (merge, t, op)));
    let mut m = multi_block(terms, vals);
    let arms = std::iter::once(Vec::new())
        .chain((1..=fan).map(|k| vec![StructuredNode::Block(BlockId(k))]))
        .collect();
    m.regions = vec![
        StructuredNode::Switch { header: BlockId(0), arms, merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    m
}

fn fan_edges(fan: usize) -> Vec<EdgeId> {
    std::iter::once(edge(0, 0)).chain((1..=fan).map(|k| edge(k, 0))).collect()
}

fn phi(edges: &[EdgeId], a: ValueId) -> Op {
    Op::Phi(edges.iter().map(|&e| (e, a)).collect())
}

fn desc_phi(edges: &[EdgeId]) -> Op {
    Op::DescriptorPhi(edges.iter().map(|&e| (e, DescriptorArm::Bound(ValueId(3)))).collect())
}

#[test]
fn verify_accepts_multi_pred_and_high_fan_in_phis() {
    for fan in [1, 2, 15, 16, 17, 40] {
        let mut edges = fan_edges(fan);
        edges.reverse();
        let m = fan_in(fan, vec![
            (Ty::U32, phi(&edges, ValueId(1))),
            (Ty::Desc(DescKind::Buffer), desc_phi(&edges)),
            (Ty::Mask, phi(&edges, ValueId(2))),
        ]);
        assert_eq!(m.verify(), Ok(()), "fan={fan}");
    }
}

#[test]
fn verify_rejects_bad_phi_edge_sets_on_both_lookup_paths() {
    for fan in [2, 20] {
        let edges = fan_edges(fan);
        let pid = ValueId(4);
        let cases: Vec<(&str, Vec<EdgeId>)> = vec![
            ("empty", vec![]),
            ("missing", edges[1..].to_vec()),
            ("foreign", edges.iter().copied().chain([edge(fan + 1, 0)]).collect()),
            ("dup valid", edges.iter().copied().chain([edges[1]]).collect()),
            ("dup foreign", edges.iter().copied().chain([edge(0, 9), edge(0, 9)]).collect()),
            ("foreign replaces", edges[1..].iter().copied().chain([edge(0, 1)]).collect()),
        ];
        for (name, arms) in cases {
            let m = fan_in(fan, vec![(Ty::U32, phi(&arms, ValueId(1)))]);
            assert_eq!(m.verify(), Err(Invalid::Phi(pid)), "phi fan={fan} {name}");
            let m = fan_in(fan, vec![(Ty::Desc(DescKind::Buffer), desc_phi(&arms))]);
            assert_eq!(m.verify(), Err(Invalid::Phi(pid)), "desc phi fan={fan} {name}");
        }
    }
}

#[test]
fn verify_phi_error_precedence_matches_arm_order() {
    for fan in [2, 20] {
        let edges = fan_edges(fan);
        let pid = ValueId(4);
        let bad = ValueId(2);
        let mut arms: Vec<(EdgeId, ValueId)> = edges.iter().map(|&e| (e, ValueId(1))).collect();
        arms.insert(1, (edge(0, 9), ValueId(1)));
        arms.push((edges[0], bad));
        let m = fan_in(fan, vec![(Ty::U32, Op::Phi(arms))]);
        assert_eq!(m.verify(), Err(Invalid::Type(bad)), "foreign then bad type fan={fan}");

        let mut arms: Vec<(EdgeId, ValueId)> = edges.iter().map(|&e| (e, ValueId(1))).collect();
        arms.push((edge(0, 9), ValueId(1)));
        arms.push((edge(0, 9), ValueId(1)));
        arms.push((edges[0], bad));
        let m = fan_in(fan, vec![(Ty::U32, Op::Phi(arms))]);
        assert_eq!(m.verify(), Err(Invalid::Phi(pid)), "dup foreign before bad type fan={fan}");

        let mut arms: Vec<(EdgeId, ValueId)> = edges.iter().map(|&e| (e, ValueId(1))).collect();
        arms.push((edges[1], bad));
        let m = fan_in(fan, vec![(Ty::U32, Op::Phi(arms))]);
        assert_eq!(m.verify(), Err(Invalid::Type(bad)), "phi checks type before duplicate fan={fan}");

        let mut arms: Vec<(EdgeId, DescriptorArm)> =
            edges.iter().map(|&e| (e, DescriptorArm::Pending("p"))).collect();
        arms.push((edges[1], DescriptorArm::Bound(bad)));
        let m = fan_in(fan, vec![(Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(arms))]);
        assert_eq!(m.verify(), Err(Invalid::Phi(pid)), "desc dup before bad bound fan={fan}");

        let mut arms: Vec<(EdgeId, DescriptorArm)> =
            edges.iter().map(|&e| (e, DescriptorArm::Pending("p"))).collect();
        arms.insert(0, (edge(0, 9), DescriptorArm::Pending("p")));
        arms.push((edge(fan + 1, 3), DescriptorArm::Bound(bad)));
        let m = fan_in(fan, vec![(Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(arms))]);
        assert_eq!(m.verify(), Err(Invalid::Type(bad)), "desc foreign then bad bound fan={fan}");

        let m = fan_in(fan, vec![(Ty::U32, desc_phi(&edges))]);
        assert_eq!(m.verify(), Err(Invalid::Type(pid)), "desc phi result type first fan={fan}");
    }
}

#[test]
fn verify_mem_address_operands_allow_desc_and_reject_non_data() {
    let store = |index: ValueId, offset: ValueId| {
        let a = MemAccess {
            after: EffectId(ValueId(1)),
            op: MemOp::Store,
            space: MemSpace::Buffer,
            descriptor: Some(ValueId(3)),
            sampler: None,
            address: Address::Offset { index: Some(index), offset: Some(offset), soffset: None, constant: 0 },
            data: Args::new(&[ValueId(2)]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        };
        (Ty::Effect, Op::Mem(Box::new(a)))
    };
    let pre = || {
        vec![
            (Ty::U32, Op::Bits(4)),
            (Ty::Desc(DescKind::Buffer), Op::Refused("desc")),
            (Ty::Mask, Op::Bits(1)),
        ]
    };
    let with = |s: (Ty, Op)| {
        let mut v = pre();
        v.push(s);
        minimal_cs(v)
    };
    assert_eq!(with(store(ValueId(3), ValueId(2))).verify(), Ok(()));
    assert_eq!(with(store(ValueId(2), ValueId(4))).verify(), Err(Invalid::Type(ValueId(4))));
    assert_eq!(with(store(ValueId(4), ValueId(2))).verify(), Err(Invalid::Type(ValueId(4))));
    assert_eq!(with(store(ValueId(2), ValueId(99))).verify(), Err(Invalid::Value(ValueId(99))));
}

#[test]
fn io_guard_and_export_slot_verify_and_rewrite() {
    let make = |guard: Option<ValueId>, slot: Option<ValueId>| {
        minimal_cs(vec![
            (Ty::U32, Op::Bits(7)),
            (Ty::U32, Op::Bits(9)),
            (Ty::BOOL, Op::Bits(1)),
            (Ty::BOOL, Op::Bits(0)),
            (
                Ty::Effect,
                Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(1)),
                    op: IoOp::Export {
                        target: ExportTarget::Pos(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(2)],
                        channels: 1,
                        done: true,
                        valid_mask: false,
                        slot,
                    },
                    lanes: ExecMask(ValueId(0)),
                    guard,
                })),
            ),
        ])
    };
    let mut m = make(Some(ValueId(4)), Some(ValueId(2)));
    assert_eq!(m.verify(), Ok(()));
    let io_id = ValueId(6);
    assert_eq!(
        m.values[io_id.index()].op.operands().collect::<Vec<_>>(),
        vec![ValueId(1), ValueId(2), ValueId(2), ValueId(0), ValueId(4)]
    );
    m.replace_all_uses(ValueId(4), ValueId(5));
    m.replace_all_uses(ValueId(2), ValueId(3));
    let Op::Io(io) = &m.values[io_id.index()].op else { panic!("expected Op::Io") };
    assert_eq!(io.guard, Some(ValueId(5)));
    assert!(matches!(&io.op, IoOp::Export { data, slot: Some(s), .. } if data == &[ValueId(3)] && *s == ValueId(3)));
    assert_eq!(m.verify(), Ok(()));

    assert_eq!(make(Some(ValueId(2)), None).verify(), Err(Invalid::Type(ValueId(2))));
    assert_eq!(make(None, Some(ValueId(4))).verify(), Err(Invalid::Type(ValueId(4))));
}

#[test]
fn new_host_op_seams_verify_traits_and_rewrite() {
    let quad_dpp = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])),
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let mut m = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Bits(2)),
        (Ty::U32, Op::Bits(3)),
        (Ty::U32, Op::Bits(4)),
        (Ty::V(Scalar::U32, 3), Op::Compose(vec![ValueId(2), ValueId(3), ValueId(4)])),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: quad_dpp, args: Args::new(&[ValueId(2), ValueId(3)]), gate: FetchGate::exec(ValueId(0)) })),
        (Ty::U32, Op::Host(HostOp::RecordCount { bytes: ValueId(3), stride: ValueId(5) })),
        (Ty::U32, Op::Host(HostOp::TableWord { slot: 1, entry: 4, word: 1 })),
        (Ty::Desc(DescKind::Buffer), Op::Host(HostOp::SlotDesc { slot: ValueId(2), kind: DescKind::Buffer })),
        (
            Ty::Effect,
            Op::Mem(Box::new(MemAccess {
                after: EffectId(ValueId(1)),
                op: MemOp::Load,
                space: MemSpace::Buffer,
                descriptor: Some(ValueId(10)),
                sampler: None,
                address: Address::Offset { index: None, offset: None, soffset: None, constant: 0 },
                data: Args::new(&[]),
                result: Some(Ty::U32),
                format: None,
                dmask: 1,
                flags: MemFlags { non_uniform: true, ..MemFlags::default() },
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            })),
        ),
    ]);
    assert_eq!(m.verify(), Ok(()));
    assert!(m.values[7].op.traits().collective);
    assert!(m.values[7].op.traits().derivative);
    assert!(m.values[7].op.traits().helper_sensitive);
    assert!(m.values[7].op.uses_quad_derivatives(HwStage::Ps));
    assert!(m.values[7].op.uses_quad_derivatives(HwStage::Cs));
    for id in [8, 9, 10] {
        assert_eq!(m.values[id].op.traits(), OpTraits::default());
    }
    assert_eq!(m.values[7].op.operands().collect::<Vec<_>>(), vec![ValueId(2), ValueId(3), ValueId(0)]);
    assert_eq!(m.values[8].op.operands().collect::<Vec<_>>(), vec![ValueId(3), ValueId(5)]);
    assert_eq!(m.values[9].op.operands().collect::<Vec<_>>(), Vec::<ValueId>::new());
    assert_eq!(m.values[10].op.operands().collect::<Vec<_>>(), vec![ValueId(2)]);

    m.replace_all_uses(ValueId(2), ValueId(5));
    assert_eq!(m.values[10].op, Op::Host(HostOp::SlotDesc { slot: ValueId(5), kind: DescKind::Buffer }));
    assert_eq!(m.verify(), Ok(()));

    let bad_lane = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: LaneOp::ReadFirst, args: Args::new(&[ValueId(2)]), gate: FetchGate::RUN })),
    ]);
    assert_eq!(bad_lane.verify(), Err(Invalid::Type(ValueId(3))));

    let bad_gate = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (
            Ty::U32,
            Op::Host(HostOp::LaneFetch {
                op: LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 0xf, bank_mask: 0xf, bound_ctrl: true, fetch_inactive: false },
                args: Args::new(&[ValueId(2), ValueId(2)]),
                gate: FetchGate::exec(ValueId(2)),
            }),
        ),
    ]);
    assert_eq!(bad_gate.verify(), Err(Invalid::Type(ValueId(2))));

    let bad_word = minimal_cs(vec![(Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 0, word: RECORD_WORDS_READ }))]);
    assert_eq!(bad_word.verify(), Err(Invalid::Type(ValueId(2))));

    let bad_slot = minimal_cs(vec![
        (Ty::F32, Op::Bits(0)),
        (Ty::Desc(DescKind::Buffer), Op::Host(HostOp::SlotDesc { slot: ValueId(2), kind: DescKind::Buffer })),
    ]);
    assert_eq!(bad_slot.verify(), Err(Invalid::Type(ValueId(2))));
}

/// A pixel `ds_swizzle_b32` needs quad mates exactly when it moves data between lanes of one quad, raw or sealed.
#[test]
fn pixel_quad_swizzles_use_quad_derivatives() {
    for (pattern, quad) in [
        (0x801b, true),
        (0x80b1, true),
        (0x041f, true),
        (0x80e4, false),
        (0x001f, false),
        (0x101f, false),
    ] {
        let (op, args) = (LaneOp::Swizzle(pattern), Args::new(&[ValueId(2)]));
        for op in [Op::Lane(op, args), Op::Host(HostOp::LaneFetch { op, args, gate: FetchGate::RUN })] {
            assert_eq!(op.uses_quad_derivatives(HwStage::Ps), quad, "Ps {op:?}");
            assert!(!op.uses_quad_derivatives(HwStage::Cs), "Cs {op:?}");
        }
    }
}

#[test]
fn lane_fetch_gate_orthogonality_use_visit_and_verify() {
    let dpp = |fetch_inactive| LaneOp::Dpp {
        ctrl: DppCtrl::RowMirror,
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: true,
        fetch_inactive,
    };
    let (dpp_active, dpp_inactive) = (dpp(false), dpp(true));
    let missing_exec = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Bits(0)),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: dpp_active, args: Args::new(&[ValueId(2), ValueId(3)]), gate: FetchGate::RUN })),
    ]);
    assert_eq!(missing_exec.verify(), Err(Invalid::Type(ValueId(4))));

    let valid_swizzle = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0), args: Args::new(&[ValueId(2)]), gate: FetchGate::launched(0) })),
    ]);
    assert_eq!(valid_swizzle.verify(), Ok(()));

    let unexpected_swizzle_exec = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: LaneOp::Swizzle(0), args: Args::new(&[ValueId(2)]), gate: FetchGate::exec(ValueId(0)) })),
    ]);
    assert_eq!(unexpected_swizzle_exec.verify(), Err(Invalid::Type(ValueId(3))));

    let unexpected_exec = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Bits(0)),
        (Ty::U32, Op::Host(HostOp::LaneFetch { op: dpp_inactive, args: Args::new(&[ValueId(2), ValueId(3)]), gate: FetchGate::exec(ValueId(0)) })),
    ]);
    assert_eq!(unexpected_exec.verify(), Err(Invalid::Type(ValueId(4))));

    let mut both = minimal_cs(vec![
        (Ty::U32, Op::Bits(1)),
        (Ty::U32, Op::Bits(0)),
        (Ty::Mask, Op::Bits(3)),
        (
            Ty::U32,
            Op::Host(HostOp::LaneFetch {
                op: dpp_active,
                args: Args::new(&[ValueId(2), ValueId(3)]),
                gate: FetchGate { exec: Some(ValueId(0)), unlaunched: UnlaunchedGate::Launched(7) },
            }),
        ),
    ]);
    assert_eq!(both.verify(), Ok(()));
    let mut visited = Vec::new();
    both.for_each_use_mut(|site, v| {
        if matches!(site, UseSite::Operand(ValueId(5), _)) {
            visited.push(*v);
        }
    });
    assert_eq!(visited, vec![ValueId(2), ValueId(3), ValueId(0)]);
    both.for_each_value_use_mut(ValueId(5), |site, v| {
        if site == UseSite::Operand(ValueId(5), 2) {
            *v = ValueId(4);
        }
    });
    assert_eq!(
        both.values[5].op,
        Op::Host(HostOp::LaneFetch {
            op: dpp_active,
            args: Args::new(&[ValueId(2), ValueId(3)]),
            gate: FetchGate { exec: Some(ValueId(4)), unlaunched: UnlaunchedGate::Launched(7) },
        })
    );
    assert_eq!(both.verify(), Ok(()));
    both.for_each_value_use_mut(ValueId(5), |site, v| {
        if site == UseSite::Operand(ValueId(5), 2) {
            *v = ValueId(2);
        }
    });
    assert_eq!(both.verify(), Err(Invalid::Type(ValueId(2))));
}

#[test]
fn verify_types_rejects_oob_value_ids_in_int_fp_and_mask_without_panicking() {
    let oob = ValueId(99);
    let bad_int = minimal_cs(vec![(Ty::U32, Op::Int(IntOp::Add, Args::new(&[oob, oob])))]);
    assert_eq!(bad_int.verify(), Err(Invalid::Value(oob)));

    let mode = FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: false,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: false,
    };
    let bad_fp = minimal_cs(vec![(Ty::F32, Op::Fp(FpOp::Add, Args::new(&[oob, oob]), mode))]);
    assert_eq!(bad_fp.verify(), Err(Invalid::Value(oob)));

    let bad_mask = minimal_cs(vec![(Ty::Mask, Op::Mask(MaskOp::Not, Args::new(&[oob])))]);
    assert_eq!(bad_mask.verify(), Err(Invalid::Value(oob)));
}

/// Every rule for the reads of the records interface broken once: names without a word, words that are the host's, wrong types.
#[test]
fn reads_of_records_are_checked() {
    use vesuvite_gpu_abi::push_plan::Kind;
    let verify = |ty: Ty, op: HostOp| {
        // Values 2 and 3: an address and an index.
        minimal_cs(vec![(Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap })), (Ty::U32, Op::Bits(7)), (ty, Op::Host(op))]).verify()
    };
    let plan = |kind, half| HostOp::PushWord { key: PushKey::Plan { slot: 1, entry: 2, kind, half } };
    let pick = |base, index, word| HostOp::HeapWord { base: ValueId(base), index: ValueId(index), word };
    let good = [
        (Ty::U32, HostOp::PushWord { key: PushKey::QuadMask }),
        (Ty::U32, HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 3 } }),
        (Ty::U32, plan(Kind::Slot, 0)),
        (Ty::U32, plan(Kind::Constant, 1)),
        (Ty::U32, HostOp::HostBlockAddress { field: HostField::FaultRingSize }),
        (Ty::U32, HostOp::TableWord { slot: 0, entry: u16::MAX, word: 5 }),
        (Ty::U32, pick(2, 3, 5)),
    ];
    for (ty, op) in good {
        assert_eq!(verify(ty, op), Ok(()), "{op:?}");
    }
    let bad = [
        (Ty::U32, plan(Kind::Check, 0)),
        (Ty::U32, plan(Kind::Slot, 1)),
        (Ty::U32, plan(Kind::Constant, 2)),
        (Ty::U64, plan(Kind::Constant, 0)),
        (Ty::U32, HostOp::HostBlockAddress { field: HostField::Zeros }),
        (Ty::U64, HostOp::HostBlockAddress { field: HostField::FaultRingSize }),
        (Ty::U32, HostOp::TableWord { slot: 0, entry: 1, word: 6 }),
        (Ty::F32, HostOp::TableWord { slot: 0, entry: 1, word: 4 }),
        (Ty::U32, pick(2, 3, 6)),
        (Ty::U64, pick(2, 3, 4)),
    ];
    for (ty, op) in bad {
        assert_eq!(verify(ty, op), Err(Invalid::Type(ValueId(4))), "{op:?}");
    }
    assert_eq!(verify(Ty::U32, pick(3, 3, 4)), Err(Invalid::Type(ValueId(3))));
    assert_eq!(verify(Ty::U32, pick(2, 2, 4)), Err(Invalid::Type(ValueId(2))));
}

/// The host writes the block by these places; none is named twice.
#[test]
fn fields_of_the_host_block_do_not_overlap() {
    use HostField::*;
    let mut words = std::collections::BTreeSet::new();
    for field in [Zeros, Sink, ViewHeap, RtCounts, FaultRing, FaultRingSize, Positions] {
        let end = field.at() + field.ty().bits().unwrap() / 8;
        assert!((field.at()..end).step_by(4).all(|at| words.insert(at)) && end <= vesuvite_gpu_abi::interface::host_block::BYTES, "{field:?}");
    }
}
