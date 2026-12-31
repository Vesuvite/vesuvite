use super::super::Tree;
use super::super::testkit::*;
use crate::ResourceType;
use crate::v2::cfg::Terminator;
use crate::v2::ir::*;

fn ballot(b: &mut Build, blk: usize, sgpr: u8) -> ValueId {
    let u = b.add(blk, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
    let z = b.bits(blk, Ty::U32, 0);
    let c = b.add(
        blk,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[u, z]),
        ),
    );
    b.add(blk, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])))
}

fn mask(b: &mut Build, blk: usize, op: MaskOp, args: &[ValueId]) -> ValueId {
    b.add(blk, Ty::Mask, Op::Mask(op, Args::new(args)))
}

/// `Select(LaneBit(x), y, n)` in `blk`.
fn select(b: &mut Build, blk: usize, x: ValueId, y: ValueId, n: ValueId) -> ValueId {
    let ty = b.m.values[y.index()].ty;
    let bit = b.add(blk, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    b.add(
        blk,
        ty,
        Op::Select {
            condition: bit,
            yes: y,
            no: n,
        },
    )
}

fn store(b: &mut Build, blk: usize, after: ValueId, data: ValueId, lanes: ValueId) -> ValueId {
    let st = MemAccess {
        data: Args::new(&[data]),
        ..access(MemOp::Store, MemSpace::Global, after, lanes)
    };
    b.add(blk, Ty::Effect, Op::Mem(Box::new(st)))
}

fn inputs(b: &mut Build) -> (ValueId, ValueId, ValueId) {
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(10)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(11)));
    (e0, y, n)
}

fn arms(b: &Build, s: ValueId) -> (ValueId, ValueId) {
    let Op::Select { yes, no, .. } = *b.op(s) else {
        panic!("{:?}", b.op(s))
    };
    (yes, no)
}

fn demand(b: &mut Build) -> bool {
    let tree = Tree::of(&b.m);
    super::run(&mut b.m, &tree)
}

#[test]
fn a_select_read_only_inside_its_lane_mask_takes_yes() {
    for guest in [Width::W32, Width::W64] {
        let mut b = Build::new(guest);
        let (e0, y, n) = inputs(&mut b);
        let m = ballot(&mut b, 0, 1);
        let s = select(&mut b, 0, m, y, n);
        store(&mut b, 0, e0, s, m);
        assert!(demand(&mut b), "{guest:?}");
        assert_eq!(arms(&b, s), (y, y), "{guest:?}");
    }
}

#[test]
fn a_negated_lane_bit_condition_takes_no() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let (f, t) = (b.bits(0, Ty::BOOL, 0), b.bits(0, Ty::BOOL, 1));
    let not = b.add(
        0,
        Ty::BOOL,
        Op::Select {
            condition: bit,
            yes: f,
            no: t,
        },
    );
    let s = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: not,
            yes: y,
            no: n,
        },
    );
    store(&mut b, 0, e0, s, m);
    assert!(demand(&mut b));
    assert_eq!(arms(&b, s), (n, n));
}

#[test]
fn a_reader_mask_inside_the_select_mask_collapses_by_implication() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let outer = ballot(&mut b, 0, 1);
    let inner_b = ballot(&mut b, 0, 2);
    let inner = mask(&mut b, 0, MaskOp::And, &[outer, inner_b]);
    let s = select(&mut b, 0, outer, y, n);
    store(&mut b, 0, e0, s, inner);
    assert!(demand(&mut b));
    assert_eq!(arms(&b, s), (y, y));
}

#[test]
fn a_reader_mask_disjoint_from_the_select_mask_takes_no() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let rest = mask(&mut b, 0, MaskOp::AndN2, &[EXEC, m]);
    let s = select(&mut b, 0, m, y, n);
    store(&mut b, 0, e0, s, rest);
    assert!(demand(&mut b));
    assert_eq!(arms(&b, s), (n, n));
}

/// `0: m; if c -> 1 else 2; 1: s1 = sel(m, y, n); 2: s2 = sel(m, y, n2); 3: p = phi(s1, s2); store p under m`.
fn diamond(b: &mut Build) -> (ValueId, ValueId, ValueId) {
    let (e0, y, n) = inputs(b);
    let n2 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(12)));
    let m = ballot(b, 0, 1);
    let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(3)));
    let (yes, no, join) = (b.block(), b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: c,
            yes: edge(yes),
            no: edge(no),
        },
    );
    let ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let s1 = select(b, yes, m, y, n);
    b.term(yes, Terminator::Jump(edge(join)));
    let en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    let s2 = select(b, no, m, y, n2);
    b.term(no, Terminator::Jump(edge(join)));
    let ej = b.add(
        join,
        Ty::Effect,
        Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]),
    );
    let p = b.add(
        join,
        Ty::U32,
        Op::Phi(vec![(from(yes, 0), s1), (from(no, 0), s2)]),
    );
    store(b, join, ej, p, m);
    (s1, s2, y)
}

#[test]
fn selects_feeding_a_phi_collapse_and_the_phi_folds_away() {
    let mut b = Build::new(Width::W64);
    let (s1, s2, y) = diamond(&mut b);
    assert!(demand(&mut b));
    assert_eq!((arms(&b, s1), arms(&b, s2)), ((y, y), (y, y)));
    let mut b = Build::new(Width::W64);
    diamond(&mut b);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 0);
    assert_eq!(
        b.m.values
            .iter()
            .filter(|v| v.ty == Ty::U32 && matches!(v.op, Op::Phi(_)))
            .count(),
        0
    );
    b.m.verify().expect("ir verify");
}

#[test]
fn a_select_read_by_a_cross_lane_op_stays() {
    let dpp = LaneOp::Dpp {
        ctrl: DppCtrl::RowShr(1),
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: false,
        fetch_inactive: true,
    };
    for op in [LaneOp::ReadFirst, dpp] {
        let mut b = Build::new(Width::W64);
        let (e0, y, n) = inputs(&mut b);
        let m = ballot(&mut b, 0, 1);
        let s = select(&mut b, 0, m, y, n);
        let args = if op == LaneOp::ReadFirst {
            Args::new(&[s])
        } else {
            Args::new(&[s, n])
        };
        let r = b.add(0, Ty::U32, Op::Lane(op, args));
        store(&mut b, 0, e0, r, m);
        assert!(!demand(&mut b), "{op:?}");
        assert_eq!(arms(&b, s), (y, n), "{op:?}");
    }
}

#[test]
fn a_select_read_by_a_derivative_sample_stays() {
    let mut b = Build::new(Width::W64);
    b.m.stage = crate::HwStage::Ps;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let m = ballot(&mut b, 0, 1);
    let (y, n) = (b.bits(0, Ty::F32, 0), b.bits(0, Ty::F32, 0x3f80_0000));
    let s = select(&mut b, 0, m, y, n);
    let shape = ImageShape {
        dim: ImageDim::D2,
        arrayed: false,
        msaa: false,
    };
    let image = b.add(
        0,
        Ty::Desc(DescKind::Image(shape)),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 0,
            kind: ResourceType::Srv,
        }),
    );
    let sampler = b.add(
        0,
        Ty::Desc(DescKind::Sampler),
        Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])),
    );
    let op = MemOp::Image(ImageOp::Sample {
        kind: SampleKind::Plain,
        lod: LodMode::Implicit,
        clamp: false,
    });
    let mut sample = access(op, MemSpace::Image, e0, m);
    sample.descriptor = Some(image);
    sample.sampler = Some(sampler);
    sample.result = Some(Ty::F32);
    sample.address = Address::Image {
        coords: vec![s, s],
        offset: None,
        bias: None,
        compare: None,
        lod: None,
        gradients: vec![],
    };
    b.add(0, Ty::Effect, Op::Mem(Box::new(sample)));
    assert!(!demand(&mut b));
    assert_eq!(arms(&b, s), (y, n));
}

#[test]
fn a_select_in_a_load_address_stays() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let s = select(&mut b, 0, m, y, n);
    let ptr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(2)));
    let mut load = access(MemOp::Load, MemSpace::Global, e0, m);
    load.result = Some(Ty::U32);
    load.address = Address::Pointer {
        address: ptr,
        offset: Some(s),
        constant: 0,
    };
    let l = b.add(0, Ty::Effect, Op::Mem(Box::new(load)));
    let got = b.add(0, Ty::U32, Op::Loaded(EffectId(l)));
    store(&mut b, 0, l, got, m);
    assert!(
        !demand(&mut b),
        "raw global pointer loads must keep address operands at Demand::Any"
    );
    assert_eq!(arms(&b, s), (y, n));
}

#[test]
fn buffer_offset_and_explicit_lod_image_addresses_narrow_while_implicit_lod_stays() {
    // Buffer Address::Offset with descriptor narrows to load lanes.
    {
        let mut b = Build::new(Width::W64);
        let (e0, y, n) = inputs(&mut b);
        let m = ballot(&mut b, 0, 1);
        let s = select(&mut b, 0, m, y, n);
        let d = b.add(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 0,
                kind: ResourceType::Srv,
            }),
        );
        let mut load = access(MemOp::Load, MemSpace::Buffer, e0, m);
        load.descriptor = Some(d);
        load.result = Some(Ty::U32);
        load.address = Address::Offset {
            index: None,
            offset: Some(s),
            soffset: None,
            constant: 0,
        };
        let l = b.add(0, Ty::Effect, Op::Mem(Box::new(load)));
        let got = b.add(0, Ty::U32, Op::Loaded(EffectId(l)));
        store(&mut b, 0, l, got, m);
        assert!(demand(&mut b));
        assert_eq!(arms(&b, s), (y, y));
    }
    // Explicit-LOD image ops narrow coords/lod, while Bias/Implicit stay Any.
    let cases = [
        (
            MemOp::Image(ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Lod,
                clamp: false,
            }),
            true,
        ),
        (
            MemOp::Image(ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Zero,
                clamp: false,
            }),
            true,
        ),
        (MemOp::Image(ImageOp::Load { mip: false }), true),
        (
            MemOp::Image(ImageOp::Gather4 {
                kind: SampleKind::Plain,
                lod: LodMode::Lod,
                clamp: false,
            }),
            true,
        ),
        (
            MemOp::Image(ImageOp::Sample {
                kind: SampleKind::Plain,
                lod: LodMode::Bias,
                clamp: false,
            }),
            false,
        ),
    ];
    for (op, should_narrow) in cases {
        let mut b = Build::new(Width::W64);
        b.m.stage = crate::HwStage::Ps;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let m = ballot(&mut b, 0, 1);
        let (y, n) = (b.bits(0, Ty::F32, 0), b.bits(0, Ty::F32, 0x3f80_0000));
        let s = select(&mut b, 0, m, y, n);
        let shape = ImageShape {
            dim: ImageDim::D2,
            arrayed: false,
            msaa: false,
        };
        let image = b.add(
            0,
            Ty::Desc(DescKind::Image(shape)),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 0,
                kind: ResourceType::Srv,
            }),
        );
        let sampler = b.add(
            0,
            Ty::Desc(DescKind::Sampler),
            Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])),
        );
        let mut sample = access(op, MemSpace::Image, e0, m);
        sample.descriptor = Some(image);
        if !matches!(op, MemOp::Image(ImageOp::Load { .. })) {
            sample.sampler = Some(sampler);
        }
        sample.result = Some(Ty::F32);
        sample.address = Address::Image {
            coords: vec![s, s],
            offset: None,
            bias: matches!(
                op,
                MemOp::Image(ImageOp::Sample {
                    lod: LodMode::Bias,
                    ..
                })
            )
            .then_some(s),
            compare: None,
            lod: matches!(
                op,
                MemOp::Image(
                    ImageOp::Sample {
                        lod: LodMode::Lod,
                        ..
                    } | ImageOp::Gather4 {
                        lod: LodMode::Lod,
                        ..
                    }
                )
            )
            .then_some(s),
            gradients: vec![],
        };
        b.add(0, Ty::Effect, Op::Mem(Box::new(sample)));
        assert_eq!(demand(&mut b), should_narrow, "{op:?}");
        assert_eq!(
            arms(&b, s),
            if should_narrow { (y, y) } else { (y, n) },
            "{op:?}"
        );
    }
}

#[test]
fn a_select_read_under_incomparable_masks_stays() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let other = ballot(&mut b, 0, 2);
    let s = select(&mut b, 0, m, y, n);
    let e1 = store(&mut b, 0, e0, s, m);
    store(&mut b, 0, e1, s, other);
    assert!(!demand(&mut b));
    assert_eq!(arms(&b, s), (y, n));
}

#[test]
fn a_reader_mask_placed_after_the_select_stays() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let other = ballot(&mut b, 0, 2);
    let s = select(&mut b, 0, m, y, n);
    let late = mask(&mut b, 0, MaskOp::And, &[m, other]);
    store(&mut b, 0, e0, s, late);
    assert!(
        !demand(&mut b),
        "the reader's mask does not dominate the select"
    );
    assert_eq!(arms(&b, s), (y, n));
}

/// `H: p = phi(y, s) stored under r; L: s = sel(m, y, n) -> H`, `r` a header mask phi or a preheader `m & x0`.
#[test]
fn a_back_edge_arm_collapses_only_under_a_loop_invariant_mask() {
    for invariant in [false, true] {
        let mut b = Build::new(Width::W64);
        let (e0, y, n) = inputs(&mut b);
        let m = ballot(&mut b, 0, 1);
        let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(3)));
        let x0 = ballot(&mut b, 0, 2);
        let r0 = mask(&mut b, 0, MaskOp::And, &[m, x0]);
        let (h, l, exit) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::Jump(edge(h)));
        let eh = b.add(h, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let r = if invariant {
            r0
        } else {
            b.add(h, Ty::Mask, Op::Phi(vec![(from(0, 0), r0)]))
        };
        let p = b.add(h, Ty::U32, Op::Phi(vec![(from(0, 0), y)]));
        let st = store(&mut b, h, eh, p, r);
        b.term(h, Terminator::Jump(edge(l)));
        let el = b.add(l, Ty::Effect, Op::Phi(vec![(from(h, 0), st)]));
        let xl = ballot(&mut b, l, 4);
        let rl = mask(&mut b, l, MaskOp::And, &[m, xl]);
        let s = select(&mut b, l, m, y, n);
        b.term(
            l,
            Terminator::If {
                condition: c,
                yes: edge(h),
                no: edge(exit),
            },
        );
        let mut back = vec![(eh, el), (p, s)];
        if !invariant {
            back.push((r, rl));
        }
        for (phi, arm) in back {
            if let Op::Phi(arms) = &mut b.m.values[phi.index()].op {
                arms.push((from(l, 0), arm));
            }
        }
        b.add(exit, Ty::Effect, Op::Phi(vec![(from(l, 1), el)]));
        assert_eq!(demand(&mut b), invariant);
        assert_eq!(arms(&b, s), if invariant { (y, y) } else { (y, n) });
    }
}

#[test]
fn demand_mask_reuses_scratch_after_early_exit_and_preserves_rule4_settled() {
    let mut b = Build::new(Width::W64);
    let (e0, y, n) = inputs(&mut b);
    let m = ballot(&mut b, 0, 1);
    let s_exec = select(&mut b, 0, m, y, n);
    let e1 = store(&mut b, 0, e0, s_exec, EXEC);
    let tree = Tree::of(&b.m);
    let mut state = super::SettleState::new();
    // Rule 4 settles `s_exec` (read under EXEC).
    assert!(!super::fold::elide_masked_selects_with_state(&mut b.m, &tree, &mut state));
    assert!(state.has_rule4_settled());
    // No narrower-than-EXEC store exists: demand_mask early-exits without touching scratch state.
    assert!(super::run_with_state(&mut b.m, &tree, &mut state).is_empty());
    assert!(state.has_rule4_settled());
    // Add a second select read strictly under `m`: scratch reuse narrows it while preserving `s_exec` settled.
    let s_narrow = select(&mut b, 0, m, y, n);
    store(&mut b, 0, e1, s_narrow, m);
    let d = super::run_with_state(&mut b.m, &tree, &mut state);
    assert!(!d.is_empty());
    assert_eq!(arms(&b, s_narrow), (y, y));
    assert_eq!(arms(&b, s_exec), (y, n));
    assert!(state.has_rule4_settled(), "non-mask demand_mask rewrite preserves unrelated rule4_settled");
    b.m.verify().expect("ir verify");
}

#[test]
fn monotone_loop_header_exec_collapses_backedge_select_and_blocks_post_exit_read() {
    for read_after_exit in [false, true] {
        let mut b = Build::new(Width::W64);
        let (e0, y, _n) = inputs(&mut b);
        let new_val = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(12)));
        let e_pre = ballot(&mut b, 0, 1);
        let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(3)));
        let (h, body, exit) = (b.block(), b.block(), b.block());
        let mut pre_to_h = edge(h);
        pre_to_h.exec = ExecMask(e_pre);
        b.term(0, Terminator::Jump(pre_to_h));
        let eff_h = b.add(h, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        // Data phi placed before header mask phi to exercise same-block phi dominance.
        let p = b.add(h, Ty::U32, Op::Phi(vec![(from(0, 0), y)]));
        let eh = b.add(h, Ty::Mask, Op::Phi(vec![(from(0, 0), e_pre)]));
        b.m.blocks[h].exec = ExecMask(eh);
        let inner_cond = ballot(&mut b, h, 4);
        let e_body = mask(&mut b, h, MaskOp::And, &[eh, inner_cond]);
        let st_h = store(&mut b, h, eff_h, p, e_body);
        let mut h_to_body = edge(body);
        h_to_body.exec = ExecMask(eh);
        b.term(h, Terminator::Jump(h_to_body));
        b.m.blocks[body].exec = ExecMask(eh);
        let eff_b = b.add(body, Ty::Effect, Op::Phi(vec![(from(h, 0), st_h)]));
        let s = select(&mut b, body, eh, new_val, p);
        let cont = ballot(&mut b, body, 5);
        let e_next = mask(&mut b, body, MaskOp::And, &[eh, cont]);
        let mut back_edge = edge(h);
        back_edge.exec = ExecMask(e_next);
        let mut exit_edge = edge(exit);
        exit_edge.exec = ExecMask(e_pre);
        b.term(
            body,
            Terminator::If {
                condition: c,
                yes: back_edge,
                no: exit_edge,
            },
        );
        for (phi, arm) in [(eff_h, eff_b), (p, s), (eh, e_next)] {
            if let Op::Phi(arms) = &mut b.m.values[phi.index()].op {
                arms.push((from(body, 0), arm));
            }
        }
        b.m.blocks[exit].exec = ExecMask(e_pre);
        let eff_exit = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eff_b)]));
        if read_after_exit {
            store(&mut b, exit, eff_exit, p, e_pre);
        }
        assert_eq!(demand(&mut b), !read_after_exit, "read_after_exit={read_after_exit}");
        assert_eq!(
            arms(&b, s),
            if read_after_exit { (new_val, p) } else { (new_val, new_val) },
            "read_after_exit={read_after_exit}"
        );
        b.m.verify().expect("ir verify");
    }
}

#[test]
fn and_ballot_narrows_select_even_without_mem_while_unmasked_ballot_stays() {
    let mut b = Build::new(Width::W64);
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(10)));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(11)));
    let m = ballot(&mut b, 0, 1);
    let z = b.bits(0, Ty::U32, 0);
    // Masked `And(m, Ballot(Cmp(s1, 0)))` feeding only `Any` / `Terminator::If` (no `Op::Mem`).
    let s1 = select(&mut b, 0, m, y, n);
    let c1 = b.add(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s1, z])),
    );
    let b1 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c1])));
    let masked = mask(&mut b, 0, MaskOp::And, &[m, b1]);
    let any1 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[masked])));
    // Nested `And(m, And(Ballot(c2), Ballot(c3)))`.
    let s2 = select(&mut b, 0, m, y, n);
    let c2 = b.add(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s2, z])),
    );
    let b2 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c2])));
    let b3 = ballot(&mut b, 0, 2);
    let inner = mask(&mut b, 0, MaskOp::And, &[b2, b3]);
    let nested = mask(&mut b, 0, MaskOp::And, &[m, inner]);
    let any2 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[nested])));
    // Unmasked `Ballot(Cmp(s3, 0))` feeding `Any` must stay `(y, n)`.
    let s3 = select(&mut b, 0, m, y, n);
    let c3 = b.add(
        0,
        Ty::BOOL,
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s3, z])),
    );
    let b_unmasked = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c3])));
    let any3 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[b_unmasked])));
    let f = b.bits(0, Ty::BOOL, 0);
    let cond12 = b.add(
        0,
        Ty::BOOL,
        Op::Select {
            condition: any1,
            yes: any2,
            no: f,
        },
    );
    let cond = b.add(
        0,
        Ty::BOOL,
        Op::Select {
            condition: cond12,
            yes: any3,
            no: f,
        },
    );
    let (t_blk, f_blk) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: cond,
            yes: edge(t_blk),
            no: edge(f_blk),
        },
    );
    assert!(demand(&mut b));
    assert_eq!(arms(&b, s1), (y, y));
    assert_eq!(arms(&b, s2), (y, y));
    assert_eq!(arms(&b, s3), (y, n));
    b.m.verify().expect("ir verify");
}

#[test]
fn outer_accumulator_select_under_exec_narrows_its_yes_arm_to_collapse_phantom_loop_phi() {
    let mut b = Build::new(Width::W64);
    let (e0, y, init_acc) = inputs(&mut b);
    let new_val = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(12)));
    let e_pre = ballot(&mut b, 0, 1);
    let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(3)));
    let (h, body, exit) = (b.block(), b.block(), b.block());
    let mut pre_to_h = edge(h);
    pre_to_h.exec = ExecMask(e_pre);
    b.term(0, Terminator::Jump(pre_to_h));
    let eff_h = b.add(h, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let eh = b.add(h, Ty::Mask, Op::Phi(vec![(from(0, 0), e_pre)]));
    let phantom = b.add(h, Ty::U32, Op::Phi(vec![(from(0, 0), y)]));
    let acc = b.add(h, Ty::U32, Op::Phi(vec![(from(0, 0), init_acc)]));
    b.m.blocks[h].exec = ExecMask(eh);
    let mut h_to_body = edge(body);
    h_to_body.exec = ExecMask(eh);
    b.term(h, Terminator::Jump(h_to_body));
    b.m.blocks[body].exec = ExecMask(eh);
    let eff_b = b.add(body, Ty::Effect, Op::Phi(vec![(from(h, 0), eff_h)]));
    // Inner select feeds phantom phi's backedge and the yes arm of real loop-out accumulator `s_acc`.
    let s_phantom = select(&mut b, body, eh, new_val, phantom);
    let sum = b.add(body, Ty::U32, Op::Int(IntOp::Add, Args::new(&[s_phantom, acc])));
    let s_acc = select(&mut b, body, eh, sum, acc);
    let cont = ballot(&mut b, body, 5);
    let e_next = mask(&mut b, body, MaskOp::And, &[eh, cont]);
    let mut back_edge = edge(h);
    back_edge.exec = ExecMask(e_next);
    let mut exit_edge = edge(exit);
    exit_edge.exec = ExecMask(EXEC);
    b.term(
        body,
        Terminator::If {
            condition: c,
            yes: back_edge,
            no: exit_edge,
        },
    );
    for (phi, arm) in [(eff_h, eff_b), (eh, e_next), (phantom, s_phantom), (acc, s_acc)] {
        if let Op::Phi(arms) = &mut b.m.values[phi.index()].op {
            arms.push((from(body, 0), arm));
        }
    }
    b.m.blocks[exit].exec = ExecMask(EXEC);
    let eff_exit = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eff_b)]));
    // Real accumulator is read after loop exit under EXEC (`EntryExec`).
    store(&mut b, exit, eff_exit, s_acc, EXEC);
    assert!(demand(&mut b));
    assert_eq!(arms(&b, s_phantom), (new_val, new_val), "inner phantom select collapses");
    assert_eq!(arms(&b, s_acc), (sum, acc), "real loop-out accumulator select must stay");
    b.m.verify().expect("ir verify");
}
