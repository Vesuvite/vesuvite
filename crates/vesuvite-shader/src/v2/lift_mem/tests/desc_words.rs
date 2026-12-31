use super::*;
use crate::v2::cfg::test_regions::infer_test_regions;

/// Branch on `condition` so the comparison is observed; the branch rejoins an empty return block.
fn observe(m: &mut Module, condition: ValueId) {
    let edge = Edge {
        to: BlockId(1),
        exec: ExecMask(ValueId(0)),
    };
    m.blocks[0].terminator = Terminator::If {
        condition,
        yes: edge,
        no: edge,
    };
    m.blocks.push(Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return));
    m.regions = infer_test_regions(m).expect("structured descriptor observation");
}

/// A table V# fetch whose dword `index` feeds `op(word, k) == 0`, branched on when `observed`.
fn desc_data_observed(index: u8, op: IntOp, k: u64, observed: bool) -> Result<Skeleton, V2Error> {
    let mut m = one_block();
    let word = m.values.len() as u32;
    m.values.push(v(Ty::U32, Op::Extract { value: def(0), index }));
    m.values.push(v(Ty::U32, Op::Bits(k)));
    m.values.push(v(
        Ty::U32,
        Op::Int(op, Args::new(&[ValueId(word), ValueId(word + 1)])),
    ));
    let eq = IntOp::Cmp {
        op: CmpOp::Eq,
        signed: false,
    };
    m.values.push(v(Ty::BOOL, Op::Int(eq, Args::new(&[ValueId(word + 2), ValueId(3)]))));
    m.blocks[0]
        .instructions
        .extend((word..word + 4).map(ValueId));
    if observed {
        observe(&mut m, ValueId(word + 3));
    }
    let (s, _) = build(
        m,
        vec![site(
            &smem(2, 8, 0, 0x20, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        )],
    );
    lift(s)
}

fn desc_data(index: u8, op: IntOp, k: u64) -> Result<Skeleton, V2Error> {
    desc_data_observed(index, op, k, true)
}

fn desc_words(m: &Module) -> Vec<(DescKind, DescWord)> {
    (m.values.iter())
        .filter_map(|v| match v.op {
            Op::DescWord { desc, word } => match m.values[desc.index()].ty {
                Ty::Desc(k) => Some((k, word)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn buffer_records_and_address_words_read_as_data_become_desc_words() {
    for (index, op, k) in [
        (2, IntOp::Add, 1),
        (0, IntOp::And, 0xFFFF_FF00),
        (1, IntOp::And, 0xFFFF),
        (2, IntOp::Lshr, 4),
    ] {
        let s = desc_data(index, op, k).unwrap_or_else(|e| panic!("{index} {op:?}: {e:?}"));
        let words = desc_words(s.module());
        assert_eq!(
            words,
            [
                (DescKind::Buffer, DescWord::BufferAddress(0)),
                (DescKind::Buffer, DescWord::BufferAddress(1)),
                (DescKind::Buffer, DescWord::BufferRecords),
            ],
            "dwords 0-2 of a data-read V# query its host view; dword 3 stays opaque"
        );
    }
}

/// A table T# fetch read by a 2D `image_load` whose dword `index` also feeds `op(word, k) == 0`.
fn image_data(index: u8, op: IntOp, k: u64) -> Result<Skeleton, V2Error> {
    image_data_dim(1, index, op, k)
}

/// As `image_data` with MIMG dim `dim` (1 = 2D, 2 = 3D, 5 = 2D array).
fn image_data_dim(dim: u32, index: u8, op: IntOp, k: u64) -> Result<Skeleton, V2Error> {
    let coords = if dim == 1 { 2 } else { 3 };
    let mut m = one_block();
    let word = m.values.len() as u32;
    let eq = IntOp::Cmp {
        op: CmpOp::Eq,
        signed: false,
    };
    m.values.extend([
        v(Ty::U32, Op::Extract { value: def(0), index }),
        v(Ty::U32, Op::Bits(k)),
        v(Ty::U32, Op::Int(op, Args::new(&[ValueId(word), ValueId(word + 1)]))),
        v(Ty::BOOL, Op::Int(eq, Args::new(&[ValueId(word + 2), ValueId(3)]))),
        v(Ty::V(Scalar::U32, coords), Op::Bits(0)),
    ]);
    m.blocks[0].instructions.extend((word..word + 5).map(ValueId));
    observe(&mut m, ValueId(word + 3));
    let image_load = [0x3c << 26 | dim << 3 | 0xf << 8, 12 | 20 << 8 | (8 / 4) << 16];
    let sites = vec![
        site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(
            &image_load,
            &[(role::BASE, def(0)), (role::addr(0), ValueId(word + 4))],
            tail(0),
        ),
    ];
    let (s, _) = build(m, sites);
    lift(s)
}

#[test]
fn placed_view_puts_unsealed_site_slots_in_their_block() {
    let sites = vec![site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1))];
    let (s, ids) = build(one_block(), sites);
    let slot = s.site(ids[0]).expect("site").defs[0].value;
    let has = |m: &Module| m.blocks[0].instructions.contains(&slot);
    assert!(!has(s.module()), "an unsealed slot has no block; mask proofs would see no exec for it");
    let view = provenance::placed(&s);
    assert!(has(&view), "the view places the slot in its site's block, as seal does");
    assert_eq!(view.values.len(), s.module().values.len(), "the view keeps every value id");
}

#[test]
fn with_placed_presents_the_placed_view_and_restores_the_skeleton() {
    let sites = vec![site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1))];
    let (mut s, _) = build(one_block(), sites);
    let view = provenance::placed(&s);
    let before = s.module().blocks.clone();
    let seen = s.with_placed(|m| {
        assert_eq!(m.values.len(), view.values.len(), "the borrowed view keeps every value id");
        m.blocks.clone()
    });
    assert_eq!(seen, view.blocks, "with_placed places exactly what placed does");
    assert_ne!(seen, before, "the site's slot is placed only inside the view");
    assert_eq!(s.module().blocks, before, "the skeleton's blocks are restored");
}

#[test]
fn image_extent_and_level_words_read_as_data_become_desc_words() {
    for (index, op, k) in [
        (1, IntOp::Lshr, 30),
        (2, IntOp::And, 0x3FFF),
        (2, IntOp::And, 0x3FFF_C000),
        (3, IntOp::And, 0xF000),
        (3, IntOp::Lshr, 28),
        (4, IntOp::And, 0x1FFF_1FFF),
    ] {
        let s = image_data(index, op, k).unwrap_or_else(|e| panic!("{index} {op:?}: {e:?}"));
        let words: Vec<DescWord> = desc_words(s.module()).into_iter().map(|w| w.1).collect();
        assert_eq!(
            words,
            [1, 2, 3, 4].map(DescWord::Image),
            "T# dwords 1-4 query the bound view; 0 and 5-7 stay opaque"
        );
        assert!(
            desc_words(s.module()).iter().all(|w| matches!(w.0, DescKind::Image(_))),
            "the words query the image the fetch is sampled as"
        );
    }
}

#[test]
fn image_format_tiling_and_address_bits_refuse() {
    for (index, op, k) in [
        (0, IntOp::Add, 0),
        (1, IntOp::And, 0xFFFF),
        (2, IntOp::Lshr, 14),
        (3, IntOp::And, 0xFFF),
        (4, IntOp::And, 0x2000),
        (5, IntOp::Add, 0),
        (7, IntOp::Add, 0),
    ] {
        assert_eq!(
            obligation(image_data(index, op, k)),
            "descriptor words used as data",
            "{index} {op:?} {k:#x}"
        );
    }
}

#[test]
fn descriptor_words_used_as_data_refuse_unadmitted_bits() {
    for (index, op, k) in [
        (3, IntOp::Add, 0),
        (1, IntOp::Add, 1),
        (1, IntOp::And, 0x1_0000),
        (1, IntOp::Lshr, 16),
        (1, IntOp::Lshr, 31),
    ] {
        assert_eq!(
            obligation(desc_data(index, op, k)),
            "descriptor words used as data",
            "{index} {op:?} {k:#x}"
        );
    }
}

/// A table UAV T# fetch, then `image_atomic_<op>` (MIMG opcode `op`) with `dmask` on 2D coordinates and `data`.
fn image_atomic(op: u32, dmask: u32, data: Ty) -> Result<Skeleton, V2Error> {
    let mut m = one_block();
    let first = m.values.len() as u32;
    m.values.extend([v(Ty::V(Scalar::U32, 2), Op::Bits(0)), v(data, Op::Bits(7))]);
    m.blocks[0].instructions.extend([ValueId(first), ValueId(first + 1)]);
    let atomic = [0x3c << 26 | op << 18 | 1 << 3 | dmask << 8, 12 | 20 << 8 | (8 / 4) << 16];
    let sites = vec![
        site(&smem(3, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(
            &atomic,
            &[(role::BASE, def(0)), (role::addr(0), ValueId(first)), (role::DATA, ValueId(first + 1))],
            tail(0),
        ),
    ];
    let (s, _) = build(m, sites);
    lift(s)
}

#[test]
fn two_dword_image_atomics_are_64_bit() {
    let data_tys = |s: &Skeleton| -> Vec<Ty> {
        let m = s.module();
        let (_, a) = mems(m).into_iter().find(|(_, a)| matches!(a.op, MemOp::Atomic { .. })).unwrap();
        a.data.as_slice().iter().map(|d| m.values[d.index()].ty).collect()
    };
    let umax = image_atomic(0x17, 0x3, Ty::U64).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(data_tys(&umax), [Ty::U64], "dmask 0x3 umax is InterlockedMax on uint64");
    let narrow = image_atomic(0x17, 0x1, Ty::U32).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(data_tys(&narrow), [Ty::U32]);
    let cas = image_atomic(0x10, 0xf, Ty::V(Scalar::U64, 2)).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(data_tys(&cas), [Ty::U64, Ty::U64], "dmask 0xf cmpswap swaps a u64 pair");
    let cas32 = image_atomic(0x10, 0x3, Ty::V(Scalar::U32, 2)).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(data_tys(&cas32), [Ty::U32, Ty::U32]);
    let m = umax.seal().unwrap_or_else(|e| panic!("{e:?}"));
    assert!(m.values.iter().all(|v| !matches!(&v.op, Op::Mem(a) if a.result.is_some_and(|r| r != Ty::U64))));
}

#[test]
fn unobserved_descriptor_bits_do_not_refuse() {
    for (index, op, k) in [(3, IntOp::Add, 0), (1, IntOp::Lshr, 16)] {
        assert_eq!(
            obligation(desc_data_observed(index, op, k, true)),
            "descriptor words used as data"
        );
        assert!(
            desc_data_observed(index, op, k, false).is_ok(),
            "a dead SCC-style comparison observes no descriptor bit"
        );
    }
}

#[test]
fn depth_word_low_half_reads_as_data_only_where_pitch_is_free() {
    for dim in [2, 5] {
        let s = image_data_dim(dim, 4, IntOp::And, 0xFFFF).unwrap_or_else(|e| panic!("dim {dim}: {e:?}"));
        assert!(desc_words(s.module()).contains(&(
            match dim {
                2 => DescKind::Image(ImageShape { dim: ImageDim::D3, arrayed: false, msaa: false }),
                _ => DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: true, msaa: false }),
            },
            DescWord::Image(4)
        )));
    }
    assert_eq!(
        obligation(image_data_dim(1, 4, IntOp::And, 0xFFFF)),
        "descriptor words used as data",
        "bit 13 of a 2D T# dword 4 is Pitch[13]"
    );
    assert_eq!(
        obligation(image_data_dim(2, 4, IntOp::And, 0xE000_0000)),
        "descriptor words used as data",
        "reserved bits above the base array stay refused"
    );
}

/// b0: T# fetch, branch; b1: data; b2: `p = phi(b0: T# dword 7, b1: data or another dword 7)`, branch on `p == 0`.
fn mixed_word_phi(data: bool) -> Result<Skeleton, V2Error> {
    let mut values = Vec::new();
    base(&mut values);
    let first = values.len() as u32;
    let e = |from, successor| EdgeId {
        from: BlockId(from),
        successor,
    };
    let eq = IntOp::Cmp {
        op: CmpOp::Eq,
        signed: false,
    };
    let [cond, stale, other, p, test] = [0, 1, 2, 3, 4].map(|k| ValueId(first + k));
    values.extend([
        v(Ty::BOOL, Op::Input(Input::UserSgpr(5))),
        v(Ty::U32, Op::Extract { value: def(0), index: 7 }),
        if data { v(Ty::U32, Op::Bits(5)) } else { v(Ty::U32, Op::Extract { value: def(0), index: 6 }) },
        v(Ty::U32, Op::Phi(vec![(e(0, 0), stale), (e(1, 0), other)])),
        v(Ty::BOOL, Op::Int(eq, Args::new(&[p, ValueId(3)]))),
    ]);
    let edge = |to| Edge {
        to: BlockId(to),
        exec: ExecMask(ValueId(0)),
    };
    let mut b0: Vec<ValueId> = (0..first).map(ValueId).collect();
    b0.extend([cond, stale]);
    let blocks = vec![
        Block::new(ExecMask(ValueId(0)), b0, Terminator::If { condition: cond, yes: edge(2), no: edge(1) }),
        Block::new(ExecMask(ValueId(0)), vec![other], Terminator::Jump(edge(2))),
        Block::new(ExecMask(ValueId(0)), vec![p, test], Terminator::If { condition: test, yes: edge(3), no: edge(3) }),
        Block::new(ExecMask(ValueId(0)), Vec::new(), Terminator::Return),
    ];
    let sites = vec![site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1))];
    let mut m = module(blocks, values);
    m.regions = infer_test_regions(&m).expect("structured descriptor word phi");
    let (s, _) = build(m, sites);
    lift(s)
}

#[test]
fn stale_descriptor_word_arm_of_a_mixed_data_phi_becomes_refused() {
    let s = mixed_word_phi(true).unwrap_or_else(|e| panic!("{e:?}"));
    let m = s.module();
    let arms = m.values.iter().find_map(|v| match &v.op {
        Op::Phi(arms) if v.ty == Ty::U32 => Some(arms.clone()),
        _ => None,
    });
    let arms = arms.expect("the data phi");
    assert_eq!(m.values[arms[0].1.index()].op, Op::Refused("descriptor words used as data"));
    assert_eq!(m.values[arms[1].1.index()].op, Op::Bits(5), "the data arm is kept");
    assert_eq!(
        obligation(mixed_word_phi(false)),
        "descriptor words used as data",
        "a phi of descriptor words only has no data arm to keep"
    );
}

/// b0: T# fetch; b1: `x = EXEC & Ballot(s5)`, `sel = Select(LaneBit(x), live, T# dword 7)` (a partial-EXEC overwrite
/// of a register holding a stale word), then `if Any(mask & Ballot(sel < 3))` with `mask` = `x` when `within`, else EXEC.
fn lane_merge(live: impl FnOnce(ValueId) -> Op, within: bool) -> Result<Skeleton, V2Error> {
    let mut values = Vec::new();
    base(&mut values);
    let b0: Vec<ValueId> = (0..values.len() as u32).map(ValueId).collect();
    let first = values.len() as u32;
    let [effect, c, bal, x, bit, stale, data, sel, k, lt, read, y, any, taken, store, end] =
        std::array::from_fn(|i| ValueId(first + i as u32));
    let lt_op = IntOp::Cmp { op: CmpOp::Lt, signed: false };
    let mask = |op: MaskOp, a: &[ValueId]| Op::Mask(op, Args::new(a));
    let e = |from, successor| EdgeId { from: BlockId(from), successor };
    values.extend([
        v(Ty::Effect, Op::Phi(vec![(e(0, 0), tail(0))])),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(5))),
        v(Ty::Mask, mask(MaskOp::Ballot, &[c])),
        v(Ty::Mask, mask(MaskOp::And, &[ValueId(0), bal])),
        v(Ty::BOOL, mask(MaskOp::LaneBit, &[x])),
        v(Ty::U32, Op::Extract { value: def(0), index: 7 }),
        v(Ty::U32, live(stale)),
        v(Ty::U32, Op::Select { condition: bit, yes: data, no: stale }),
        v(Ty::U32, Op::Bits(3)),
        v(Ty::BOOL, Op::Int(lt_op, Args::new(&[sel, k]))),
        v(Ty::Mask, mask(MaskOp::Ballot, &[lt])),
        v(Ty::Mask, mask(MaskOp::And, &[if within { x } else { ValueId(0) }, read])),
        v(Ty::BOOL, mask(MaskOp::Any, &[y])),
        v(Ty::Effect, Op::Phi(vec![(e(1, 0), effect)])),
        v(Ty::Effect, crate::v2::wave::build::lds_store(EffectId(taken), ValueId(3), k)),
        v(Ty::Effect, Op::Phi(vec![(e(1, 1), effect), (e(2, 0), store)])),
    ]);
    let edge = |to| Edge { to: BlockId(to), exec: ExecMask(ValueId(0)) };
    let blocks = vec![
        Block::new(ExecMask(ValueId(0)), b0, Terminator::Jump(edge(1))),
        Block::new(ExecMask(ValueId(0)), (first..taken.0).map(ValueId).collect(), Terminator::If { condition: any, yes: edge(2), no: edge(3) }),
        Block::new(ExecMask(ValueId(0)), vec![taken, store], Terminator::Jump(edge(3))),
        Block::new(ExecMask(ValueId(0)), vec![end], Terminator::Return),
    ];
    let sites = vec![site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1))];
    let mut m = module(blocks, values);
    m.lds_bytes = 4;
    m.regions = infer_test_regions(&m).expect("structured descriptor lane selection");
    let (s, _) = build(m, sites);
    lift(s)
}

fn optimized(s: Skeleton) -> Result<Module, V2Error> {
    let mut m = s.seal()?;
    super::super::super::opt::Optimize { optional: false }.run(&mut m)?;
    Ok(m)
}

fn refusals(m: &Module) -> usize {
    m.values.iter().filter(|v| matches!(v.op, Op::Refused(_))).count()
}

#[test]
fn stale_descriptor_word_arm_of_a_lane_select_is_discharged_inside_its_lanes() {
    let s = lane_merge(|_| Op::Input(Input::UserSgpr(9)), true).unwrap_or_else(|e| panic!("{e:?}"));
    let arms = s.module().values.iter().find_map(|v| match v.op {
        Op::Select { yes, no, .. } if v.ty == Ty::U32 => Some((yes, no)),
        _ => None,
    });
    let (yes, no) = arms.expect("the lane select");
    assert_eq!(s.module().values[no.index()].op, Op::Refused(provenance::WORDS_AS_DATA));
    assert_eq!(s.module().values[yes.index()].op, Op::Input(Input::UserSgpr(9)), "the live arm is kept");
    let m = optimized(s).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(refusals(&m), 0, "every reader runs inside x, where the select takes the live arm");
}

#[test]
fn stale_descriptor_word_arm_of_a_lane_select_read_outside_its_lanes_refuses() {
    let s = lane_merge(|_| Op::Input(Input::UserSgpr(9)), false).unwrap_or_else(|e| panic!("{e:?}"));
    match optimized(s) {
        Err(V2Error::Refused(r)) => assert_eq!(r.obligation, provenance::WORDS_AS_DATA),
        other => panic!("a lane outside x reads the descriptor word: {other:?}"),
    }
}

#[test]
fn lane_select_of_descriptor_words_only_refuses_at_lift() {
    let other = |_| Op::Extract { value: def(0), index: 6 };
    assert_eq!(obligation(lane_merge(other, true)), provenance::WORDS_AS_DATA, "no data arm to keep");
    let derived = |stale: ValueId| Op::Int(IntOp::Add, Args::new(&[stale, ValueId(11)]));
    assert_eq!(
        obligation(lane_merge(derived, true)),
        provenance::WORDS_AS_DATA,
        "an arm computed from descriptor words is a real read, not a stale copy"
    );
}

/// b0: T# fetch, V# fetch, branch on VCC; b1 (fallthrough): `s_buffer_load` into the T# registers; b2: image load from the merged registers.
#[test]
fn vccnz_dead_descriptor_fallthrough_stays_pending() {
    let mut values = Vec::new();
    base(&mut values);
    let first = values.len() as u32;
    let e = |from, successor| EdgeId {
        from: BlockId(from),
        successor,
    };
    values.extend([
        v(Ty::BOOL, Op::Bits(1)),
        v(Ty::Effect, Op::Phi(vec![(e(0, 1), tail(1))])),
        v(
            Ty::V(Scalar::U32, 8),
            Op::Phi(vec![(e(0, 0), def(0)), (e(1, 0), def(2))]),
        ),
        v(
            Ty::Effect,
            Op::Phi(vec![(e(0, 0), tail(1)), (e(1, 0), tail(2))]),
        ),
        v(Ty::V(Scalar::U32, 2), Op::Bits(0)),
    ]);
    let (cond, e1, merged, e2, coords) = (
        ValueId(first),
        ValueId(first + 1),
        ValueId(first + 2),
        ValueId(first + 3),
        ValueId(first + 4),
    );
    let edge = |to| Edge {
        to: BlockId(to),
        exec: ExecMask(ValueId(0)),
    };
    let mut b0: Vec<ValueId> = (0..first).map(ValueId).collect();
    b0.extend([cond, coords]);
    let blocks = vec![
        Block::new(
            ExecMask(ValueId(0)),
            b0,
            Terminator::If {
                condition: cond,
                yes: edge(2),
                no: edge(1),
            },
        ),
        Block::new(ExecMask(ValueId(0)), vec![e1], Terminator::Jump(edge(2))),
        Block::new(ExecMask(ValueId(0)), vec![merged, e2], Terminator::Return),
    ];
    let image_load = [0x3c << 26 | 1 << 3 | 0xf << 8, 12 | 20 << 8 | (8 / 4) << 16];
    let mut sites = vec![
        site(
            &smem(3, 8, 0, 0, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &smem(2, 16, 0, 0x20, NULL),
            &[(role::BASE, ValueId(4))],
            tail(0),
        ),
        site(&smem(11, 8, 16, 0, NULL), &[(role::BASE, def(1))], e1),
        site(
            &image_load,
            &[(role::BASE, merged), (role::addr(0), coords)],
            e2,
        ),
    ];
    sites[2].block = 1;
    sites[3].block = 2;
    let (s, _) = build(module(blocks, values), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let image = mems(m)
        .into_iter()
        .find(|(_, a)| a.op == MemOp::Image(ImageOp::Load { mip: false }))
        .unwrap()
        .1;
    let phi = image.descriptor.unwrap();
    let Op::DescriptorPhi(arms) = op(m, phi) else {
        panic!("{:?}", op(m, phi))
    };
    assert_eq!(s.queued_heads(BlockId(2)), [phi], "descriptor phi sits at the merge head");
    assert_eq!(arms.len(), 2);
    assert_eq!(arms[0].0, e(0, 0));
    assert_eq!(arms[1].0, e(1, 0));
    let DescriptorArm::Bound(t) = arms[0].1 else {
        panic!("{arms:?}")
    };
    let (p, ty) = desc_of(m, t);
    assert!(matches!(
        p,
        ResourceProvenance::Table {
            slot: 0,
            kind: ResourceType::Srv,
            ..
        }
    ));
    assert!(matches!(ty, Ty::Desc(DescKind::Image(s)) if s.dim == ImageDim::D2));
    assert_eq!(
        arms[1].1,
        DescriptorArm::Pending("descriptor from an unresolved uniform load")
    );
}

/// b0: two T# fetches; b1 (header): P = phi(b0: t0, b3: R) feeds an image load; b1 -> b2 | b3; b2 -> b3; b3: R = phi(b1: P, b2: t1) -> b1 | b4. P reaches itself through R.
#[test]
fn descriptor_cycle_stays_pending() {
    let mut values = Vec::new();
    base(&mut values);
    let first = values.len() as u32;
    let e = |from, successor| EdgeId {
        from: BlockId(from),
        successor,
    };
    let (cond, p, r, coords) = (
        ValueId(first),
        ValueId(first + 1),
        ValueId(first + 2),
        ValueId(first + 3),
    );
    let x8 = Ty::V(Scalar::U32, 8);
    values.extend([
        v(Ty::BOOL, Op::Bits(1)),
        v(x8, Op::Phi(vec![(e(0, 0), def(0)), (e(3, 0), r)])),
        v(x8, Op::Phi(vec![(e(1, 1), p), (e(2, 0), def(1))])),
        v(Ty::V(Scalar::U32, 2), Op::Bits(0)),
    ]);
    let edge = |to| Edge {
        to: BlockId(to),
        exec: ExecMask(ValueId(0)),
    };
    let mut b0: Vec<ValueId> = (0..first).map(ValueId).collect();
    b0.extend([cond, coords]);
    let block = |list, t| Block::new(ExecMask(ValueId(0)), list, t);
    let branch = |yes, no| Terminator::If {
        condition: cond,
        yes: edge(yes),
        no: edge(no),
    };
    let blocks = vec![
        block(b0, Terminator::Jump(edge(1))),
        block(vec![p], branch(2, 3)),
        block(vec![], Terminator::Jump(edge(3))),
        block(vec![r], branch(1, 4)),
        block(vec![], Terminator::Return),
    ];
    let image_load = [0x3c << 26 | 1 << 3 | 0xf << 8, 12 | 20 << 8 | (8 / 4) << 16];
    let mut sites = vec![
        site(
            &smem(3, 8, 0, 0, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &smem(3, 24, 0, 0, NULL),
            &[(role::BASE, ValueId(4))],
            tail(0),
        ),
        site(
            &image_load,
            &[(role::BASE, p), (role::addr(0), coords)],
            tail(1),
        ),
    ];
    sites[2].block = 1;
    let (s, _) = build(module(blocks, values), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let image = &mems(m)[0].1;
    let header = image.descriptor.unwrap();
    assert_eq!(s.queued_heads(BlockId(1)), [header]);
    let Op::DescriptorPhi(arms) = op(m, header) else {
        panic!("{:?}", op(m, header))
    };
    assert_eq!(arms[0].0, e(0, 0));
    assert!(matches!(arms[0].1, DescriptorArm::Bound(_)));
    assert_eq!(arms[1].0, e(3, 0));
    let DescriptorArm::Bound(inner) = arms[1].1 else {
        panic!("{arms:?}")
    };
    assert_eq!(s.queued_heads(BlockId(3)), [inner]);
    let Op::DescriptorPhi(inner_arms) = op(m, inner) else {
        panic!()
    };
    assert_eq!(
        inner_arms[0],
        (
            e(1, 1),
            DescriptorArm::Pending("descriptor varies around a cycle")
        )
    );
    assert_eq!(inner_arms[1].0, e(2, 0));
    assert!(matches!(inner_arms[1].1, DescriptorArm::Bound(_)));
}

