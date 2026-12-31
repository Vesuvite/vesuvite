use super::*;
use crate::v2::cfg::StructuredNode;
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::host::{ChunkGeometry, ScratchBounds};
use crate::v2::ir::{BARRIER_WORKGROUP_SEMANTICS, HostScope, ScratchLoadKind, SysValue, Width};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, cmp_lt, edge_id, lds_store, options};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn native_host(b: Build, physical: Option<[u32; 3]>) -> HostModule {
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical,
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

fn split_host(b: Build, wg: u32) -> HostModule {
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([wg, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: Some(ScratchBounds {
            geometry: ChunkGeometry::new(64, 32, wg).unwrap(),
            cap: 1024,
        }),
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

fn native_plan() -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap())
}

#[test]
fn lower_predicates_folds_algebraic_bool_identities_during_materialize() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let c_true = b.value(0, Ty::BOOL, Op::Bits(1));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_zero = b.value(0, Ty::Mask, Op::Bits(0));
    let m_full = b.value(0, Ty::Mask, Op::Bits(u64::from(u32::MAX)));

    let not_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[m1])));
    let not_not_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[not_m1])));
    let and_full_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_full, m1])));
    let and_zero_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_zero, m1])));
    let and_self = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m1])));
    let or_zero_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m_zero, m1])));
    let or_full_m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m_full, m1])));
    let andn2_zero = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m_zero])));
    let andn2_self = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m1])));
    let orn2_full = b.value(0, Ty::Mask, Op::Mask(MaskOp::OrN2, args(&[m1, m_full])));
    let orn2_self = b.value(0, Ty::Mask, Op::Mask(MaskOp::OrN2, args(&[m1, m1])));
    let xor_self = b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[m1, m1])));
    let xor_zero = b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[m_zero, m1])));
    let sel_true = b.value(0, Ty::Mask, Op::Select { condition: c_true, yes: m1, no: m2 });
    let sel_same = b.value(0, Ty::Mask, Op::Select { condition: p2, yes: m1, no: m1 });

    let masks_p1 = [not_not_m1, and_full_m1, and_self, or_zero_m1, andn2_zero, orn2_full, xor_zero, sel_true, sel_same];
    let masks_false = [and_zero_m1, andn2_self, xor_self];
    let masks_true = [or_full_m1, orn2_self];

    let mut mk_use = |m: ValueId| {
        let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m])));
        b.value(0, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 })
    };
    let uses_p1: Vec<_> = masks_p1.into_iter().map(&mut mk_use).collect();
    let uses_false: Vec<_> = masks_false.into_iter().map(&mut mk_use).collect();
    let uses_true: Vec<_> = masks_true.into_iter().map(&mut mk_use).collect();
    let acc = uses_p1
        .iter()
        .chain(&uses_false)
        .chain(&uses_true)
        .copied()
        .reduce(|a, x| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[a, x]))))
        .unwrap();
    b.effect(0, |a| lds_store(a, k4, acc));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let cond_of = |sel: ValueId| match host.module.values[sel.index()].op {
        Op::Select { condition, .. } => condition,
        _ => panic!("expected Select"),
    };
    for sel in uses_p1 {
        assert_eq!(cond_of(sel), p1);
    }
    for sel in uses_false {
        assert_eq!(host.module.values[cond_of(sel).index()].op, Op::Bits(0));
    }
    for sel in uses_true {
        assert_eq!(host.module.values[cond_of(sel).index()].op, Op::Bits(1));
    }
}

fn eval_bool(m: &Module, v: ValueId, p1: ValueId, p2: ValueId, a: bool, b: bool) -> bool {
    if v == p1 { return a; }
    if v == p2 { return b; }
    match &m.values[v.index()].op {
        Op::Bits(bits) => *bits != 0,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => !eval_bool(m, *lhs, p1, p2, a, b),
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }) => {
            eval_bool(m, *lhs, p1, p2, a, b) && eval_bool(m, *rhs, p1, p2, a, b)
        }
        Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(rhs) }) => {
            eval_bool(m, *lhs, p1, p2, a, b) || eval_bool(m, *rhs, p1, p2, a, b)
        }
        op => panic!("unexpected lowered bool op: {op:?}"),
    }
}

#[test]
fn lower_predicates_preserves_subgroup_any_truth_values() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m2])));
    let m_entry_bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), m1])));
    let word64 = b.value(0, Ty::U64, Op::Bits(0x5555));
    let m_word = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word64])));

    let any_bal = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: m1 }));
    let any_and = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: m_and }));
    let any_entry_bal = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: m_entry_bal }));
    let any_word = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: m_word }));

    let sels: Vec<_> = [any_bal, any_and, any_entry_bal, any_word]
        .into_iter()
        .map(|c| b.value(0, Ty::U32, Op::Select { condition: c, yes: lid, no: k4 }))
        .collect();
    let acc = sels
        .into_iter()
        .reduce(|a, x| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[a, x]))))
        .unwrap();
    b.effect(0, |a| lds_store(a, k4, acc));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = split_host(b, 64);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    for (vote, combines_ballots) in [(any_bal, false), (any_and, true), (any_entry_bal, false)] {
        let Op::Host(HostOp::SubgroupAnyBool { pred }) = host.module.values[vote.index()].op else {
            panic!("expected a vote on lane predicates for {vote:?}");
        };
        for (a, b) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(eval_bool(&host.module, pred, p1, p2, a, b), a && (!combines_ballots || b));
        }
    }
    assert_eq!(host.module.values[any_word.index()].op, Op::Host(HostOp::SubgroupAny { exec: m_word }));
}

#[test]
fn lower_predicates_collapses_compound_scratch_mask_words_on_split_exchange() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_andn2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m2])));
    let word64 = b.value(0, Ty::U64, Op::Bits(0x5555));
    let m_word = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word64])));

    let st_compound = b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 0,
        slot: 0,
        kind: ScratchStoreKind::MaskWords { mask: m_andn2 },
    }));
    let st_lane = b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 1,
        slot: 8,
        kind: ScratchStoreKind::MaskWords { mask: m1 },
    }));
    let st_word = b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 2,
        slot: 16,
        kind: ScratchStoreKind::MaskWords { mask: m_word },
    }));
    b.effect(0, |after| {
        Op::Host(HostOp::WorkgroupBarrier {
            after,
            slot: Some(st_compound),
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        })
    });
    let ld0 = b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 0,
        slot: st_compound,
        kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    let ld1 = b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 1,
        slot: st_lane,
        kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    let ld2 = b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 2,
        slot: st_word,
        kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    let sum01 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ld0, ld1])));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum01, ld2])));
    b.effect(0, |a| lds_store(a, k4, sum));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = split_host(b, 64);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let store_mask = |id: ValueId| match host.module.values[id.index()].op {
        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) => mask,
        ref op => panic!("expected ScratchStore(MaskWords), got {op:?}"),
    };
    let collapsed = store_mask(st_compound);
    assert_ne!(collapsed, m_andn2);
    let Op::Mask(MaskOp::Ballot, ref bargs) = host.module.values[collapsed.index()].op else {
        panic!("expected MaskOp::Ballot for collapsed compound MaskWords");
    };
    assert_eq!(bargs.as_slice().len(), 1);
    assert_eq!(host.module.values[bargs.as_slice()[0].index()].ty, Ty::BOOL);
    assert_eq!(store_mask(st_lane), m1);
    assert_eq!(store_mask(st_word), m_word);
}

#[test]
fn lower_predicates_skips_scratch_mask_words_when_mask_or_operands_kept() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let p3 = b.value(0, Ty::BOOL, cmp_lt(lid, k12));
    let p4 = b.value(0, Ty::BOOL, cmp_lt(lid, k16));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m3 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p3])));
    let m4 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p4])));

    let m_direct = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m2])));
    let m_both_kept = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m3])));
    let m_has_excl = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m3, m4])));
    let m_false = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m1])));

    let fl_direct = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m_direct])));
    let fl_m3 = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m3])));
    let fl_false = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m_false])));

    let mk_store = |b: &mut Build, site: u32, slot: u32, mask: ValueId| {
        b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
            site, slot, kind: ScratchStoreKind::MaskWords { mask },
        }))
    };
    let st_direct = mk_store(&mut b, 0, 0, m_direct);
    let st_both_kept = mk_store(&mut b, 1, 8, m_both_kept);
    let st_has_excl = mk_store(&mut b, 2, 16, m_has_excl);
    let st_false = mk_store(&mut b, 3, 24, m_false);
    b.effect(0, |after| Op::Host(HostOp::WorkgroupBarrier {
        after, slot: Some(st_direct), scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
    }));
    let mk_load = |b: &mut Build, site: u32, slot: ValueId| {
        b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad {
            site, slot, kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
        }))
    };
    let loads = [
        mk_load(&mut b, 0, st_direct),
        mk_load(&mut b, 1, st_both_kept),
        mk_load(&mut b, 2, st_has_excl),
        mk_load(&mut b, 3, st_false),
        fl_direct, fl_m3, fl_false,
    ];
    let sum = loads.into_iter().reduce(|a, x| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[a, x])))).unwrap();
    b.effect(0, |a| lds_store(a, k4, sum));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = split_host(b, 64);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let store_mask = |id: ValueId| match host.module.values[id.index()].op {
        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) => mask,
        ref op => panic!("expected ScratchStore(MaskWords), got {op:?}"),
    };
    assert_eq!(store_mask(st_direct), m_direct);
    assert_eq!(store_mask(st_both_kept), m_both_kept);
    let collapsed = store_mask(st_has_excl);
    assert_ne!(collapsed, m_has_excl);
    assert!(matches!(host.module.values[collapsed.index()].op, Op::Mask(MaskOp::Ballot, _)));
    assert_eq!(host.module.values[store_mask(st_false).index()].op, Op::Bits(0));
}

#[test]
fn lower_predicates_scratch_mask_words_collapses_exclusive_phi_and_guards_shared_ballot() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let p3 = b.value(0, Ty::BOOL, cmp_lt(lid, k12));
    let branch_cond = b.value(0, Ty::BOOL, cmp_lt(wgid, k4));
    let m_a = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m_b = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_shared = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p3])));
    let fl_a = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m_a])));
    let fl_b = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[m_b])));

    let then_blk = b.block();
    let else_blk = b.block();
    let merge = b.block();
    b.branch(0, branch_cond, then_blk, else_blk);

    b.effect_phi(then_blk);
    let m_then = b.value(then_blk, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_shared, m_a])));
    let st_then = b.value(then_blk, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 0, slot: 0, kind: ScratchStoreKind::MaskWords { mask: m_then },
    }));
    b.effect(then_blk, |after| Op::Host(HostOp::WorkgroupBarrier {
        after, slot: Some(st_then), scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
    }));
    let ld_then = b.value(then_blk, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 0, slot: st_then, kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    b.jump(then_blk, merge);

    b.effect_phi(else_blk);
    let m_else = b.value(else_blk, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_shared, m_b])));
    let st_else = b.value(else_blk, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 1, slot: 8, kind: ScratchStoreKind::MaskWords { mask: m_else },
    }));
    b.effect(else_blk, |after| Op::Host(HostOp::WorkgroupBarrier {
        after, slot: Some(st_else), scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
    }));
    let ld_else = b.value(else_blk, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 1, slot: st_else, kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    b.jump(else_blk, merge);

    b.effect_phi(merge);
    let ld_branch = b.phi(merge, Ty::U32);
    let m_phi = b.phi(merge, Ty::Mask);
    b.set_phi(ld_branch, vec![(edge_id(then_blk, 0), ld_then), (edge_id(else_blk, 0), ld_else)]);
    b.set_phi(m_phi, vec![(edge_id(then_blk, 0), m_a), (edge_id(else_blk, 0), m_b)]);
    let st_phi = b.value(merge, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 2, slot: 16, kind: ScratchStoreKind::MaskWords { mask: m_phi },
    }));
    b.effect(merge, |after| Op::Host(HostOp::WorkgroupBarrier {
        after, slot: Some(st_phi), scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
    }));
    let ld_phi = b.value(merge, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 2, slot: st_phi, kind: ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None },
    }));
    let sum = [fl_a, fl_b, ld_branch, ld_phi]
        .into_iter()
        .reduce(|a, x| b.value(merge, Ty::U32, Op::Int(IntOp::Add, args(&[a, x]))))
        .unwrap();
    b.effect(merge, |a| lds_store(a, k4, sum));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_blk))],
            no: vec![StructuredNode::Block(BlockId(else_blk))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = split_host(b, 64);
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let store_mask = |id: ValueId| match host.module.values[id.index()].op {
        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) => mask,
        ref op => panic!("expected ScratchStore(MaskWords), got {op:?}"),
    };
    assert_eq!(store_mask(st_then), m_then);
    assert_eq!(store_mask(st_else), m_else);
    let phi_collapsed = store_mask(st_phi);
    assert_ne!(phi_collapsed, m_phi);
    let Op::Mask(MaskOp::Ballot, ref bargs) = host.module.values[phi_collapsed.index()].op else {
        panic!("expected MaskOp::Ballot for exclusive Ty::Mask Phi");
    };
    let bool_phi = bargs.as_slice()[0];
    assert_eq!(host.module.values[bool_phi.index()].ty, Ty::BOOL);
    assert!(matches!(host.module.values[bool_phi.index()].op, Op::Phi(_)));
}

#[test]
fn lower_predicates_folds_complement_and_absorption_identities() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let m_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m2])));
    let m_and_rev = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m2, m1])));
    let m_or = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m1, m2])));
    let m_not1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[m1])));
    let m_not_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::Not, args(&[m_and])));

    let andn2_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m_and])));
    let andn2_and_rev = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m_and_rev])));
    let and_not_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m_not_and])));
    let not_and_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_not_and, m1])));
    let and_comp = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m_not1])));
    let and_comp_rev = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m_not1, m1])));
    let or_comp = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m1, m_not1])));
    let or_comp_rev = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m_not1, m1])));
    let and_absorb_or = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m_or])));
    let or_absorb_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m1, m_and])));
    let and_idem = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[m1, m_and])));
    let or_idem = b.value(0, Ty::Mask, Op::Mask(MaskOp::Or, args(&[m1, m_or])));
    let andn2_or = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[m1, m_or])));
    let orn2_and = b.value(0, Ty::Mask, Op::Mask(MaskOp::OrN2, args(&[m1, m_and])));
    let orn2_or = b.value(0, Ty::Mask, Op::Mask(MaskOp::OrN2, args(&[m1, m_or])));

    let mut mk_use = |m: ValueId| {
        let lb = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m])));
        b.value(0, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 })
    };
    let u_andn2_and = mk_use(andn2_and);
    let u_andn2_and_rev = mk_use(andn2_and_rev);
    let u_and_not_and = mk_use(and_not_and);
    let u_not_and_and = mk_use(not_and_and);
    let u_and_comp = mk_use(and_comp);
    let u_and_comp_rev = mk_use(and_comp_rev);
    let u_or_comp = mk_use(or_comp);
    let u_or_comp_rev = mk_use(or_comp_rev);
    let u_and_absorb_or = mk_use(and_absorb_or);
    let u_or_absorb_and = mk_use(or_absorb_and);
    let u_and_idem = mk_use(and_idem);
    let u_or_idem = mk_use(or_idem);
    let u_andn2_or = mk_use(andn2_or);
    let u_orn2_and = mk_use(orn2_and);
    let u_orn2_or = mk_use(orn2_or);

    let all_uses = [
        u_andn2_and, u_andn2_and_rev, u_and_not_and, u_not_and_and,
        u_and_comp, u_and_comp_rev, u_or_comp, u_or_comp_rev,
        u_and_absorb_or, u_or_absorb_and, u_and_idem, u_or_idem,
        u_andn2_or, u_orn2_and, u_orn2_or,
    ];
    let acc = all_uses
        .into_iter()
        .reduce(|a, x| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[a, x]))))
        .unwrap();
    b.effect(0, |a| lds_store(a, k4, acc));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();

    let cond_of = |sel: ValueId| match host.module.values[sel.index()].op {
        Op::Select { condition, .. } => condition,
        _ => panic!("expected Select"),
    };
    let is_not_of = |v: ValueId, target: ValueId| {
        matches!(host.module.values[v.index()].op, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) if lhs == target)
    };
    let assert_binary_with_not = |sel: ValueId, expect_op: BoolOp| {
        let c = cond_of(sel);
        for (a, b_val) in [(false, false), (false, true), (true, false), (true, true)] {
            let expected = if expect_op == BoolOp::And { a && !b_val } else { a || !b_val };
            assert_eq!(eval_bool(&host.module, c, p1, p2, a, b_val), expected);
        }
        let Op::Host(HostOp::BoolLogic { op, lhs, rhs: Some(rhs) }) = host.module.values[c.index()].op else {
            panic!("expected simplified binary BoolLogic, got {:?}", host.module.values[c.index()].op);
        };
        assert_eq!(op, expect_op);
        assert!((lhs == p1 && is_not_of(rhs, p2)) || (rhs == p1 && is_not_of(lhs, p2)));
    };

    for sel in [u_andn2_and, u_andn2_and_rev, u_and_not_and, u_not_and_and] {
        assert_binary_with_not(sel, BoolOp::And);
    }
    assert_binary_with_not(u_orn2_or, BoolOp::Or);

    for sel in [u_and_comp, u_and_comp_rev, u_andn2_or] {
        assert_eq!(host.module.values[cond_of(sel).index()].op, Op::Bits(0));
    }
    for sel in [u_or_comp, u_or_comp_rev, u_orn2_and] {
        assert_eq!(host.module.values[cond_of(sel).index()].op, Op::Bits(1));
    }
    assert_eq!(cond_of(u_and_absorb_or), p1);
    assert_eq!(cond_of(u_or_absorb_and), p1);
    assert_eq!(
        host.module.values[cond_of(u_and_idem).index()].op,
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p1, rhs: Some(p2) })
    );
    assert_eq!(
        host.module.values[cond_of(u_or_idem).index()].op,
        Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: p1, rhs: Some(p2) })
    );
}

#[test]
fn lower_predicates_handles_deep_mask_chain_without_stack_overflow() {
    let mut b = Build::cs(Width::W32, [33, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wgid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let branch_cond = b.value(0, Ty::BOOL, cmp_lt(wgid, k4));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));

    let then_blk = b.block();
    let else_blk = b.block();
    let merge = b.block();
    b.branch(0, branch_cond, then_blk, else_blk);

    b.effect_phi(then_blk);
    b.jump(then_blk, merge);

    b.effect_phi(else_blk);
    b.jump(else_blk, merge);

    b.effect_phi(merge);
    let m_phi = b.phi(merge, Ty::Mask);
    b.set_phi(m_phi, vec![(edge_id(then_blk, 0), m1), (edge_id(else_blk, 0), m2)]);

    let mut cur = m_phi;
    let mut zero_chain = m_phi;
    for i in 0..2000 {
        cur = match i % 3 {
            0 => b.value(merge, Ty::Mask, Op::Mask(MaskOp::And, args(&[cur, m2]))),
            1 => b.value(merge, Ty::Mask, Op::Mask(MaskOp::Not, args(&[cur]))),
            _ => b.value(merge, Ty::Mask, Op::Select { condition: p1, yes: cur, no: m1 }),
        };
        zero_chain = match i % 2 {
            0 => b.value(merge, Ty::Mask, Op::Mask(MaskOp::Or, args(&[zero_chain, m2]))),
            _ => b.value(merge, Ty::Mask, Op::Select { condition: p2, yes: zero_chain, no: m1 }),
        };
    }

    let lb = b.value(merge, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[cur])));
    let picked = b.value(merge, Ty::U32, Op::Select { condition: lb, yes: lid, no: k4 });
    b.effect(merge, |a| lds_store(a, k4, picked));
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(then_blk))],
            no: vec![StructuredNode::Block(BlockId(else_blk))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    assert!(materialize::mask_zero_on_absent(&b.m, zero_chain));
    assert!(!materialize::mask_zero_on_absent(&b.m, cur));

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([33, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();

    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();
    let Op::Select { condition, .. } = host.module.values[picked.index()].op else {
        panic!("expected Select");
    };
    assert_eq!(host.module.values[condition.index()].ty, Ty::BOOL);
    assert!(!matches!(
        host.module.values[condition.index()].op,
        Op::Mask(MaskOp::LaneBit, _) | Op::Host(HostOp::LaneBit { .. })
    ));
}

#[test]
fn conjoin_before_reuses_same_block_guard_for_consecutive_effects() {
    use crate::v2::ir::ExecMask;
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let p2 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p1])));
    let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p2])));
    let st0 = b.effect(0, |a| {
        let mut op = lds_store(a, k4, lid);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m1);
        }
        op
    });
    b.m.values[st0.index()].guard = Some(ExecMask(m2));
    let st1 = b.effect(0, |a| {
        let mut op = lds_store(a, k8, lid);
        if let Op::Mem(m) = &mut op {
            m.lanes = ExecMask(m1);
        }
        op
    });
    b.m.values[st1.index()].guard = Some(ExecMask(m2));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let old_values = b.m.values.len();
    let mut host = native_host(b, Some([32, 1, 1]));
    let plan = native_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, old_values);
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    verify_lowered_predicates(&host).unwrap();

    let Op::Mem(m_a) = &host.module.values[st0.index()].op else { panic!("expected Mem") };
    let Op::Mem(m_b) = &host.module.values[st1.index()].op else { panic!("expected Mem") };
    assert!(m_a.guard.is_some());
    assert_eq!(m_a.guard, m_b.guard, "consecutive effects with identical predicates must share one guard ValueId");
}
