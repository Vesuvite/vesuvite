use super::super::cfg::BlockId;
use super::super::contracts::{
    BarrierTrace, CertifiedRoute, CompilerProvenance, Convergence, Encoded, Remap, RouteRequest,
    SpirvEmitter, SpirvProfile, V2Error, WaveModel, WavePlan,
};
use super::super::ir::{
    Address, CmpOp, Input, IntOp, LaneOp, MemOp, MemSpace, Op, SysValue, Ty, ValueId, Width,
};
use super::fixtures::{
    FixtureEmitter, LOCAL_X, MAXIMAL, TYPES_END, args, barrier, branch_fixture, branch_plan, exec,
    halves, ids, inst, mem, options, pairs, plan, root_uav, simple, string_words, through_emit,
    value,
};

/// LanePairs store of the constant 0 to a shared place of a table's buffer, which its bound guards, then a workgroup barrier.
fn constant_pairs() -> WavePlan {
    let mut m = simple();
    let mut store = value(Ty::Effect, mem(MemOp::Store, 1, 2, 3, &[3], 0));
    if let Op::Mem(a) = &mut store.op {
        a.space = MemSpace::Global;
        a.descriptor = None;
        a.address = Address::Pointer {
            address: ValueId(2),
            offset: Some(ValueId(3)),
            constant: 0,
        };
    }
    store.guard = Some(exec());
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U64, Op::Bits(0x1000)),
        value(Ty::U32, Op::Bits(0)),
        store,
        value(Ty::Effect, barrier(4)),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5]));
    let req = RouteRequest { barriers: BarrierTrace(vec![ValueId(5)]), ..pairs() };
    plan(m, req).unwrap()
}

/// Two guarded per-half stores (labels 20..23) and a barrier, with bindings and claims to match.
fn constant_pairs_words(p: &WavePlan, high_pred: Option<u32>, barrier: bool) -> Encoded {
    use super::super::schedule::{Action, EffectBinding, EffectKind, GuardShape};
    let mut out = FixtureEmitter(|_| {}).encode(p).unwrap();
    let stores: Vec<_> = p.schedule().blocks[0]
        .steps
        .iter()
        .filter(|s| s.action == Action::Store)
        .copied()
        .collect();
    let preds = [10, high_pred.unwrap_or(11)];
    out.paired_effects = stores
        .iter()
        .zip([(preds[0], 12, 13), (preds[1], 14, 15)])
        .map(|(&step, (predicate, pointer, value))| EffectBinding {
            step,
            predicate,
            kind: EffectKind::Store,
            words: vec![(pointer, value)],
        })
        .collect();
    out.layout.blocks = vec![(BlockId(0), 4)];
    out.layout.guards = stores
        .iter()
        .zip([(4, 20, 21, preds[0]), (21, 22, 23, preds[1])])
        .map(|(&step, (header, body, merge, predicate))| GuardShape {
            step,
            header,
            body,
            merge,
            predicate,
        })
        .collect();
    let words = &mut out.words;
    words.truncate(TYPES_END);
    words.extend(inst(21, &[6, 32, 0]));
    words.extend(inst(20, &[9]));
    words.extend(inst(32, &[25, 12, 6]));
    for (predicate, pointer, data) in [(10, 12, 13), (11, 14, 15)] {
        words.extend(inst(41, &[9, predicate]));
        words.extend(inst(59, &[25, pointer, 12]));
        words.extend(inst(43, &[6, data, 0]));
    }
    words.extend(inst(43, &[6, 7, 2]));
    words.extend(inst(43, &[6, 5, 2]));
    words.extend(inst(43, &[6, 8, 0x108]));
    words.extend(inst(54, &[2, 1, 0, 3]));
    words.extend(inst(248, &[4]));
    for (pred, label, ptr, data) in [(Some(10), 20, 12, 13), (high_pred, 22, 14, 15)] {
        if let Some(cond) = pred {
            words.extend(inst(247, &[label + 1, 0]));
            words.extend(inst(250, &[cond, label, label + 1]));
            words.extend(inst(248, &[label]));
            words.extend(inst(62, &[ptr, data]));
            words.extend(inst(249, &[label + 1]));
            words.extend(inst(248, &[label + 1]));
        }
    }
    if barrier {
        words.extend(inst(224, &[7, 5, 8]));
    }
    words.extend(inst(253, &[]));
    words.extend(inst(56, &[]));
    out
}

#[test]
fn sealed_pairs_require_two_guarded_stores_and_one_encoded_barrier() {
    use super::super::schedule::{Action, Lanes};
    let p = constant_pairs();
    let effects: Vec<_> = p.schedule().blocks[0]
        .steps
        .iter()
        .filter(|s| s.action != Action::Compute)
        .map(|s| (s.action, s.lanes, s.guard, s.value))
        .collect();
    assert_eq!(effects.len(), 3);
    assert_eq!(
        [
            (effects[0].0, effects[0].1, effects[0].2),
            (effects[1].0, effects[1].1, effects[1].2),
            (effects[2].0, effects[2].1, effects[2].2),
        ],
        [
            (Action::Store, Lanes::Native, None),
            (Action::Store, Lanes::Native, None),
            (Action::Barrier, Lanes::Workgroup, None),
        ]
    );
    assert_ne!(effects[0].3, effects[1].3, "each half owns a distinct store ValueId");
    let fixture = |high: Option<u32>, barrier: bool| constant_pairs_words(&p, high, barrier);
    let valid = fixture(Some(11), true);
    p.check_emission(&valid).unwrap();
    let emitted = through_emit(&p, fixture(Some(11), true)).unwrap();
    assert_eq!(emitted.identity().compiler, CompilerProvenance::V2);
    let first = valid
        .words
        .iter()
        .position(|w| *w == (3 << 16) | 247)
        .unwrap();
    let high = first + 16;
    let ptr = high + 10;
    let data = ptr + 1;
    let mut copied = fixture(Some(16), true);
    copied.words.splice(high..high, inst(83, &[9, 16, 11]));
    p.check_emission(&copied).unwrap();
    let mut copied_store = fixture(Some(11), true);
    copied_store.words[ptr] = 16;
    copied_store.words[data] = 17;
    copied_store.paired_effects[1].words = vec![(16, 17)];
    let copies = [inst(83, &[25, 16, 14]), inst(83, &[6, 17, 15])].concat();
    copied_store.words.splice(high..high, copies);
    p.check_emission(&copied_store).unwrap();
    let constant = |id: u32| {
        valid
            .words
            .windows(4)
            .position(|w| w[..3] == [(4 << 16) | 43, 6, id])
            .unwrap()
            + 3
    };
    let mut literal = fixture(Some(11), true);
    literal.words[constant(15)] = 1;
    assert!(p.check_emission(&literal).is_err(), "constant leaf");
    let mut undefined = fixture(Some(28), true);
    undefined.paired_effects[1].predicate = 28;
    assert!(p.check_emission(&undefined).is_err());
    let mut alu_copy = fixture(Some(11), true);
    alu_copy.words[data] = 27;
    let alu = [inst(128, &[6, 26, 13, 15]), inst(83, &[6, 27, 26])].concat();
    alu_copy.words.splice(high..high, alu);
    alu_copy.paired_effects[1].words[0].1 = 27;
    assert!(p.check_emission(&alu_copy).is_err(), "ALU root is no constant");
    let mut label_copy = fixture(Some(11), true);
    label_copy.words.splice(high..high, inst(83, &[6, 22, 15]));
    assert!(p.check_emission(&label_copy).is_err(), "copy takes a later label's id");
    let mut wrong = fixture(Some(11), true);
    wrong.paired_effects[1].step.guard = Some(exec());
    assert!(p.check_emission(&wrong).is_err());
    let mut swapped = fixture(Some(11), true);
    swapped.paired_effects.swap(0, 1);
    assert!(p.check_emission(&swapped).is_err());
    let mut unclaimed = fixture(Some(11), true);
    unclaimed.layout.guards.pop();
    assert!(p.check_emission(&unclaimed).is_err());
    assert!(p.check_emission(&fixture(None, true)).is_err());
    let mut crossed = fixture(Some(11), true);
    crossed.words[high + 4] = 10;
    assert!(p.check_emission(&crossed).is_err(), "branch predicate is the claim's");
    assert!(p.check_emission(&fixture(Some(11), false)).is_err());
    let mut wrong_scope = fixture(Some(11), true);
    wrong_scope.words[constant(7)] = 3;
    assert!(p.check_emission(&wrong_scope).is_err());
    // Nothing follows the barrier, so it owes the stores nothing; `device_order` holds the barriers that do.
    let mut no_shared = fixture(Some(11), true);
    no_shared.words[constant(8)] = 0x848;
    assert!(p.check_emission(&no_shared).is_err(), "a guest barrier always orders LDS");
    let mut unguarded = fixture(Some(11), true);
    unguarded.words.drain(first + 12..high);
    unguarded.words.drain(first..first + 9);
    assert!(p.check_emission(&unguarded).is_err());
}

/// LanePairs store of `LocalId` at offset `LocalId`, optionally under the varying guard `LocalId < user`.
fn varying_pairs(guarded: bool) -> WavePlan {
    store_pairs(guarded, 3)
}

/// A paired store of lane data `3` at global pointer offset `offset`.
fn store_pairs(guarded: bool, offset: u32) -> WavePlan {
    let mut m = simple();
    let mut store = value(Ty::Effect, mem(MemOp::Store, 1, 2, offset, &[3], 0));
    if let Op::Mem(a) = &mut store.op {
        a.space = MemSpace::Global;
        a.descriptor = None;
        a.address = Address::Pointer {
            address: ValueId(2),
            offset: Some(ValueId(offset)),
            constant: 0,
        };
        if guarded {
            a.guard = Some(ValueId(5));
        }
    }
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U64, Op::Bits(0x1000)),
        value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
        value(Ty::U32, Op::Input(Input::UserSgpr(0))),
        value(
            Ty::BOOL,
            Op::Int(
                IntOp::Cmp {
                    op: CmpOp::Lt,
                    signed: false,
                },
                args(&[3, 4]),
            ),
        ),
        store,
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4, 5, 6]));
    plan(m, pairs()).unwrap()
}

/// Per-half data `30`/`31` stored through `12`/`14`; guarded halves branch on `40`/`41`, as every store into a buffer does on its bound.
fn varying_pairs_words(p: &WavePlan, guarded: bool) -> Encoded {
    use super::super::schedule::{Action, EffectBinding, EffectKind, GuardShape};
    let mut out = FixtureEmitter(|_| {}).encode(p).unwrap();
    let steps: Vec<_> = p.schedule().blocks[0]
        .steps
        .iter()
        .filter(|s| s.action == Action::Store)
        .copied()
        .collect();
    assert_eq!(steps.len(), 2, "paired store splits into two single-owner store steps");
    let preds = if guarded { [40, 41] } else { [0, 0] };
    out.paired_effects = steps
        .iter()
        .zip([(preds[0], 12, 30), (preds[1], 14, 31)])
        .map(|(&step, (predicate, pointer, value))| EffectBinding {
            step,
            predicate,
            kind: EffectKind::Store,
            words: vec![(pointer, value)],
        })
        .collect();
    out.layout.blocks = vec![(BlockId(0), 4)];
    if guarded {
        out.layout.guards = steps
            .iter()
            .zip([(4, 20, 21, 40), (21, 22, 23, 41)])
            .map(|(&step, (header, body, merge, predicate))| GuardShape {
                step,
                header,
                body,
                merge,
                predicate,
            })
            .collect();
    }
    let words = &mut out.words;
    words[3] = 64;
    words.truncate(TYPES_END);
    words.extend(inst(21, &[6, 32, 0]));
    words.extend(inst(20, &[9]));
    words.extend(inst(32, &[25, 12, 6]));
    words.extend(inst(59, &[25, 12, 12]));
    words.extend(inst(59, &[25, 14, 12]));
    words.extend(inst(43, &[6, 13, 0]));
    words.extend(inst(43, &[6, 15, 1]));
    words.extend(inst(54, &[2, 1, 0, 3]));
    words.extend(inst(248, &[4]));
    words.extend(inst(128, &[6, 30, 13, 13]));
    words.extend(inst(128, &[6, 31, 15, 13]));
    words.extend(inst(176, &[9, 40, 13, 15]));
    words.extend(inst(176, &[9, 41, 15, 13]));
    for (pred, label, ptr, data) in [(40, 20, 12, 30), (41, 22, 14, 31)] {
        if guarded {
            words.extend(inst(247, &[label + 1, 0]));
            words.extend(inst(250, &[pred, label, label + 1]));
            words.extend(inst(248, &[label]));
        }
        words.extend(inst(62, &[ptr, data]));
        if guarded {
            words.extend(inst(249, &[label + 1]));
            words.extend(inst(248, &[label + 1]));
        }
    }
    words.extend(inst(253, &[]));
    words.extend(inst(56, &[]));
    out
}

#[test]
fn paired_varying_leaves_are_anchored_per_half() {
    let stores = |out: &Encoded| {
        out.words
            .windows(3)
            .enumerate()
            .filter(|(_, w)| w[0] == (3 << 16) | 62)
            .map(|(i, _)| i)
            .collect::<Vec<_>>()
    };
    for guarded in [false, true] {
        let p = varying_pairs(guarded);
        let shared = &p.route().pairs.as_ref().unwrap().shared;
        assert!(!shared[3] && !shared[5] && shared[2] && shared[4]);
        p.check_emission(&varying_pairs_words(&p, true)).unwrap();
        through_emit(&p, varying_pairs_words(&p, true)).unwrap();
        let high = stores(&varying_pairs_words(&p, true))[1];
        for (offset, low_id, field) in [(1, 12, "address"), (2, 30, "data")] {
            let mut out = varying_pairs_words(&p, true);
            out.words[high + offset] = low_id;
            if offset == 1 {
                out.paired_effects[1].words[0].0 = low_id;
            } else {
                out.paired_effects[1].words[0].1 = low_id;
            }
            assert!(p.check_emission(&out).is_err(), "{field} leaf, guarded {guarded}");
        }
        let mut unbound = varying_pairs_words(&p, true);
        unbound.paired_effects.clear();
        assert!(p.check_emission(&unbound).is_err(), "every paired access binds");
    }
    let p = varying_pairs(true);
    let mut out = varying_pairs_words(&p, true);
    let at = out.words.windows(4).position(|w| w == [(4 << 16) | 250, 41, 22, 23]).unwrap();
    out.words[at + 1] = 40;
    out.layout.guards[1].predicate = 40;
    out.paired_effects[1].predicate = 40;
    assert!(p.check_emission(&out).is_err(), "varying predicate leaf");
    let mut ungated = varying_pairs_words(&p, false);
    ungated.paired_effects = varying_pairs_words(&p, true).paired_effects;
    assert!(p.check_emission(&ungated).is_err(), "a varying guard needs its diamond");
}

#[test]
fn paired_store_shares_its_address_root_when_only_the_data_varies() {
    let p = varying_pairs(false);
    let high = |out: &mut Encoded| {
        let at = out.words.windows(3).filter(|w| w[0] == (3 << 16) | 62).count();
        assert_eq!(at, 2);
        let i = out.words.windows(3).rposition(|w| w[0] == (3 << 16) | 62).unwrap();
        out.words[i + 1] = 12;
        out.paired_effects[1].words[0].0 = 12;
    };
    let mut out = varying_pairs_words(&p, true);
    high(&mut out);
    assert!(p.check_emission(&out).is_err(), "a lane-varying address keeps one root per half");
    let p = store_pairs(false, 4);
    let shared = &p.route().pairs.as_ref().unwrap().shared;
    assert!(shared[4] && !shared[3], "user-data address, lane data");
    let mut out = varying_pairs_words(&p, true);
    p.check_emission(&out).unwrap();
    high(&mut out);
    p.check_emission(&out).unwrap();
}

#[test]
fn split_exchange_admits_bounded_scratch_and_refuses_unemitted_sites() {
    use super::super::wave::build::{Build, caps, lds_store, options as wave_options};
    let split = || RouteRequest {
        model: WaveModel::SplitExchange,
        pin: Some(Width::W32),
        remap: Remap::SplitScratch { bytes: 0 },
        physical: Some([128, 1, 1]),
        ..halves()
    };
    let p = plan(simple(), split()).unwrap();
    assert!(p.route().exchange.as_ref().is_some_and(|x| x.sites.is_empty()));
    assert_eq!(p.execution().convergence, Convergence::Independent);
    assert!(p.execution().maximal, "F14 follows the profile, not the module's collectives");
    let mut out = FixtureEmitter(|_| {}).encode(&p).unwrap();
    out.wave = WaveModel::SplitExchange;
    out.words[LOCAL_X] = 128;
    out.reflection.workgroup_size = Some([128, 1, 1]);
    let mut unmarked = FixtureEmitter(|_| {}).encode(&p).unwrap();
    unmarked.wave = WaveModel::SplitExchange;
    unmarked.words[LOCAL_X] = 128;
    unmarked.reflection.workgroup_size = Some([128, 1, 1]);
    unmarked.words.drain(MAXIMAL..MAXIMAL + 3);
    assert!(p.check_emission(&unmarked).is_err(), "a maximal profile needs the F14 mode");
    through_emit(&p, out).unwrap();
    let bytes = RouteRequest {
        remap: Remap::SplitScratch { bytes: 8 },
        ..split()
    };
    assert!(plan(simple(), bytes).is_err(), "scratch must match the exchange plan");
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane.0])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane.0, two.0])));
    b.effect(0, |after| lds_store(after, slot, first));
    b.m.verify().unwrap();
    let o = wave_options(caps(Width::W32, false));
    let route = super::super::wave::select(&b.m, &o).unwrap();
    assert_eq!(route.model, WaveModel::SplitExchange);
    let p = WavePlan::seal(CertifiedRoute::certify(b.m, o, route.request()).unwrap());
    assert_eq!(p.execution().convergence, Convergence::Independent);
    assert!(!p.route().exchange.as_ref().unwrap().sites.is_empty());
    let Err(V2Error::Refused(r)) = p.check_emission(&FixtureEmitter(|out| out.wave = WaveModel::SplitExchange).encode(&p).unwrap())
    else {
        panic!("unemitted exchange sites must refuse");
    };
    assert_eq!(r.obligation, "emitted layout does not describe the certified schedule", "no declared exchange scratch");
}

#[test]
fn wave_level_effects_take_one_step_and_dead_ops_are_not_sensitive() {
    use super::super::schedule::{Action, Lanes};
    let mut m = simple();
    let mut load = mem(MemOp::Load, 1, 2, 3, &[], 0);
    if let Op::Mem(a) = &mut load {
        a.space = MemSpace::Scalar;
        a.result = Some(Ty::U32);
    }
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        root_uav(),
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Effect, load),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4]));
    let p = plan(m, pairs()).unwrap();
    let effects: Vec<_> = p.schedule().blocks[0]
        .steps
        .iter()
        .filter(|s| s.action != Action::Compute)
        .map(|s| (s.value, s.lanes))
        .collect();
    assert_eq!(effects, [(ValueId(4), Lanes::Native)]);
    let certified = |maximal: bool| {
        let mut b = super::super::wave::build::Build::cs(Width::W32, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane.0, two.0])));
        b.effect(0, |after| super::super::wave::build::lds_store(after, slot, lane));
        b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane.0])));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        let mut o = options();
        o.target.default_width = Width::W64;
        o.target.profile = SpirvProfile::new(maximal, false, true, false, false, false);
        let agnostic = RouteRequest {
            model: WaveModel::WidthIndependent,
            remap: Remap::Identity,
            physical: Some([64, 1, 1]),
            ..halves()
        };
        WavePlan::seal(CertifiedRoute::certify(b.m, o, agnostic).unwrap())
    };
    let ext = string_words("SPV_KHR_maximal_reconvergence");
    for maximal in [true, false] {
        let p = certified(maximal);
        assert_eq!(p.execution().effective, Width::W64);
        assert_eq!(
            p.execution().convergence,
            Convergence::Independent,
            "the dead readfirstlane is not sensitive"
        );
        assert_eq!(p.execution().maximal, maximal, "F14 follows the profile");
        let out = p.emit(&super::super::emit_spirv::Emitter).unwrap();
        let words = &out.view().words;
        let mode = words
            .windows(3)
            .any(|w| w[0] == (3 << 16) | 16 && w[2] == 6023);
        let declared = words.windows(ext.len()).any(|w| w == ext.as_slice());
        assert_eq!(
            (mode, declared),
            (maximal, maximal),
            "F14 mode and extension"
        );
    }
}

#[test]
fn f297_copy_ids_never_alias_any_definition() {
    let p = branch_plan();
    let with_import = || {
        let (mut out, ret) = branch_fixture(&p);
        let function = out.words.iter().position(|w| *w == (5 << 16) | 54).unwrap();
        let mut import = vec![10];
        import.extend(string_words("GLSL.std.450"));
        let import = inst(11, &import);
        let shift = import.len();
        out.words.splice(function..function, import);
        (out, ret + shift)
    };
    let (valid, ret) = with_import();
    p.check_emission(&valid).unwrap();
    let after_add = ret + 5;
    for op in [83, 400] {
        for (id, what) in [
            (4, "entry label"),
            (5, "later label"),
            (6, "registered type"),
            (10, "extended import"),
            (1, "entry function"),
            (8, "in-entry ALU result"),
            (7, "constant"),
            (3, "function type"),
        ] {
            let (mut out, _) = with_import();
            out.words.splice(after_add..after_add, inst(op, &[6, id, 8]));
            assert!(p.check_emission(&out).is_err(), "op {op} into {what}");
        }
    }
    let (mut late_label, _) = with_import();
    late_label.words.splice(after_add..after_add, inst(83, &[6, 11, 8]));
    for w in late_label.words.iter_mut().skip(after_add + 4) {
        if *w == 5 {
            *w = 11;
        }
    }
    late_label.layout.blocks[1].1 = 11;
    assert!(p.check_emission(&late_label).is_err(), "label after a same-id copy");
    for late in [inst(20, &[9]), inst(43, &[6, 9, 3]), inst(11, &[9, 0])] {
        let (mut out, _) = with_import();
        out.words.extend(late);
        assert!(p.check_emission(&out).is_err(), "declaration after a same-id copy");
    }
    let (mut untracked, _) = with_import();
    let at = untracked.words.len() - 2;
    untracked.words.splice(at..at, inst(400, &[6, 12, 9]));
    p.check_emission(&untracked).unwrap();
    untracked.words.splice(at + 4..at + 4, inst(83, &[6, 12, 9]));
    assert!(p.check_emission(&untracked).is_err(), "logical copy id reused");
}
