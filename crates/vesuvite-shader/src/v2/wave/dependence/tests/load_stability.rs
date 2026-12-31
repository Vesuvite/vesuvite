use super::*;
use crate::v2::ir::Scalar;
use ResourceType::{Srv, Uav};

/// View kind, glc, dlc, a buffer write in the module; whether every lane reads the same word.
const LOADS: [(ResourceType, bool, bool, bool, bool); 6] = [
    (Srv, false, false, false, true),
    (Srv, false, false, true, true),
    (Uav, false, false, false, true),
    (Uav, false, false, true, false),
    (Srv, true, false, false, false),
    (Srv, false, true, false, false),
];

/// A load at an address equal in all lanes, beside a buffer write where the case has one.
fn begin(stage: HwStage, scalar: bool, (kind, glc, dlc, write, _): (ResourceType, bool, bool, bool, bool)) -> (Build, ValueId) {
    let mut b = Build::new(stage, Width::W64, compute(stage).then_some([128, 1, 1]));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let descriptor = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind }));
    // In a pixel wave the whole quads: the entry's lanes leave the helpers out.
    let lanes = if stage == HwStage::Ps && !scalar { b.value(0, Ty::Mask, Op::Mask(MaskOp::Wqm, args(&[ValueId(0)]))) } else { ValueId(0) };
    let load = b.effect(0, |after| {
        let mut op = buffer_load(after, descriptor, user, lanes, scalar);
        let Op::Mem(a) = &mut op else { unreachable!() };
        (a.flags.glc, a.flags.dlc) = (glc, dlc);
        op
    });
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
    if write {
        b.effect(0, |after| global_store(after, user, user));
    }
    (b, loaded)
}

/// The module with `data` stored, or exported by a pixel shader.
fn seen(mut b: Build, data: ValueId) -> Module {
    if b.m.stage == HwStage::Ps {
        b.effect(0, |after| export(after, data));
    } else {
        store_lane(&mut b, data);
    }
    b.m.verify().unwrap();
    b.m
}

fn loading(stage: HwStage, scalar: bool, case: (ResourceType, bool, bool, bool, bool)) -> (Module, ValueId) {
    let (b, loaded) = begin(stage, scalar, case);
    (seen(b, loaded), loaded)
}

/// The lane id read at a lane that is the loaded word's.
fn reading(case: (ResourceType, bool, bool, bool, bool)) -> (Module, ValueId) {
    let (mut b, loaded) = begin(HwStage::Cs, true, case);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let low = b.value(0, Ty::U32, Op::Bits(63));
    let at = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[loaded, low])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, at])));
    (seen(b, read), read)
}

#[test]
fn an_unstable_scalar_load_varies_in_the_lanes_of_a_wave() {
    for case in LOADS {
        let (m, loaded) = loading(HwStage::Cs, true, case);
        for mode in [Mode::Halves, Mode::Agnostic] {
            assert_eq!(!Dependence::analyze(&m, mode).varying[loaded.index()], case.4, "{case:?} {mode:?}");
        }
    }
}

#[test]
fn an_unstable_scalar_load_reaches_no_further_than_its_lane() {
    for case in LOADS {
        let (m, loaded) = loading(HwStage::Cs, true, case);
        let want = if case.4 { Reach::Uniform } else { Reach::Lane };
        for mode in [Mode::Halves, Mode::Agnostic] {
            assert_eq!(Dependence::analyze(&m, mode).reach[loaded.index()], want, "{case:?} {mode:?}");
        }
    }
}

#[test]
fn an_unstable_buffer_load_does_not_settle_a_graphics_half() {
    for case in LOADS {
        let (m, loaded) = loading(HwStage::Ps, false, case);
        assert_eq!(half_uniform(&m, loaded), case.4, "{case:?}");
        assert_eq!(half_classes(&m, loaded) == 1, case.4, "{case:?}: the lanes' classes");
    }
}

#[test]
fn a_lane_read_varies_where_its_lane_rests_on_an_unstable_load() {
    for case in LOADS {
        let (m, read) = reading(case);
        for mode in [Mode::Halves, Mode::Agnostic] {
            assert_eq!(!Dependence::analyze(&m, mode).varying[read.index()], case.4, "{case:?} {mode:?}");
        }
    }
}

#[test]
fn an_exchanged_lane_read_is_one_word_only_at_one_lane() {
    for case in LOADS {
        let (m, read) = reading(case);
        let dep = Dependence::analyze_with(&m, Mode::Halves, &FxSet::from_iter([read]));
        assert_eq!(dep.reach[read.index()], if case.4 { Reach::Uniform } else { Reach::Lane }, "{case:?}");
    }
}

#[test]
fn a_covered_pixel_read_at_the_first_lane_of_a_loaded_word_is_uniform_only_if_the_load_is_stable() {
    for case in LOADS {
        let (mut b, loaded) = begin(HwStage::Ps, true, case);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let exec = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
        let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![loaded, loaded]));
        let word = b.value(0, Ty::U64, Op::Bitcast(pair));
        let lanes = b.value(0, Ty::U64, Op::Int(IntOp::And, args(&[exec, word])));
        let at = ff1_lane(&mut b, 0, lanes);
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, at])));
        let m = seen(b, read);
        let pin = pinned_read(&m, read).expect("a first-lane index");
        assert!(covered_read(&m, read, pin), "{case:?}: the word lies within EXEC");
        let want = if case.4 { Reach::Uniform } else { Reach::Lane };
        assert_eq!(Dependence::analyze(&m, Mode::Halves).reach[read.index()], want, "{case:?}");
    }
}
