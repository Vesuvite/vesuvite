use super::*;
use crate::ResourceType;
use crate::v2::ir::{ImageDim, ImageShape, MemFlags, ResourceProvenance, TableBounds};

/// How a lane reaches its own element of the view.
#[derive(Clone, Copy, Debug)]
enum View {
    Byte,
    Typed,
    Image,
}

const VIEWS: [View; 3] = [View::Byte, View::Typed, View::Image];

/// Where the one descriptor `ValueId` both accesses use gets its run-time value.
#[derive(Clone, Copy, Debug)]
enum Source {
    Root,
    UserIndex,
    LaneIndex,
    FirstLaneIndex,
    VisitIndex,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    Straight,
    BeforeLoop,
    InLoop,
}

struct Case {
    m: Module,
    store: ValueId,
    load: ValueId,
}

fn descriptor(index: Option<ValueId>) -> Op {
    let resource = ResourceType::Uav;
    Op::Descriptor(match index {
        None => ResourceProvenance::Root { slot: 0, kind: resource },
        Some(index) => ResourceProvenance::Table { slot: 0, index, bounds: TableBounds::Header, kind: resource },
    })
}

/// A store and a load, each of the lane's own element of one view, in a straight line or in a barrier-free loop.
fn case(view: View, source: Source, place: Place) -> Case {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, two] = [0, 1, 2].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let (body, exit) = if place == Place::Straight { (0, None) } else { (b.block(), Some(b.block())) };
    let visit = exit.map(|_| {
        b.jump(0, body);
        b.effect_phi(body);
        b.phi(body, Ty::U32)
    });
    let at = if place == Place::InLoop { body } else { 0 };
    let kind = match view {
        View::Byte => DescKind::Buffer,
        View::Typed => DescKind::TypedBuffer,
        View::Image => DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }),
    };
    let index = match source {
        Source::Root => None,
        Source::UserIndex => Some(user),
        Source::LaneIndex => Some(lane),
        Source::FirstLaneIndex => Some(b.value(at, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])))),
        Source::VisitIndex => visit,
    };
    let desc = b.value(at, Ty::Desc(kind), descriptor(index));
    let mut access = |store: bool| {
        b.effect(body, |after| {
            let address = match view {
                View::Byte => Address::Offset { index: None, offset: Some(byte), soffset: None, constant: 0 },
                View::Typed => Address::Offset { index: Some(lane), offset: None, soffset: None, constant: 0 },
                View::Image => Address::Image {
                    coords: vec![lane, zero], offset: None, bias: None, compare: None, lod: None, gradients: vec![],
                },
            };
            let (space, op) = match (view, store) {
                (View::Image, true) => (MemSpace::Image, MemOp::Image(ImageOp::Store { mip: false })),
                (View::Image, false) => (MemSpace::Image, MemOp::Image(ImageOp::Load { mip: false })),
                (_, true) => (MemSpace::Buffer, MemOp::Store),
                (_, false) => (MemSpace::Buffer, MemOp::Load),
            };
            Op::Mem(Box::new(MemAccess {
                after, op, space, descriptor: Some(desc), sampler: None, address,
                data: if store { args(&[lane]) } else { args(&[]) },
                result: (!store).then_some(Ty::U32), format: None, dmask: 15, flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)), guard: None, view: None,
            }))
        })
    };
    let (store, load) = (access(true), access(false));
    let loaded = b.value(body, Ty::U32, Op::Loaded(EffectId(load)));
    b.effect(body, |after| lds_store(after, byte, loaded));
    if let (Some(visit), Some(exit)) = (visit, exit) {
        let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[visit, one])));
        let more = b.value(body, Ty::BOOL, cmp_lt(next, user));
        b.branch(body, more, body, exit);
        b.set_phi(visit, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
        b.effect_phi(exit);
    }
    b.close_effect_phis();
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    Case { m: b.m, store, load }
}

impl Case {
    /// Hazards among the two view accesses, and whether each is lane-private on every visit.
    fn decide(&self) -> (bool, bool, [bool; 2]) {
        let dep = Dependence::analyze(&self.m, Mode::Halves);
        let pairs = hazard_pairs_with(&self.m, &dep.observed, &dep.reach, Some(&dep.varying));
        let private = lane_private_across_visits(&self.m, &dep.observed, Some(&dep.varying));
        let (s, l) = (self.store, self.load);
        (pairs.contains(&(s, s)), pairs.contains(&(s, l)), [private[s.index()], private[l.index()]])
    }
}

#[test]
fn one_descriptor_keeps_own_elements_apart() {
    for view in VIEWS {
        for source in [Source::Root, Source::UserIndex] {
            // A root descriptor names a raw buffer only.
            if matches!((source, view), (Source::Root, View::Typed | View::Image)) {
                continue;
            }
            for place in [Place::Straight, Place::BeforeLoop, Place::InLoop] {
                let got = case(view, source, place).decide();
                assert_eq!(got, (false, false, [true; 2]), "{view:?} {source:?} {place:?}");
            }
        }
        let got = case(view, Source::FirstLaneIndex, Place::Straight).decide();
        assert_eq!(got, (false, false, [true; 2]), "{view:?}: one visit picks one descriptor for the wave");
        let got = case(view, Source::FirstLaneIndex, Place::BeforeLoop).decide();
        assert_eq!(got, (false, false, [true; 2]), "{view:?}: every visit uses the descriptor picked before the loop");
    }
}

#[test]
fn a_descriptor_that_differs_between_lanes_may_alias() {
    for view in VIEWS {
        let (own, cross, private) = case(view, Source::LaneIndex, Place::Straight).decide();
        assert!(cross, "{view:?}: lane 0 may write through one view what lane 1 reads through another");
        assert_eq!(private, [false; 2], "{view:?}");
        assert!(!own, "{view:?}: lanes of one device store have no order");
        for place in [Place::BeforeLoop, Place::InLoop] {
            let got = case(view, Source::LaneIndex, place).decide();
            assert_eq!(got, (true, true, [false; 2]), "{view:?} {place:?}");
        }
    }
}

#[test]
fn a_descriptor_picked_per_visit_may_alias_across_visits() {
    for view in VIEWS {
        for source in [Source::VisitIndex, Source::FirstLaneIndex] {
            let got = case(view, source, Place::InLoop).decide();
            assert_eq!(got, (true, true, [false; 2]), "{view:?} {source:?}");
        }
    }
}

#[test]
fn accesses_without_a_descriptor_need_none() {
    let c = case(View::Byte, Source::LaneIndex, Place::InLoop);
    let dep = Dependence::analyze(&c.m, Mode::Halves);
    let private = lane_private_across_visits(&c.m, &dep.observed, Some(&dep.varying));
    let lds = |v: &Value| matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Lds);
    let at = c.m.values.iter().position(lds).unwrap();
    assert!(private[at], "an LDS byte address names one memory on every visit");
}
