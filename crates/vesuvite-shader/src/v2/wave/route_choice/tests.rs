use super::*;
use crate::v2::certify::CertifiedRoute;
use crate::v2::contracts::{ComputeLimits, V2Options, WaveModel};
use crate::v2::wave::build::*;
use crate::v2::wave::{RoutePlan, select};

/// `outside` lane reads before and `inside` within a uniform loop (none when `None`), summed into a private LDS slot: one exchange each.
fn lane_reads(stage: HwStage, outside: u32, inside: Option<u32>) -> Module {
    let mut b = Build::new(stage, Width::W64, Some([64, 1, 1]));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let [zero, one, two] = [0, 1, 2].map(|c| b.value(0, Ty::U32, Op::Bits(c)));
    let int = |b: &mut Build, block: usize, op: IntOp, x: ValueId, y: ValueId| b.value(block, Ty::U32, Op::Int(op, args(&[x, y])));
    let slot = int(&mut b, 0, IntOp::Shl, lane, two);
    let read = |b: &mut Build, block: usize, sum: ValueId, k: u32| {
        let k = b.value(block, Ty::U32, Op::Bits(u64::from(k) + 7));
        let varying = int(b, block, IntOp::Mul, lane, k);
        let first = b.value(block, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[varying])));
        int(b, block, IntOp::Add, sum, first)
    };
    let mut sum = zero;
    for k in 0..outside {
        sum = read(&mut b, 0, sum, k);
    }
    b.m.lds_bytes = 256;
    let Some(inside) = inside else {
        b.effect(0, |after| lds_store(after, slot, sum));
        b.m.verify().unwrap();
        return b.m;
    };
    let (body, exit) = (b.block(), b.block());
    b.jump(0, body);
    b.effect_phi(body);
    let (count, carried) = (b.phi(body, Ty::U32), b.phi(body, Ty::U32));
    let mut total = carried;
    for k in 0..inside {
        total = read(&mut b, body, total, 100 + k);
    }
    let next = int(&mut b, body, IntOp::Add, count, one);
    let more = b.value(body, Ty::BOOL, cmp_lt(next, user));
    b.branch(body, more, body, exit);
    b.set_phi(count, vec![(edge_id(0, 0), zero), (edge_id(body, 0), next)]);
    b.set_phi(carried, vec![(edge_id(0, 0), sum), (edge_id(body, 0), total)]);
    b.effect_phi(exit);
    b.effect(exit, |after| lds_store(after, slot, total));
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

fn nv(maximal: bool) -> V2Options {
    V2Options { float: FloatContract::NvObservation, ..options(caps(Width::W32, maximal)) }
}

fn chosen(m: &Module, options: &V2Options) -> (RoutePlan, RouteChoice) {
    let route = select(m, options).unwrap();
    let choice = route.choice.expect("the split exchange planned");
    assert_eq!(choice.prefers_pairs(), route.model == WaveModel::LanePairs);
    assert_eq!(route.pairs.is_some(), route.model == WaveModel::LanePairs);
    assert_eq!(route.exchange.is_some(), route.model == WaveModel::SplitExchange);
    (route, choice)
}

#[test]
fn a_module_without_loops_changes_route_at_three_added_barriers() {
    for (reads, reason) in [(2, RouteReason::FewBarriers), (3, RouteReason::ManyBarriers)] {
        let (route, choice) = chosen(&lane_reads(HwStage::Cs, reads, None), &nv(true));
        assert_eq!(choice, RouteChoice { reason, added: AddedBarriers { total: reads, looped: None } });
        assert_eq!(route.refused_first, None);
    }
}

#[test]
fn a_module_with_loops_counts_only_the_barriers_its_loops_repeat() {
    for (outside, inside, reason) in [(6, 3, RouteReason::FewBarriers), (0, 4, RouteReason::LoopedBarriers)] {
        let (_, choice) = chosen(&lane_reads(HwStage::Cs, outside, Some(inside)), &nv(true));
        assert_eq!(choice, RouteChoice { reason, added: AddedBarriers { total: outside + inside, looped: Some(inside) } });
    }
}

#[test]
fn an_unmeasured_stage_or_contract_keeps_the_split_exchange() {
    let mut mesh = nv(true);
    mesh.target.pin32_stages |= 1 << HwStage::Ms as u32;
    mesh.target.compute = ComputeLimits::stage_limits(true, 32768, 1024, 1024, true, 16384, 128, 128);
    for (stage, options) in [(HwStage::Ms, mesh), (HwStage::Cs, options(caps(Width::W32, true)))] {
        let (route, choice) = chosen(&lane_reads(stage, 8, None), &options);
        assert_eq!((route.model, choice.reason), (WaveModel::SplitExchange, RouteReason::Unmeasured), "{stage:?}");
    }
}

#[test]
fn refused_lane_pairs_leave_the_split_exchange_and_its_reason() {
    let (route, choice) = chosen(&lane_reads(HwStage::Cs, 8, None), &nv(false));
    assert_eq!((route.model, choice.reason), (WaveModel::SplitExchange, RouteReason::PairsRefused));
    assert_eq!(route.refused_first.unwrap().obligation, "lane pairs require maximal reconvergence");
}

#[test]
fn certification_keeps_the_choice() {
    for (reads, model) in [(2, WaveModel::SplitExchange), (3, WaveModel::LanePairs)] {
        let m = lane_reads(HwStage::Cs, reads, None);
        let choice = select(&m, &nv(true)).unwrap().choice;
        let sealed = crate::v2::certify::WavePlan::seal(CertifiedRoute::certify_selected(m, nv(true)).unwrap());
        assert_eq!((sealed.route().model, sealed.route().choice), (model, choice));
    }
}
