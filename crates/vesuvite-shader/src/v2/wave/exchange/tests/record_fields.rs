use super::*;
use crate::v2::certify::{CertifiedRoute, WavePlan};
use crate::v2::contracts::{V2Options, WaveLowering};
use crate::v2::ir::{Address, CmpOp, DescKind, MemOp, ResourceProvenance, TableBounds};
use crate::v2::wave::lower::clone_module;

/// Stores to dwords 0 and 4 of record `lane + user`, then dword 4 again after a guest barrier.
fn record_stores() -> (Module, [ValueId; 3], ValueId) {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let x = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, user])));
    let [zero, stride, limit] = [0, 100, u64::from(u32::MAX) / 100].map(|c| b.value(0, Ty::U32, Op::Bits(c)));
    let offset = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[x, stride])));
    let guard = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: false }, args(&[x, limit])));
    let table = ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Uav };
    let desc = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(table));
    let store = |b: &mut Build, constant: i32| {
        b.effect(0, |after| {
            let Op::Mem(mut a) = buffer_load(after, desc, offset, ValueId(0), false) else { unreachable!() };
            (a.op, a.data, a.result, a.guard) = (MemOp::Store, args(&[lane]), None, Some(guard));
            a.address = Address::Offset { index: None, offset: Some(offset), soffset: None, constant };
            Op::Mem(a)
        })
    };
    let first = store(&mut b, 0);
    let second = store(&mut b, 4);
    let guest = b.effect(0, barrier);
    let again = store(&mut b, 4);
    b.m.verify().unwrap();
    (b.m, [first, second, again], guest)
}

fn under(float: FloatContract) -> V2Options {
    V2Options { float, ..options(caps(Width::W32, true)) }
}

fn fenced(plan: &ExchangePlan, v: ValueId) -> bool {
    plan.site(v).is_some_and(|s| s.exchange == Exchange::Fenced)
}

#[test]
fn only_nv_observation_drops_the_fence_between_fields() {
    let (m, [first, second, again], guest) = record_stores();
    for (float, between_fields) in [(FloatContract::Exact, true), (FloatContract::NvObservation, false)] {
        let route = select(&m, &under(float)).unwrap();
        assert_eq!(route.model, WaveModel::SplitExchange, "{float:?}");
        let plan = route.exchange.as_ref().unwrap();
        assert!(!fenced(plan, first), "{float:?}");
        assert_eq!(fenced(plan, second), between_fields, "{float:?}");
        assert!(fenced(plan, again), "{float:?}: the same field stays ordered");
        assert!(!route.barriers.elided.contains(&guest), "{float:?}: the guest barrier stays");
    }
}

/// Certifies under `NvObservation` whatever the caller asked for.
struct AlwaysNv;

impl WaveLowering for AlwaysNv {
    fn lower(&self, module: Module, _: V2Options) -> Result<CertifiedRoute, V2Error> {
        CertifiedRoute::certify_selected(module, under(FloatContract::NvObservation))
    }
}

#[test]
fn an_nv_route_without_the_fence_is_refused_as_exact() {
    let (m, [_, second, _], _) = record_stores();
    let m = on_records(m);
    let nv = WavePlan::lower(&AlwaysNv, clone_module(&m), under(FloatContract::NvObservation)).unwrap();
    assert!(!fenced(nv.route().exchange.as_ref().unwrap(), second));
    let Err(V2Error::Refused(r)) = WavePlan::lower(&AlwaysNv, clone_module(&m), under(FloatContract::Exact)) else {
        panic!("an Exact caller must not receive a route that dropped a fence");
    };
    assert_eq!(r.obligation, "changed target policy");

    // The route request names no fences, so certifying it re-plans them under the certifier's own contract.
    let request = select(&m, &under(FloatContract::NvObservation)).unwrap().request();
    let exact = WavePlan::seal(CertifiedRoute::certify(m, under(FloatContract::Exact), request).unwrap());
    assert!(fenced(exact.route().exchange.as_ref().unwrap(), second));
}
