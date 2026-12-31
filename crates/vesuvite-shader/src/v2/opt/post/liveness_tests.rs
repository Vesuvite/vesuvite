use super::{HalfOrigin, HostModule, PostCtx, Roots, SliceOwner, Uniformity, dce};
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::wave::Wave;
use crate::v2::wave::build::*;

#[test]
fn a_live_high_twin_keeps_the_low_twin_and_its_inputs() {
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    b.m.lds_bytes = 128;
    let address = b.value(0, Ty::U32, Op::Bits(0));
    let low_input = b.value(0, Ty::U32, Op::Bits(1));
    let lo = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[address, low_input])));
    let hi = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[address, address])));
    let unused = b.value(0, Ty::U32, Op::Bits(9));
    b.effect(0, |after| lds_store(after, address, hi));

    let mut half_origin = vec![
        HalfOrigin {
            guest: None,
            owner: SliceOwner::Shared
        };
        b.m.values.len()
    ];
    half_origin[lo.index()].owner = SliceOwner::Slice(0);
    half_origin[hi.index()].owner = SliceOwner::Slice(1);
    let mut host = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::LanePairs,
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin: [(lo, hi)].into_iter().collect(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    host.verify().unwrap();

    let mut guest = Build::cs(Width::W32, [32, 1, 1]);
    guest.m.lds_bytes = 128;
    let lane = guest.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    guest.effect(0, |after| lds_store(after, lane, lane));
    let plan = WavePlan::seal(
        Wave.lower(guest.m, options(caps(Width::W32, true)))
            .unwrap(),
    );
    let uniformity = Uniformity {
        value: Vec::new(),
        block: Vec::new(),
    };
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &uniformity, 0);
    let remap = dce(&mut host, &ctx, Roots::Final).unwrap();

    let kept_lo = remap.kept(lo).expect("low twin survives the sweep");
    let kept_hi = remap.kept(hi).expect("high twin survives the sweep");
    assert_eq!(host.high_twin.get(&kept_lo), Some(&kept_hi));
    assert!(remap.kept(low_input).is_some());
    assert!(remap.kept(unused).is_none());
    host.verify().unwrap();
}
