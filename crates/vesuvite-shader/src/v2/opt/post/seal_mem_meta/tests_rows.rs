use super::tests::*;
use super::*;
use crate::v2::host::MemEmitPlan;
use crate::v2::ir::{Address, EffectId, MemFlags, Width};
use crate::v2::wave::build::*;
use ResourceType::{Cbv, Srv, Uav};

/// Constants from here on go by slot; nearer ones by address, which have no view to plan.
const FAR: i32 = 65_536;
const BUF: Ty = Ty::Desc(DescKind::Buffer);

fn seal_load(kind: ResourceType, flags: MemFlags, robust: bool) -> (HostModule, ValueId, ValueId, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let view = desc_table(&mut b, 0, BUF, 0, zero, kind, TableBounds::Header);
    let load = b.effect(0, |a| {
        let Op::Mem(mut m) = buf_load_ty(a, view, MemSpace::Scalar, Ty::V(Scalar::U32, 4), None, FAR + 4) else { unreachable!() };
        m.flags = flags;
        Op::Mem(m)
    });
    b.m.verify().unwrap();
    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, robust).unwrap();
    host.verify().unwrap();
    (host, load, view, lane)
}

#[test]
fn only_a_declared_constant_buffer_is_read_by_rows() {
    let guess = MemFlags { inferred_kind: true, ..MemFlags::default() };
    let cases = [
        (Cbv, MemFlags::default(), true, true, true),
        (Cbv, MemFlags::default(), false, false, true),
        (Cbv, guess, true, false, false),
        (Srv, MemFlags::default(), true, false, false),
        (Uav, MemFlags::default(), true, false, false),
    ];
    for (kind, flags, robust, rows, unshifted) in cases {
        let (host, load, view, _) = seal_load(kind, flags, robust);
        let ctx = format!("{kind:?} {flags:?} robust={robust}");
        assert_eq!(host.mem_meta.mem_plan[&load].rows, rows, "{ctx}");
        assert_eq!(host.mem_meta.desc_flags[view.index()].contains(DescFlags::SHIFT_ZERO), unshifted, "{ctx}");
    }
}

/// Two loads of one `vec4` fetch it whole; one dword nobody else reads beside is fetched alone.
#[test]
fn a_vec4_is_fetched_whole_once_two_of_its_dwords_are_used() {
    let rows = |second: i32| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let view = desc_table(&mut b, 0, BUF, 0, zero, Cbv, TableBounds::Header);
        let loads = [4, second].map(|at| b.effect(0, |a| buf_load_ty(a, view, MemSpace::Scalar, Ty::U32, None, at)));
        for l in loads {
            let v = b.value(0, Ty::U32, Op::Loaded(EffectId(l)));
            b.effect(0, |a| lds_store(a, zero, v));
        }
        b.m.lds_bytes = 16;
        b.m.verify().unwrap();
        let mut host = host_native(b);
        run_pass(&mut host, Some(Width::W32), None, true).unwrap();
        host.verify().unwrap();
        loads.map(|l| host.mem_meta.mem_plan[&l].rows)
    };
    assert_eq!(rows(12), [true, true]);
    assert_eq!(rows(16), [false, false], "the next vec4");
    assert_eq!(rows(4), [false, false], "the same dword twice");
}

#[test]
fn host_verify_rejects_a_vec4_plan_or_a_zero_shift_the_view_does_not_support() {
    let refused = |mut host: HostModule, edit: &dyn Fn(&mut HostModule), want: &str, what: &str| {
        edit(&mut host);
        let V2Error::Refused(r) = host.verify().expect_err(what) else { panic!("{what}") };
        assert_eq!(r.obligation, want, "{what}");
    };
    const PLAN: &str = "vec4 plan on a view that may start off 16 bytes";
    let guess = MemFlags { inferred_kind: true, ..MemFlags::default() };
    let rows = |plan: &mut MemEmitPlan| plan.rows = true;
    let wide = |plan: &mut MemEmitPlan| plan.wide_width = 4;
    for (kind, flags) in [(Srv, MemFlags::default()), (Uav, MemFlags::default()), (Cbv, guess)] {
        for edit in [&rows as &dyn Fn(&mut MemEmitPlan), &wide] {
            let (host, load, _, _) = seal_load(kind, flags, true);
            refused(host, &|h| edit(h.mem_meta.mem_plan.get_mut(&load).unwrap()), PLAN, "a load that may be shifted");
        }
    }
    let (host, _, view, _) = seal_load(Srv, MemFlags::default(), true);
    let flag = |h: &mut HostModule| h.mem_meta.desc_flags[view.index()].insert(DescFlags::SHIFT_ZERO);
    refused(host, &flag, "zero shift on a view that is not a constant buffer", "an SRV");

    let lowered = || {
        let (mut host, load, _, slot) = seal_load(Cbv, MemFlags::default(), true);
        let Op::Mem(a) = &mut host.module.values[load.index()].op else { unreachable!() };
        a.descriptor = None;
        a.address = Address::BufferSlot { slot, byte: slot };
        (host, slot)
    };
    refused(lowered().0, &|_| {}, PLAN, "a lowered slot no constant buffer reaches");
    let (mut host, slot) = lowered();
    host.mem_meta.desc_flags[slot.index()].insert(DescFlags::SHIFT_ZERO);
    host.verify().expect("the slot took the flag when its descriptor was dropped");
}
