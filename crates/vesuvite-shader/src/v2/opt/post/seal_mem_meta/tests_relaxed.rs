use super::tests::*;
use super::*;
use crate::v2::contracts::WaveModel;
use crate::v2::host::RelaxedView;
use crate::v2::ir::{Address, MemFlags, Width};
use crate::v2::wave::build::*;
use MemSpace::{Buffer, Scalar as Smem};
use ResourceType::{Cbv, Srv, Uav};

/// Constants from here on go by slot; nearer ones by address, which have no view to plan.
const FAR: i32 = 65_536;
const BUF: Ty = Ty::Desc(DescKind::Buffer);

fn table(b: &mut Build, slot: u8, index: ValueId, kind: ResourceType) -> ValueId {
    desc_table(b, 0, BUF, slot, index, kind, TableBounds::Header)
}

/// Seals one load of `load`'s descriptor beside a store through `store`'s, both built from entry constants 0 to 3.
fn seal(
    space: MemSpace,
    flags: MemFlags,
    load: impl Fn(&mut Build, &[ValueId; 4]) -> ValueId,
    store: impl Fn(&mut Build, &[ValueId; 4]) -> Option<ValueId>,
) -> (HostModule, ValueId, Option<ValueId>) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k = [0, 1, 2, 3].map(|n| b.value(0, Ty::U32, Op::Bits(n)));
    let from = load(&mut b, &k);
    let to = store(&mut b, &k);
    let store = to.map(|to| b.effect(0, |a| buf_store(a, to, Buffer, Some(k[0]), k[1])));
    let load = b.effect(0, |a| {
        let Op::Mem(mut m) = buf_load_ty(a, from, space, Ty::U32, Some(k[0]), FAR) else { unreachable!() };
        m.flags = flags;
        Op::Mem(m)
    });
    b.m.verify().unwrap();
    let mut host = host_native(b);
    assert_eq!(host.model, WaveModel::Native(Width::W32));
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    (host, load, store)
}

fn relaxed(
    space: MemSpace,
    load: impl Fn(&mut Build, &[ValueId; 4]) -> ValueId,
    store: impl Fn(&mut Build, &[ValueId; 4]) -> Option<ValueId>,
) -> bool {
    let (host, load, _) = seal(space, MemFlags::default(), load, store);
    host.mem_meta.mem_plan[&load].relaxed_view.is_some()
}

#[test]
fn only_a_declared_constant_load_takes_a_relaxed_view() {
    let uav1 = |b: &mut Build, k: &[ValueId; 4]| Some(table(b, 0, k[1], Uav));
    for (space, kind, want) in [
        (Smem, Cbv, true),
        (Smem, Srv, false),
        (Smem, Uav, false),
        (Buffer, Cbv, true),
        (Buffer, Srv, false),
        (Buffer, Uav, false),
    ] {
        assert_eq!(relaxed(space, |b, k| table(b, 0, k[0], kind), uav1), want, "{space:?} load of a {kind:?}");
    }
    let default = MemFlags::default();
    for flags in [MemFlags { glc: true, ..default }, MemFlags { dlc: true, ..default }, MemFlags { inferred_kind: true, ..default }] {
        let (host, load, _) = seal(Smem, flags, |b, k| table(b, 0, k[0], Cbv), uav1);
        assert!(host.mem_meta.mem_plan[&load].relaxed_view.is_none(), "{flags:?}");
    }
}

#[test]
fn a_write_that_may_reach_the_loads_binding_keeps_its_view_coherent() {
    let cbv0 = |b: &mut Build, k: &[ValueId; 4]| table(b, 0, k[0], Cbv);
    assert!(!relaxed(Smem, cbv0, |b, k| Some(table(b, 0, k[0], Uav))), "the same table entry");
    assert!(relaxed(Smem, cbv0, |b, k| Some(table(b, 1, k[0], Uav))), "the same entry of another table");
    let dynamic = |b: &mut Build, _: &[ValueId; 4]| {
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        Some(table(b, 0, lane, Uav))
    };
    assert!(!relaxed(Smem, cbv0, dynamic), "an unknown entry of the same table");
    assert!(!relaxed(Smem, cbv0, |b, k| Some(desc_heap(b, 0, BUF, k[3], Uav))), "a heap entry");

    let joined = |other: usize| {
        move |b: &mut Build, k: &[ValueId; 4]| {
            let (yes, no) = (table(b, 0, k[0], Cbv), table(b, 0, k[other], Cbv));
            let condition = b.value(0, Ty::BOOL, Op::Bits(1));
            b.value(0, BUF, Op::Select { condition, yes, no })
        }
    };
    let uav2 = |b: &mut Build, k: &[ValueId; 4]| Some(table(b, 0, k[2], Uav));
    assert!(relaxed(Buffer, joined(1), uav2), "no arm is written");
    assert!(!relaxed(Buffer, joined(2), uav2), "one arm is written");
}

#[test]
fn a_module_that_writes_no_buffer_keeps_its_read_only_views() {
    let (host, load, _) = seal(Smem, MemFlags::default(), |b, k| table(b, 0, k[0], Cbv), |_, _| None);
    let plan = host.mem_meta.mem_plan[&load];
    assert!(plan.ssbo_ro && plan.relaxed_view.is_none());
}

#[test]
fn host_verify_rejects_a_relaxed_plan_the_access_does_not_support() {
    let uav1 = |b: &mut Build, k: &[ValueId; 4]| Some(table(b, 0, k[1], Uav));
    let refused = |mut host: HostModule, id: ValueId, edit: &dyn Fn(&mut MemAccess), what: &str| {
        host.mem_meta.mem_plan.get_mut(&id).unwrap().relaxed_view = Some(RelaxedView::Constant);
        if let Op::Mem(a) = &mut host.module.values[id.index()].op {
            edit(a);
        }
        let V2Error::Refused(r) = host.verify().expect_err(what) else { panic!("{what}") };
        assert_eq!(r.obligation, "relaxed view plan on an access that may see the module's writes", "{what}");
    };
    let of = |space, kind| seal(space, MemFlags::default(), move |b: &mut Build, k: &[ValueId; 4]| table(b, 0, k[0], kind), uav1);

    let (host, _, store) = of(Smem, Cbv);
    refused(host, store.unwrap(), &|_| {}, "a store");
    let (host, load, _) = of(Smem, Uav);
    refused(host, load, &|_| {}, "a UAV load");
    let (host, load, _) = of(Buffer, Srv);
    refused(host, load, &|_| {}, "a vector SRV load");
    let (host, load, _) = of(Smem, Srv);
    refused(host, load, &|_| {}, "a scalar SRV load");
    let (host, load, _) = of(Smem, Cbv);
    refused(host, load, &|a| a.flags.inferred_kind = true, "a load of an undeclared view");
    let (host, load, _) = of(Smem, Cbv);
    refused(host, load, &|a| a.flags.glc = true, "a GLC load");
    let slotted = |kind| {
        let lane = move |b: &mut Build, k: &[ValueId; 4]| {
            b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            table(b, 0, k[0], kind)
        };
        let (host, load, _) = seal(Smem, MemFlags::default(), lane, uav1);
        let at = |f: &dyn Fn(&Op) -> bool| ValueId(host.module.values.iter().position(|v| f(&v.op)).unwrap() as u32);
        let ids = (at(&|o| matches!(o, Op::Sys(SysValue::LocalId(0)))), at(&|o| *o == Op::Bits(0) ));
        (host, load, ids)
    };
    let lower = |a: &mut MemAccess, slot: ValueId| {
        a.descriptor = None;
        a.address = Address::BufferSlot { slot, byte: slot };
    };
    let (host, load, (lane, _)) = slotted(Uav);
    refused(host, load, &move |a| lower(a, lane), "a lowered slot no read-only descriptor reaches");

    let (mut host, load, (_, null)) = slotted(Cbv);
    assert!(host.mem_meta.mem_plan[&load].relaxed_view.is_some());
    if let Op::Mem(a) = &mut host.module.values[load.index()].op {
        lower(a, null);
    }
    host.verify().expect("the null slot a folded out-of-bounds select leaves holds no write");
}
