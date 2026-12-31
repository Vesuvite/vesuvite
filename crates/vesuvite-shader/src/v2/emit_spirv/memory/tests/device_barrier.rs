use super::*;
use super::subword_ray_cube::lds_store;
use super::super::super::Emitter;
use super::super::super::types::{BARRIER_SEMANTICS, DEVICE_BARRIER_SEMANTICS, SCOPE_DEVICE, SCOPE_WORKGROUP, dec, op, storage};
use crate::ResourceType;
use vesuvite_gpu_abi::push_plan::CONSTANT_END;

/// The first byte of constants a shader reads through their slot, not by address.
const FAR: i32 = CONSTANT_END as i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Write {
    Buffer,
    Image,
    ImageAtomic,
}

const WRITES: [Write; 3] = [Write::Buffer, Write::Image, Write::ImageAtomic];

pub(super) fn guest_barrier(after: u32) -> Op {
    Op::Io(Box::new(IoAccess {
        after: EffectId(ValueId(after)),
        op: IoOp::Barrier { scope: BarrierScope::Workgroup },
        lanes: ExecMask(ValueId(0)),
        guard: None,
    }))
}

pub(super) fn table(slot: u8, index: u32, bounds: TableBounds, kind: ResourceType) -> Op {
    Op::Descriptor(ResourceProvenance::Table { slot, index: ValueId(index), bounds, kind })
}

pub(super) fn on(descriptor: u32, op: Op) -> Op {
    let Op::Mem(mut a) = op else { unreachable!() };
    a.descriptor = Some(ValueId(descriptor));
    Op::Mem(a)
}

/// Seals `values` with view tables in slots 0 and 1 and the guest barriers `values` holds.
pub(super) fn sealed(values: Vec<Value>, lds_bytes: u32) -> WavePlan {
    let barriers = (0..values.len() as u32)
        .map(ValueId)
        .filter(|v| matches!(&values[v.index()].op, Op::Io(io) if matches!(io.op, IoOp::Barrier { .. })))
        .collect();
    compute_with(values, |m, _, req| {
        m.lds_bytes = lds_bytes;
        m.interface.user_data = (0..2u8)
            .map(|slot| UserDataEntry { index: slot.into(), slot, root: crate::RootType::Table, dword: 0 })
            .collect();
        req.barriers = BarrierTrace(barriers);
    })
}

/// Two `write`s through UAV table entry 0 at `LocalId.x`, with a guest barrier between them when `barrier`.
fn uav_module(write: Write, barrier: bool) -> WavePlan {
    let view = match write {
        Write::Buffer => Ty::Desc(DescKind::Buffer),
        Write::Image | Write::ImageAtomic => Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })),
    };
    let store = |after: u32| match write {
        Write::Buffer => on(5, access(MemOp::Store, after, 3, &[3], None)),
        Write::Image => image_access(MemOp::Image(ImageOp::Store { mip: false }), after, 5, None, [3, 3], &[7], None),
        Write::ImageAtomic => {
            let atomic = MemOp::Atomic { op: AtomicOp::UMax, returns: false };
            let Op::Mem(mut a) = image_access(atomic, after, 5, None, [3, 3], &[3], None) else { unreachable!() };
            a.dmask = 1;
            Op::Mem(a)
        }
    };
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(view, table(0, 4, TableBounds::Header, ResourceType::Uav)),
        value(Ty::F32, Op::Bits(u64::from(0.5f32.to_bits()))),
        value(Ty::V(Scalar::F32, 4), Op::Compose(vec![ValueId(6); 4])),
        value(Ty::Effect, store(1)),
    ]);
    if barrier {
        values.push(value(Ty::Effect, guest_barrier(8)));
    }
    let last = values.len() as u32 - 1;
    values.push(value(Ty::Effect, store(last)));
    sealed(values, 0)
}

/// `[execution, memory, semantics]` of every `OpControlBarrier`.
pub(super) fn barriers(words: &[u32]) -> Vec<[u32; 3]> {
    let all = located(words);
    let constant = |id: u32| {
        all.iter()
            .find(|(_, o, a)| *o == op::CONSTANT && a.len() == 3 && a[1] == id)
            .map(|(.., a)| a[2])
            .expect("barrier operand constant")
    };
    all.iter().filter(|(_, o, _)| *o == op::CONTROL_BARRIER).map(|(.., a)| [constant(a[0]), constant(a[1]), constant(a[2])]).collect()
}

pub(super) fn targets_of(words: &[u32], decoration: u32) -> Vec<u32> {
    located(words).iter().filter(|(_, o, a)| *o == op::DECORATE && a[1] == decoration).map(|(.., a)| a[0]).collect()
}

/// The set-0 variable each store, image write or image atomic goes through.
pub(super) fn written_variables(words: &[u32]) -> Vec<u32> {
    let all = located(words);
    let base = |mut id: u32| loop {
        let (_, o, a) = all
            .iter()
            .find(|(_, o, a)| matches!(*o, op::VARIABLE | op::ACCESS_CHAIN | op::LOAD | op::IMAGE_TEXEL_POINTER) && a[1] == id)
            .expect("write through a known pointer");
        if *o == op::VARIABLE {
            return id;
        }
        id = a[2];
    };
    all.iter()
        .filter_map(|(_, o, a)| match *o {
            op::STORE | op::IMAGE_WRITE => Some(base(a[0])),
            op::ATOMIC_U_MAX => Some(base(a[2])),
            _ => None,
        })
        .collect()
}

#[test]
fn guest_barrier_orders_device_writes_and_marks_written_views() {
    for write in WRITES {
        let p = uav_module(write, true);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{write:?}: {e:?}"));
        let got = barriers(&out.words);
        assert!(!got.is_empty(), "{write:?}: the guest barrier is emitted");
        assert!(got.iter().all(|&b| b == [SCOPE_WORKGROUP, SCOPE_DEVICE, DEVICE_BARRIER_SEMANTICS]), "{write:?}: {got:x?}");
        // An atomic reads what the barrier shows it; a store only has to come after the one before.
        let mark = if write == Write::ImageAtomic { dec::COHERENT } else { dec::ALIASED };
        let (written, marked) = (written_variables(&out.words), targets_of(&out.words, mark));
        assert!(!written.is_empty(), "{write:?}: the writes reach a set-0 view");
        assert!(written.iter().all(|v| marked.contains(v)), "{write:?}: {written:?} not all in {marked:?}");
        checked_and_valid(&p, &out);
    }
}

#[test]
fn guest_barrier_of_an_lds_only_module_stays_workgroup_scoped() {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(2)),
        value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(4)]))),
        value(Ty::Effect, lds_store(1, 5, 3)),
        value(Ty::Effect, guest_barrier(6)),
        value(Ty::Effect, lds_store(7, 5, 4)),
    ]);
    let p = sealed(values, 256);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let got = barriers(&out.words);
    assert!(!got.is_empty(), "the guest barrier is emitted");
    assert!(got.iter().all(|&b| b == [SCOPE_WORKGROUP, SCOPE_WORKGROUP, BARRIER_SEMANTICS]), "{got:x?}");
    assert!(targets_of(&out.words, dec::COHERENT).is_empty());
    checked_and_valid(&p, &out);
}

#[test]
fn device_writes_without_a_barrier_take_no_coherent_view() {
    for write in WRITES {
        let p = uav_module(write, false);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{write:?}: {e:?}"));
        assert!(barriers(&out.words).is_empty(), "{write:?}");
        assert!(targets_of(&out.words, dec::COHERENT).is_empty(), "{write:?}");
        checked_and_valid(&p, &out);
    }
}

#[test]
fn certification_rejects_a_workgroup_only_guest_barrier_over_device_writes() {
    for write in WRITES {
        let p = uav_module(write, true);
        let tampered = |scope: bool, semantics: Option<u32>| {
            let mut out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{write:?}: {e:?}"));
            let all = located(&out.words);
            for (at, _, a) in all.iter().filter(|(_, o, _)| *o == op::CONTROL_BARRIER) {
                if scope {
                    out.words[at + 2] = a[0];
                }
                if let Some(sem) = semantics {
                    let (def, ..) = all.iter().find(|(_, o, c)| *o == op::CONSTANT && c[1] == a[2]).expect("semantics constant");
                    out.words[def + 3] = sem;
                }
            }
            (barriers(&out.words), p.check_emission(&out))
        };
        assert!(tampered(false, None).1.is_ok(), "{write:?}: the untouched module certifies");
        let (form, checked) = tampered(true, Some(BARRIER_SEMANTICS));
        assert!(form.iter().all(|&b| b == [SCOPE_WORKGROUP, SCOPE_WORKGROUP, BARRIER_SEMANTICS]), "{form:x?}");
        assert!(checked.is_err(), "{write:?}: the LDS-only form leaves the device write unordered");
        assert!(tampered(true, None).1.is_err(), "{write:?}: Workgroup memory scope");
        assert!(tampered(false, Some(0x848)).1.is_err(), "{write:?}: a guest barrier also orders LDS");
    }
}

/// The set-0 buffer variable each `OpLoad` reads through, in emission order.
fn loaded_variables(words: &[u32]) -> Vec<u32> {
    let all = located(words);
    let def = |id: u32| all.iter().find(|(_, o, a)| matches!(*o, op::VARIABLE | op::ACCESS_CHAIN) && a[1] == id);
    let base = |pointer: u32| match def(pointer)? {
        (_, op::ACCESS_CHAIN, chain) => match def(chain[2])? {
            (_, op::VARIABLE, var) if var[2] == storage::STORAGE_BUFFER => Some(var[1]),
            _ => None,
        },
        _ => None,
    };
    all.iter().filter(|(_, o, _)| *o == op::LOAD).filter_map(|(.., a)| base(a[2])).collect()
}

/// A `space` load at byte `constant` of a `kind` view and one of the UAV at entry 0, after a store to that UAV and a guest barrier.
fn barrier_loads(space: MemSpace, kind: ResourceType, entry: u32, constant: i32, ty: Ty, robust: bool) -> WavePlan {
    let buffer = Ty::Desc(DescKind::Buffer);
    let mut read = on(7, access_at(MemOp::Load, 9, 4, constant, &[], Some(ty)));
    if let Op::Mem(a) = &mut read {
        a.space = space;
    }
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::U32, Op::Bits(1)),
        value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
        value(buffer, table(0, 4 + entry, TableBounds::Header, kind)),
        value(Ty::Effect, on(6, access(MemOp::Store, 1, 3, &[3], None))),
        value(Ty::Effect, guest_barrier(8)),
        value(Ty::Effect, read),
        value(ty, Op::Loaded(EffectId(ValueId(10)))),
        value(Ty::Effect, on(6, access(MemOp::Load, 10, 4, &[], Some(ty)))),
        value(ty, Op::Loaded(EffectId(ValueId(12)))),
        value(Ty::Effect, on(6, access(MemOp::Store, 12, 4, &[11], None))),
        value(Ty::Effect, on(6, access(MemOp::Store, 14, 3, &[13], None))),
    ]);
    compute_with(values, |m, options, req| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        options.robust_ssbo_loads = robust;
        req.barriers = BarrierTrace(vec![ValueId(9)]);
    })
}

#[test]
fn constant_loads_leave_the_coherent_view_to_the_accesses_a_barrier_orders() {
    for (ty, robust) in [Ty::U32, Ty::F32, Ty::V(Scalar::F32, 4), Ty::V(Scalar::U32, 2)].into_iter().flat_map(|t| [(t, false), (t, true)]) {
        for (space, kind, entry, constant, relaxed) in [
            (MemSpace::Scalar, ResourceType::Cbv, 1, FAR, true),
            (MemSpace::Scalar, ResourceType::Cbv, 1, 0, false),
            (MemSpace::Scalar, ResourceType::Srv, 1, 0, false),
            (MemSpace::Buffer, ResourceType::Cbv, 1, FAR, true),
            (MemSpace::Buffer, ResourceType::Srv, 1, 0, false),
            (MemSpace::Scalar, ResourceType::Uav, 1, 0, false),
            (MemSpace::Scalar, ResourceType::Cbv, 0, FAR, false),
        ] {
            let what = format!("{space:?} {kind:?} entry {entry} byte {constant} {ty:?} robust {robust}");
            let p = barrier_loads(space, kind, entry, constant, ty, robust);
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let of = |d| targets_of(&out.words, d);
            let (coherent, read_only, aliased) = (of(dec::COHERENT), of(dec::NON_WRITABLE), of(dec::ALIASED));
            let loads = loaded_variables(&out.words);
            assert!(written_variables(&out.words).iter().all(|v| coherent.contains(v)), "{what}: writes stay coherent");
            assert!(loads.last().is_some_and(|v| coherent.contains(v)), "{what}: the UAV load stays coherent");
            assert!(read_only.is_empty(), "{what}: F533 promises nothing");
            let plain: Vec<u32> = loads.iter().copied().filter(|v| !coherent.contains(v)).collect();
            assert_eq!(!plain.is_empty(), relaxed, "{what}: {loads:?} {coherent:?}");
            if relaxed {
                assert!(loads.iter().chain(&coherent).all(|v| aliased.contains(v)), "{what}: views of one binding alias");
            }
            checked_and_valid(&p, &out);
        }
    }
}

/// Only the SRV load the barrier orders after the store needs the store made visible to it.
#[test]
fn an_srv_load_ahead_of_every_write_takes_a_plain_view() {
    let buffer = Ty::Desc(DescKind::Buffer);
    for (space, robust) in [(MemSpace::Scalar, false), (MemSpace::Scalar, true), (MemSpace::Buffer, false), (MemSpace::Buffer, true)] {
        let read = |after: u32| {
            let Op::Mem(mut a) = on(7, access(MemOp::Load, after, 4, &[], Some(Ty::U32))) else { unreachable!() };
            a.space = space;
            Op::Mem(a)
        };
        let mut values = pairs_prefix();
        values.extend([
            value(Ty::U32, Op::Bits(0)),
            value(Ty::U32, Op::Bits(1)),
            value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
            value(buffer, table(0, 5, TableBounds::Header, ResourceType::Srv)),
            value(Ty::Effect, read(1)),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(8)))),
            value(Ty::Effect, on(6, access(MemOp::Store, 8, 3, &[9], None))),
            value(Ty::Effect, guest_barrier(10)),
            value(Ty::Effect, read(11)),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(12)))),
            value(Ty::Effect, on(6, access(MemOp::Store, 12, 4, &[13], None))),
        ]);
        let p = compute_with(values, |m, options, req| {
            m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            options.robust_ssbo_loads = robust;
            req.barriers = BarrierTrace(vec![ValueId(11)]);
        });
        let what = format!("{space:?} robust {robust}");
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let (loads, coherent) = (loaded_variables(&out.words), targets_of(&out.words, dec::COHERENT));
        let views: Vec<bool> = loads.iter().map(|v| coherent.contains(v)).collect();
        assert_eq!(views, [false, true], "{what}: coherent views in load order");
        assert!(targets_of(&out.words, dec::ALIASED).len() >= 2, "{what}: the two views may share memory");
        checked_and_valid(&p, &out);
    }
}

/// The guest gives a scalar load no view of a store it never waits for, but a vector load is in order after it.
#[test]
fn a_scalar_load_after_an_unsynced_store_takes_a_plain_view() {
    let buffer = Ty::Desc(DescKind::Buffer);
    for (space, unsynced, plain) in [(MemSpace::Scalar, true, true), (MemSpace::Scalar, false, false), (MemSpace::Buffer, true, false)] {
        let Op::Mem(mut read) = on(7, access(MemOp::Load, 8, 4, &[], Some(Ty::U32))) else { unreachable!() };
        (read.space, read.flags.unsynced) = (space, unsynced);
        let mut values = pairs_prefix();
        values.extend([
            value(Ty::U32, Op::Bits(0)),
            value(Ty::U32, Op::Bits(1)),
            value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
            value(buffer, table(0, 5, TableBounds::Header, ResourceType::Srv)),
            value(Ty::Effect, on(6, access(MemOp::Store, 1, 3, &[3], None))),
            value(Ty::Effect, Op::Mem(read)),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(9)))),
            value(Ty::Effect, guest_barrier(9)),
            value(Ty::Effect, on(6, access(MemOp::Load, 11, 3, &[], Some(Ty::U32)))),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(12)))),
            value(Ty::Effect, on(6, access(MemOp::Store, 12, 4, &[10], None))),
            value(Ty::Effect, on(6, access(MemOp::Store, 14, 3, &[13], None))),
        ]);
        let p = sealed(values, 0);
        let what = format!("{space:?} unsynced {unsynced}");
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let coherent = targets_of(&out.words, dec::COHERENT);
        let views: Vec<bool> = loaded_variables(&out.words).iter().map(|v| !coherent.contains(v)).collect();
        assert_eq!(views, [plain, false], "{what}: the last load follows the barrier");
        checked_and_valid(&p, &out);
    }
}

/// Without a device-ordering barrier no view is `Coherent`, so a second variable would buy nothing.
#[test]
fn a_module_no_barrier_orders_reads_every_view_through_one_variable() {
    let buffer = Ty::Desc(DescKind::Buffer);
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::U32, Op::Bits(1)),
        value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
        value(buffer, table(0, 5, TableBounds::Header, ResourceType::Cbv)),
        value(Ty::Effect, on(7, access_at(MemOp::Load, 1, 4, FAR, &[], Some(Ty::U32)))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::Effect, on(6, access(MemOp::Store, 8, 3, &[9], None))),
    ]);
    let p = sealed(values, 0);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (loads, writes) = (loaded_variables(&out.words), written_variables(&out.words));
    assert!(!loads.is_empty() && loads.iter().all(|v| writes.contains(v)), "{loads:?} {writes:?}");
    assert!(targets_of(&out.words, dec::ALIASED).is_empty());
    checked_and_valid(&p, &out);
}

#[test]
fn certification_holds_a_relaxed_view_to_its_relaxed_loads() {
    for robust in [false, true] {
        let p = barrier_loads(MemSpace::Scalar, ResourceType::Cbv, 1, FAR, Ty::U32, robust);
        let sound = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        p.check_emission(&sound).unwrap();
        let all = located(&sound.words);
        let coherent = targets_of(&sound.words, dec::COHERENT);
        let plain = *loaded_variables(&sound.words).iter().find(|v| !coherent.contains(v)).expect("a relaxed load");
        let rejects = |edit: &dyn Fn(&mut Encoded), what: &str| {
            let mut out = Emitter.encode(&p).unwrap();
            edit(&mut out);
            assert!(p.check_emission(&out).is_err(), "robust {robust}: {what}");
        };
        let mut redirected = 0;
        for (at, _, chain) in all.iter().filter(|(_, o, a)| *o == op::ACCESS_CHAIN && coherent.contains(&a[2])) {
            let measured = all.iter().any(|(_, o, a)| *o == op::ARRAY_LENGTH && a[2] == chain[1]);
            if !measured {
                redirected += 1;
                rejects(&|out| out.words[at + 3] = plain, "a store or UAV load through the relaxed view");
            }
        }
        assert!(redirected >= 3, "two stores and the UAV load: {redirected}");
        for (at, _, a) in all.iter().filter(|(_, o, a)| *o == op::DECORATE && matches!(a[1], dec::COHERENT | dec::ALIASED)) {
            let what = format!("%{} stripped of decoration {}", a[0], a[1]);
            rejects(&|out| drop(out.words.drain(*at..at + 3)), &what);
        }
    }
}

/// A plain and a GLC load of one CBV share its slot and barrier window, yet only the plain one may use the relaxed view.
#[test]
fn certification_tells_a_relaxed_load_from_another_of_its_slot_and_window() {
    let buffer = Ty::Desc(DescKind::Buffer);
    for (robust, ty, glc_first) in [(false, Ty::U32, false), (true, Ty::U32, true), (true, Ty::V(Scalar::U32, 2), false)] {
        let read = |after: u32, glc: bool| {
            let Op::Mem(mut a) = on(7, access_at(MemOp::Load, after, 4, FAR, &[], Some(ty))) else { unreachable!() };
            a.space = MemSpace::Scalar;
            a.flags.glc = glc;
            Op::Mem(a)
        };
        let mut values = pairs_prefix();
        values.extend([
            value(Ty::U32, Op::Bits(0)),
            value(Ty::U32, Op::Bits(1)),
            value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
            value(buffer, table(0, 5, TableBounds::Header, ResourceType::Cbv)),
            value(Ty::Effect, on(6, access(MemOp::Store, 1, 3, &[3], None))),
            value(Ty::Effect, guest_barrier(8)),
            value(Ty::Effect, read(9, glc_first)),
            value(ty, Op::Loaded(EffectId(ValueId(10)))),
            value(Ty::Effect, read(10, !glc_first)),
            value(ty, Op::Loaded(EffectId(ValueId(12)))),
            value(Ty::Effect, on(6, access(MemOp::Store, 12, 3, &[11], None))),
            value(Ty::Effect, on(6, access(MemOp::Store, 14, 4, &[13], None))),
        ]);
        let p = compute_with(values, |m, options, req| {
            m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            options.robust_ssbo_loads = robust;
            req.barriers = BarrierTrace(vec![ValueId(9)]);
        });
        let sound = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(&p, &sound);
        let (all, views) = (located(&sound.words), loaded_variables(&sound.words));
        let coherent = targets_of(&sound.words, dec::COHERENT);
        let (glc, plain): (Vec<u32>, Vec<u32>) = views.iter().partition(|v| coherent.contains(v));
        assert_eq!((glc.len(), plain.len()), (views.len() / 2, views.len() / 2), "{views:?}");
        let loaded = |pointer: u32| all.iter().any(|(_, o, a)| *o == op::LOAD && a[2] == pointer);
        let chains = |of: u32| all.iter().filter(move |(_, o, a)| *o == op::ACCESS_CHAIN && a[2] == of).filter(|(.., a)| loaded(a[1]));
        let mis_tagged = |from: u32, to: u32, both: bool| {
            let mut out = Emitter.encode(&p).unwrap();
            for (at, ..) in chains(from) {
                out.words[at + 3] = to;
            }
            for (at, ..) in chains(to).filter(|_| both) {
                out.words[at + 3] = from;
            }
            p.check_emission(&out)
        };
        assert!(mis_tagged(glc[0], plain[0], false).is_err(), "the GLC load through the relaxed view");
        assert!(mis_tagged(plain[0], glc[0], false).is_err(), "the relaxed load through the coherent view");
        assert!(mis_tagged(glc[0], plain[0], true).is_err(), "the two loads' views exchanged");
    }
}

/// A constant byte offset past 4 GiB names no byte of the view: the relaxed load reads zero, touches nothing and still certifies.
#[test]
fn a_relaxed_load_whose_byte_wraps_reads_zero_and_certifies() {
    let buffer = Ty::Desc(DescKind::Buffer);
    for robust in [false, true] {
        let Op::Mem(mut read) = on(8, access_at(MemOp::Load, 10, 4, 16, &[], Some(Ty::U32))) else { unreachable!() };
        read.space = MemSpace::Scalar;
        let mut values = pairs_prefix();
        values.extend([
            value(Ty::U32, Op::Bits(0xffff_fffc)),
            value(Ty::U32, Op::Bits(0)),
            value(Ty::U32, Op::Bits(1)),
            value(buffer, table(0, 6, TableBounds::Header, ResourceType::Uav)),
            value(buffer, table(0, 5, TableBounds::Header, ResourceType::Cbv)),
            value(Ty::Effect, on(7, access(MemOp::Store, 1, 3, &[3], None))),
            value(Ty::Effect, guest_barrier(9)),
            value(Ty::Effect, Op::Mem(read)),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(11)))),
            value(Ty::Effect, on(7, access(MemOp::Store, 11, 3, &[12], None))),
        ]);
        let p = compute_with(values, |m, options, req| {
            m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            options.disable_opt = false;
            options.robust_ssbo_loads = robust;
            req.barriers = BarrierTrace(vec![ValueId(10)]);
        });
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(&p, &out);
        let host = spv_eval::Host { lane: 8, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &|_| 1 << 20, word: &ssbo_host::word, rba2: robust };
        let did = spv_eval::run(&out.words, &host);
        assert!(did.reads.iter().all(|&(slot, dword)| slot == ssbo_host::NULL || dword >= 1 << 20), "robust {robust}: {:?}", did.reads);
        assert_eq!(did.writes, [(ssbo_host::DST, 2, 8), (ssbo_host::DST, 2, 0)], "robust {robust}");
    }
}

/// A vector SRV read may alias the module's UAV store, so it takes a coherent view; only an immutable CBV stays `NonWritable`.
#[test]
fn buffer_loads_of_a_writing_module_are_coherent_unless_their_view_is_immutable() {
    let buffer = Ty::Desc(DescKind::Buffer);
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::U32, Op::Bits(1)),
        value(buffer, table(0, 4, TableBounds::Header, ResourceType::Uav)),
        value(buffer, table(0, 5, TableBounds::Header, ResourceType::Srv)),
        value(buffer, table(1, 4, TableBounds::Static(4), ResourceType::Cbv)),
        value(Ty::Effect, on(6, access(MemOp::Store, 1, 3, &[3], None))),
        value(Ty::Effect, guest_barrier(9)),
        value(Ty::Effect, on(7, access(MemOp::Load, 10, 3, &[], Some(Ty::U32)))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(11)))),
        value(Ty::Effect, on(8, access_at(MemOp::Load, 11, 4, FAR, &[], Some(Ty::U32)))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(13)))),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(12), ValueId(14)]))),
        value(Ty::Effect, on(6, access(MemOp::Store, 13, 3, &[15], None))),
    ]);
    let p = sealed(values, 0);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let (coherent, read_only) = (targets_of(&out.words, dec::COHERENT), targets_of(&out.words, dec::NON_WRITABLE));
    let views: Vec<u32> = located(&out.words)
        .iter()
        .filter(|(_, o, a)| *o == op::VARIABLE && a[2] == storage::STORAGE_BUFFER)
        .map(|(.., a)| a[1])
        .collect();
    assert!(views.iter().all(|v| coherent.contains(v) != read_only.contains(v)), "{views:?} {coherent:?} {read_only:?}");
    assert!(views.iter().any(|v| coherent.contains(v)) && views.iter().any(|v| read_only.contains(v)));
    checked_and_valid(&p, &out);
}

/// A split's own `Device` fence orders device memory exactly as a guest barrier does, so its views are coherent too.
#[test]
fn split_exchange_device_fences_make_their_views_coherent() {
    use super::super::super::super::wave::{Wave, build};
    let mut b = build::Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let half = b.value(0, Ty::U32, Op::Bits(32));
    let peer = b.value(0, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[lane, half])));
    let to = b.value(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[lane, two])));
    let from = b.value(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[peer, two])));
    let uav = b.value(0, Ty::Desc(DescKind::Buffer), table(0, zero.0, TableBounds::Header, ResourceType::Uav));
    b.effect(0, |after| on(uav.0, access(MemOp::Store, after.0.0, to.0, &[lane.0], None)));
    let read = b.effect(0, |after| on(uav.0, access(MemOp::Load, after.0.0, from.0, &[], Some(Ty::U32))));
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(read)));
    b.effect(0, |after| build::lds_store(after, to, loaded));
    b.m.lds_bytes = 256;
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    b.m.verify().unwrap();
    let mut target = build::caps(Width::W32, true);
    target.compute = ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128);
    let p = WavePlan::seal(Wave.lower(b.m, build::options(target)).unwrap());
    assert_eq!(p.model(), WaveModel::SplitExchange);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(barriers(&out.words).iter().any(|b| b[1] == SCOPE_DEVICE), "the cross-half read is fenced at Device scope");
    let coherent = targets_of(&out.words, dec::COHERENT);
    let views: Vec<u32> = located(&out.words)
        .iter()
        .filter(|(_, o, a)| *o == op::VARIABLE && a[2] == storage::STORAGE_BUFFER)
        .map(|(.., a)| a[1])
        .collect();
    assert!(!views.is_empty() && views.iter().all(|v| coherent.contains(v)), "{views:?} not all in {coherent:?}");
    checked_and_valid(&p, &out);
}

/// Buffers and pictures that are read behind the barrier are in `device_order`.
#[test]
fn certification_rejects_an_atomic_view_without_coherent_under_a_device_barrier() {
    let p = uav_module(Write::ImageAtomic, true);
    let sound = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let decorations: Vec<usize> = located(&sound.words).iter().filter(|(_, o, a)| *o == op::DECORATE && a[1] == dec::COHERENT).map(|(at, ..)| *at).collect();
    assert!(!decorations.is_empty());
    for at in decorations {
        let mut stripped = Emitter.encode(&p).unwrap();
        stripped.words.drain(at..at + 3);
        assert!(p.check_emission(&stripped).is_err(), "a view the barrier cannot make visible");
    }
    let p = uav_module(Write::Buffer, false);
    p.check_emission(&Emitter.encode(&p).unwrap()).unwrap();
}
