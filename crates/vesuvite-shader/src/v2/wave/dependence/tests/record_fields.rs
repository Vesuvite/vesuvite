use super::*;
use crate::ResourceType;
use crate::v2::contracts::FloatContract;
use crate::v2::ir::{MemFlags, ResourceProvenance, Scalar, TableBounds};

const LIMIT_100: u64 = u32::MAX as u64 / 100;

/// One buffer access under test: `desc[x * stride + constant]`.
#[derive(Clone, Copy)]
struct Field {
    desc: ValueId,
    offset: ValueId,
    constant: i32,
    guard: Option<ValueId>,
    dwords: u8,
}

struct Fixture {
    b: Build,
    lane: ValueId,
    user: ValueId,
    /// Lane-varying and unbounded, so no lane-affine proof applies.
    x: ValueId,
    y: ValueId,
    desc: ValueId,
}

fn k(b: &mut Build, v: u64) -> ValueId {
    b.value(0, Ty::U32, Op::Bits(v))
}

fn table(b: &mut Build, kind: DescKind, index: ValueId) -> ValueId {
    let table = ResourceProvenance::Table { slot: 0, index, bounds: TableBounds::Header, kind: ResourceType::Uav };
    b.value(0, Ty::Desc(kind), Op::Descriptor(table))
}

impl Fixture {
    fn new() -> Self {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let x = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, user])));
        let y = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, user])));
        let zero = k(&mut b, 0);
        let desc = table(&mut b, DescKind::Buffer, zero);
        Self { b, lane, user, x, y, desc }
    }

    fn le(&mut self, x: ValueId, limit: u64) -> ValueId {
        let limit = k(&mut self.b, limit);
        self.b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: false }, args(&[x, limit])))
    }

    fn times(&mut self, x: ValueId, stride: u64) -> ValueId {
        let stride = k(&mut self.b, stride);
        self.b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[x, stride])))
    }

    /// A dword at `constant` of record `x` of a 100-byte array, guarded as the buffer lift guards it.
    fn field(&mut self, x: ValueId, constant: i32) -> Field {
        let (offset, guard) = (self.times(x, 100), self.le(x, LIMIT_100));
        Field { desc: self.desc, offset, constant, guard: Some(guard), dwords: 1 }
    }

    fn access(&mut self, f: Field, op: MemOp) -> ValueId {
        let ty = if f.dwords == 1 { Ty::U32 } else { Ty::V(Scalar::U32, f.dwords) };
        let data = match (op, f.dwords) {
            (MemOp::Load, _) => vec![],
            (_, 1) => vec![self.lane],
            (_, n) => vec![self.b.value(0, ty, Op::Compose(vec![self.lane; usize::from(n)]))],
        };
        self.b.effect(0, |after| {
            let Op::Mem(mut a) = buffer_load(after, f.desc, f.offset, ValueId(0), false) else { unreachable!() };
            a.op = op;
            a.data = args(&data);
            a.result = (op == MemOp::Load).then_some(ty);
            a.guard = f.guard;
            let Address::Offset { constant, .. } = &mut a.address else { unreachable!() };
            *constant = f.constant;
            Op::Mem(a)
        })
    }

    fn edit(&mut self, id: ValueId, change: impl FnOnce(&mut MemAccess)) {
        let Op::Mem(a) = &mut self.b.m.values[id.index()].op else { unreachable!() };
        change(a);
    }

    fn overlap(&self, a: ValueId, b: ValueId, float: FloatContract) -> bool {
        self.b.m.verify().unwrap();
        let dep = Dependence::analyze(&self.b.m, Mode::Halves);
        hazard_pairs_under(&self.b.m, &dep.observed, &dep.reach, Some(&dep.varying), float).contains(&(a, b))
    }

    /// The `NvObservation` decision; `Exact` must call every pair here an overlap.
    fn nv(&self, a: ValueId, b: ValueId) -> bool {
        assert!(self.overlap(a, b, FloatContract::Exact), "Exact keeps the hazard");
        self.overlap(a, b, FloatContract::NvObservation)
    }
}

/// The decision for two stores of 100-byte records built from fresh fields.
fn stores(make: impl FnOnce(&mut Fixture) -> [Field; 2]) -> bool {
    let mut f = Fixture::new();
    let [a, b] = make(&mut f);
    let (a, b) = (f.access(a, MemOp::Store), f.access(b, MemOp::Store));
    f.nv(a, b)
}

#[test]
fn different_fields_never_overlap_whatever_the_records() {
    assert!(!stores(|f| [f.field(f.x, 0), f.field(f.x, 4)]), "same record");
    assert!(!stores(|f| [f.field(f.x, 0), f.field(f.y, 92)]), "any two records");
    assert!(!stores(|f| [Field { dwords: 4, ..f.field(f.x, 0) }, Field { dwords: 2, ..f.field(f.y, 16) }]), "adjacent vectors");
}

#[test]
fn a_shift_scales_records_too() {
    let shifted = |other: i32| {
        stores(|f| {
            let three = k(&mut f.b, 3);
            let offset = f.b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[f.x, three])));
            let guard = Some(f.le(f.x, u64::from(u32::MAX) >> 3));
            let at = |constant| Field { desc: f.desc, offset, constant, guard, dwords: 1 };
            [at(0), at(other)]
        })
    };
    assert!(!shifted(4), "the last record of a power-of-two stride still ends at 2^32");
    assert!(shifted(0) && shifted(8));
}

#[test]
fn loads_of_other_fields_are_disjoint_from_a_store() {
    let mut f = Fixture::new();
    let (a, b) = (f.field(f.x, 0), f.field(f.y, 4));
    let r = f.access(a, MemOp::Load);
    let w = f.access(b, MemOp::Store);
    let same = f.access(b, MemOp::Load);
    for (id, slot) in [(r, 256), (same, 512)] {
        let v = f.b.value(0, Ty::U32, Op::Loaded(EffectId(id)));
        let at = k(&mut f.b, slot);
        f.b.effect(0, |after| lds_store(after, at, v));
    }
    f.b.m.lds_bytes = 1024;
    assert!(!f.nv(r, w));
    assert!(f.nv(w, same), "reading back the stored field stays ordered");
}

#[test]
fn the_same_field_of_unrelated_records_overlaps() {
    assert!(stores(|f| [f.field(f.x, 4), f.field(f.y, 4)]));
    assert!(stores(|f| [f.field(f.x, 4), f.field(f.x, 4)]));
}

#[test]
fn ranges_sharing_one_byte_overlap() {
    assert!(stores(|f| [f.field(f.x, 0), f.field(f.x, 3)]));
    assert!(stores(|f| [Field { dwords: 2, ..f.field(f.x, 0) }, f.field(f.y, 7)]));
    assert!(!stores(|f| [f.field(f.x, 0), f.field(f.x, 5)]), "bytes 5..9 fill dwords 1 and 2 only");
    assert!(stores(|f| [f.field(f.x, 5), f.field(f.x, 8)]));
}

#[test]
fn a_field_crossing_the_stride_reaches_the_next_record() {
    let bounded = |constant: i32, dwords: u8| {
        stores(|f| {
            let guard = Some(f.le(f.x, 1000));
            [f.field(f.x, 0), Field { guard, dwords, ..f.field(f.x, constant) }]
        })
    };
    assert!(!bounded(96, 1), "the last whole field");
    assert!(bounded(96, 2) && bounded(97, 1) && bounded(100, 1) && bounded(-4, 1));
}

#[test]
fn an_unproven_record_bound_keeps_the_overlap() {
    let guarded = |guard: fn(&mut Fixture) -> Option<ValueId>| {
        let one_side = |swap: bool| {
            stores(|f| {
                let g = guard(f);
                let (good, bad) = (f.field(f.x, 0), Field { guard: g, ..f.field(f.x, 4) });
                if swap { [bad, good] } else { [good, bad] }
            })
        };
        let (a, b) = (one_side(false), one_side(true));
        assert_eq!(a, b, "both accesses need the proof");
        a
    };
    assert!(!guarded(|f| Some(f.le(f.x, LIMIT_100))));
    assert!(guarded(|_| None), "no guard");
    assert!(guarded(|f| Some(f.le(f.x, LIMIT_100 + 1))), "one record too many");
    assert!(guarded(|f| Some(f.le(f.y, LIMIT_100))), "a guard on another index");
    assert!(guarded(|f| {
        let limit = k(&mut f.b, LIMIT_100);
        Some(f.b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: true }, args(&[f.x, limit]))))
    }), "a signed bound admits huge unsigned indices");
    assert!(guarded(|f| {
        let limit = k(&mut f.b, LIMIT_100);
        Some(f.b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Ge, signed: false }, args(&[f.x, limit]))))
    }), "a lower bound");
}

#[test]
fn a_conjunction_bounds_the_record_but_a_disjunction_does_not() {
    let joined = |and: bool| {
        stores(|f| {
            let (fits, other) = (f.le(f.x, LIMIT_100), f.le(f.y, 7));
            let fixed = f.b.value(0, Ty::BOOL, Op::Bits(u64::from(!and)));
            let select = if and {
                Op::Select { condition: other, yes: fits, no: fixed }
            } else {
                Op::Select { condition: other, yes: fixed, no: fits }
            };
            let guard = Some(f.b.value(0, Ty::BOOL, select));
            [f.field(f.x, 0), Field { guard, ..f.field(f.x, 4) }]
        })
    };
    assert!(!joined(true));
    assert!(joined(false));
}

#[test]
fn the_constant_counts_towards_the_wrap() {
    let last = |limit: u64| {
        stores(|f| {
            let guard = Some(f.le(f.x, limit));
            [f.field(f.x, 0), Field { guard, ..f.field(f.x, 96) }]
        })
    };
    assert_eq!(LIMIT_100 * 100 + 96, 1 << 32, "byte 96 of the last guarded record is byte 2^32");
    assert!(last(LIMIT_100));
    assert!(!last(LIMIT_100 - 1));
}

#[test]
fn descriptors_must_be_one_agreed_value() {
    assert!(stores(|f| {
        let one = k(&mut f.b, 1);
        let desc = table(&mut f.b, DescKind::Buffer, one);
        [f.field(f.x, 0), Field { desc, ..f.field(f.x, 4) }]
    }), "two descriptors may alias");
    assert!(stores(|f| {
        let desc = table(&mut f.b, DescKind::Buffer, f.lane);
        [Field { desc, ..f.field(f.x, 0) }, Field { desc, ..f.field(f.x, 4) }]
    }), "a lane-varying descriptor");
    assert!(stores(|f| {
        let desc = table(&mut f.b, DescKind::TypedBuffer, f.user);
        [Field { desc, ..f.field(f.x, 0) }, Field { desc, ..f.field(f.x, 4) }]
    }), "a typed view has its own element layout");
}

#[test]
fn a_descriptor_picked_per_loop_visit_keeps_the_overlap() {
    for outside in [false, true] {
        let mut f = Fixture::new();
        let (a, c) = (f.field(f.x, 0), f.field(f.x, 4));
        let [zero, one] = [0, 1].map(|v| k(&mut f.b, v));
        let (user, lane) = (f.user, f.lane);
        let b = &mut f.b;
        let head = b.block();
        let exit = b.block();
        b.jump(0, head);
        b.effect_phi(head);
        let i = b.phi(head, Ty::U32);
        let desc = if outside {
            f.desc
        } else {
            let table = ResourceProvenance::Table { slot: 0, index: i, bounds: TableBounds::Header, kind: ResourceType::Uav };
            b.value(head, Ty::Desc(DescKind::Buffer), Op::Descriptor(table))
        };
        let store = |b: &mut Build, field: Field| {
            b.effect(head, |after| {
                let Op::Mem(mut m) = buffer_load(after, desc, field.offset, ValueId(0), false) else { unreachable!() };
                (m.op, m.data, m.result, m.guard) = (MemOp::Store, args(&[lane]), None, field.guard);
                m.address = Address::Offset { index: None, offset: Some(field.offset), soffset: None, constant: field.constant };
                Op::Mem(m)
            })
        };
        let (wa, wc) = (store(b, a), store(b, c));
        let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        let more = b.value(head, Ty::BOOL, cmp_lt(next, user));
        b.branch(head, more, head, exit);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(head, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
        assert_eq!(f.nv(wa, wc), !outside, "descriptor defined outside the loop: {outside}");
        assert!(f.nv(wa, wa) && f.nv(wc, wc), "one field across visits stays ordered");
    }
}

#[test]
fn other_access_shapes_keep_the_overlap() {
    let edited = |change: fn(&mut MemAccess, ValueId)| {
        let mut f = Fixture::new();
        let (a, b) = (f.field(f.x, 0), f.field(f.x, 4));
        let (a, b) = (f.access(a, MemOp::Store), f.access(b, MemOp::Store));
        let user = f.user;
        f.edit(b, |m| change(m, user));
        f.nv(a, b)
    };
    assert!(!edited(|_, _| {}));
    assert!(edited(|m, _| m.op = MemOp::Atomic { op: AtomicOp::Add, returns: false }), "atomic");
    assert!(edited(|m, _| m.flags = MemFlags { swizzled: true, ..m.flags }), "swizzled");
    assert!(edited(|m, _| m.format = Some(20)), "formatted");
    assert!(edited(|m, user| {
        let Address::Offset { soffset, .. } = &mut m.address else { unreachable!() };
        *soffset = Some(user);
    }), "an extra base term");
    assert!(edited(|m, user| {
        let Address::Offset { index, .. } = &mut m.address else { unreachable!() };
        *index = Some(user);
    }), "a stride known only at run time");
    assert!(stores(|f| {
        let offset = f.b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[f.x, f.user])));
        [Field { offset, ..f.field(f.x, 0) }, Field { offset, ..f.field(f.x, 4) }]
    }), "an unknown stride");
    assert!(stores(|f| {
        let offset = f.times(f.x, 96);
        [f.field(f.x, 0), Field { offset, ..f.field(f.x, 4) }]
    }), "two strides");
}

#[test]
fn a_flat_write_disables_the_rule() {
    let mut f = Fixture::new();
    let (a, b) = (f.field(f.x, 0), f.field(f.x, 4));
    let (a, b) = (f.access(a, MemOp::Store), f.access(b, MemOp::Store));
    let (lane, user) = (f.lane, f.user);
    f.b.effect(0, |after| {
        let Op::Mem(mut m) = global_store(after, user, lane) else { unreachable!() };
        m.space = MemSpace::Flat;
        Op::Mem(m)
    });
    assert!(f.nv(a, b));
}
