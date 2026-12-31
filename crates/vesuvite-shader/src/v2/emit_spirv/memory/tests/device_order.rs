//! The forms `schedule::device_order` gives barriers and views, in the module and before the checker.
use super::device_barrier::{barriers, guest_barrier, on, sealed, table, targets_of, written_variables};
use super::subword_ray_cube::lds_store;
use super::super::super::Emitter;
use super::super::super::types::{BARRIER_SEMANTICS, DEVICE_BARRIER_SEMANTICS, SCOPE_DEVICE, SCOPE_WORKGROUP, dec, op};
use super::*;
use crate::ResourceType;

#[derive(Clone, Copy, Debug)]
enum Go {
    WritePicture,
    ReadPicture,
    WriteBuffer,
    ReadBuffer,
}
use Go::*;

/// One block over two UAV buffers and two UAV pictures, which accesses of a kind take in turn. What is read ends in shared memory.
struct Block {
    values: Vec<Value>,
    tail: u32,
    turn: usize,
    buffers: [u32; 2],
    pictures: [u32; 2],
    texel: u32,
    byte: u32,
}

impl Block {
    fn new() -> Self {
        let picture = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
        let mut s = Self { values: pairs_prefix(), tail: 1, turn: 0, buffers: [0; 2], pictures: [0; 2], texel: 0, byte: 0 };
        let entries = [0, 1].map(|k| s.push(Ty::U32, Op::Bits(k)));
        let view = |e: u32, slot: u8| table(slot, e, TableBounds::Header, ResourceType::Uav);
        s.buffers = entries.map(|e| s.push(Ty::Desc(DescKind::Buffer), view(e, 0)));
        s.pictures = entries.map(|e| s.push(picture, view(e, 1)));
        let half = s.push(Ty::F32, Op::Bits(u64::from(0.5f32.to_bits())));
        s.texel = s.push(Ty::V(Scalar::F32, 4), Op::Compose(vec![ValueId(half); 4]));
        let two = s.push(Ty::U32, Op::Bits(2));
        s.byte = s.push(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(two)])));
        s
    }

    fn push(&mut self, ty: Ty, op: Op) -> u32 {
        self.values.push(value(ty, op));
        self.values.len() as u32 - 1
    }

    fn effect(&mut self, op: impl FnOnce(u32) -> Op) {
        let op = op(self.tail);
        self.tail = self.push(Ty::Effect, op);
    }

    fn run(&mut self, go: Go) {
        self.turn ^= 1;
        let (buffer, picture, texel) = (self.buffers[self.turn], self.pictures[self.turn], self.texel);
        let read = match go {
            WriteBuffer => return self.effect(|after| on(buffer, access(MemOp::Store, after, 3, &[3], None))),
            WritePicture => {
                let store = MemOp::Image(ImageOp::Store { mip: false });
                return self.effect(|after| image_access(store, after, picture, None, [3, 3], &[texel], None));
            }
            ReadBuffer => {
                self.effect(|after| on(buffer, access(MemOp::Load, after, 3, &[], Some(Ty::U32))));
                self.push(Ty::U32, Op::Loaded(EffectId(ValueId(self.tail))))
            }
            ReadPicture => {
                let four = Ty::V(Scalar::F32, 4);
                self.effect(|after| image_access(MemOp::Image(ImageOp::Load { mip: false }), after, picture, None, [3, 3], &[], Some(four)));
                let all = self.push(four, Op::Loaded(EffectId(ValueId(self.tail))));
                let x = self.push(Ty::F32, Op::Extract { value: ValueId(all), index: 0 });
                self.push(Ty::U32, Op::Bitcast(ValueId(x)))
            }
        };
        let byte = self.byte;
        self.effect(|after| lds_store(after, byte, read));
    }

    fn sealed(before: &[Go], after: &[Go]) -> WavePlan {
        let mut s = Self::new();
        before.iter().for_each(|&go| s.run(go));
        s.effect(guest_barrier);
        after.iter().for_each(|&go| s.run(go));
        sealed(s.values, 256)
    }
}

const SHARED: [u32; 3] = [SCOPE_WORKGROUP, SCOPE_WORKGROUP, BARRIER_SEMANTICS];
const GROUP: [u32; 3] = [SCOPE_WORKGROUP, SCOPE_WORKGROUP, DEVICE_BARRIER_SEMANTICS];
const DEVICE: [u32; 3] = [SCOPE_WORKGROUP, SCOPE_DEVICE, DEVICE_BARRIER_SEMANTICS];

#[test]
fn a_barrier_takes_the_form_its_sides_need_and_only_seen_writes_are_marked() {
    let cases: [(&[Go], &[Go], [u32; 3], bool); 7] = [
        (&[ReadBuffer], &[WritePicture, WritePicture], SHARED, false),
        (&[WritePicture], &[ReadBuffer], SHARED, false),
        (&[ReadPicture], &[WritePicture], GROUP, false),
        (&[WritePicture], &[WritePicture], DEVICE, false),
        (&[WritePicture], &[ReadPicture], DEVICE, true),
        (&[WriteBuffer], &[ReadBuffer], DEVICE, true),
        (&[WriteBuffer, ReadPicture], &[WritePicture], GROUP, false),
    ];
    for (before, after, form, marked) in cases {
        let what = format!("{before:?} | {after:?}");
        let p = Block::sealed(before, after);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        assert_eq!(barriers(&out.words), [form], "{what}");
        let (coherent, aliased) = (targets_of(&out.words, dec::COHERENT), targets_of(&out.words, dec::ALIASED));
        for v in written_variables(&out.words).iter().filter(|v| targets_of(&out.words, dec::DESCRIPTOR_SET).contains(v)) {
            assert_eq!((coherent.contains(v), aliased.contains(v)), (marked, !marked), "{what}: view %{v}");
        }
        checked_and_valid(&p, &out);
    }
}

/// The checker holds each barrier to its own form and each marked kind to its marks.
#[test]
fn certification_rejects_a_weaker_form_than_the_sides_need() {
    for (before, after, weaker) in [
        (ReadPicture, WritePicture, &[SHARED][..]),
        (WritePicture, WritePicture, &[SHARED, GROUP]),
        (WritePicture, ReadPicture, &[SHARED, GROUP]),
        (WriteBuffer, ReadBuffer, &[SHARED, GROUP]),
    ] {
        let what = format!("{before:?} | {after:?}");
        let p = Block::sealed(&[before], &[after]);
        let sound = Emitter.encode(&p).unwrap_or_else(|e| panic!("{what}: {e:?}"));
        p.check_emission(&sound).unwrap();
        for form in weaker {
            let mut out = Emitter.encode(&p).unwrap();
            let all = located(&out.words);
            for (at, _, a) in all.iter().filter(|(_, o, _)| *o == op::CONTROL_BARRIER) {
                // The execution scope is `Workgroup` in every form, so its constant serves a narrower memory scope.
                out.words[at + 2] = if form[1] == SCOPE_WORKGROUP { a[0] } else { a[1] };
                let (def, ..) = all.iter().find(|(_, o, c)| *o == op::CONSTANT && c[1] == a[2]).expect("semantics constant");
                out.words[def + 3] = form[2];
            }
            assert_eq!(barriers(&out.words), [*form], "{what}");
            assert!(p.check_emission(&out).is_err(), "{what} as {form:x?}");
        }
        let all = located(&sound.words);
        let coherent: Vec<_> = all.iter().filter(|(_, o, a)| *o == op::DECORATE && a[1] == dec::COHERENT).collect();
        assert_eq!(!coherent.is_empty(), matches!(after, ReadPicture | ReadBuffer), "{what}");
        for &&(at, _, ref a) in &coherent {
            let mut out = Emitter.encode(&p).unwrap();
            out.words.drain(at..at + 3);
            assert!(p.check_emission(&out).is_err(), "{what}: %{} without its mark", a[0]);
        }
    }
}
