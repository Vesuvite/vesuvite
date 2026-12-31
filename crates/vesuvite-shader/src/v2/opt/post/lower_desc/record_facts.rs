//! What readers ask of a view beside its slot, from words 0 to 3 of its record (`vesuvite_gpu_abi::view_record`).
use super::leaves::Part;
use super::places::LeafCx;
use crate::v2::host::SliceOwner;
use crate::v2::ir::{Args, CmpOp, HostOp, IntOp, Op, Ty, ValueId};
use vesuvite_gpu_abi::view_record::{NUMBERED, STRIDE_MASK, WORD_ADDRESS, WORD_SHAPE, WORD_SIZE};

/// Where values of one record go: to the entry, or before the anchor for whom they are read there.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Spot {
    Entry,
    Before(SliceOwner),
}

impl Spot {
    /// `op` there. At entry it is a carrier: what is made from it alone is made once as well.
    pub(super) fn make(self, cx: &mut LeafCx<'_>, ty: Ty, op: Op) -> ValueId {
        match self {
            Self::Entry => cx.entry_carrier(ty, op),
            Self::Before(owner) => cx.before(ty, op, owner),
        }
    }

    fn int(self, cx: &mut LeafCx<'_>, ty: Ty, op: IntOp, a: ValueId, k: u32) -> ValueId {
        let k = cx.entry_u32(k);
        self.make(cx, ty, Op::Int(op, Args::new(&[a, k])))
    }
}

/// `part` of the record whose words `read` gives. A null view has no bytes, and neither has an image or a ray structure, whose
/// size word is its number: no records, address 0. `k_high` is the upper word of what a card address has over the title's.
pub(super) fn part_of(cx: &mut LeafCx<'_>, spot: Spot, part: Part, k_high: u32, read: &mut dyn FnMut(&mut LeafCx<'_>, usize) -> ValueId) -> ValueId {
    let differs = IntOp::Cmp { op: CmpOp::Lg, signed: false };
    let shape = read(cx, WORD_SHAPE);
    if part == Part::Stride {
        return spot.int(cx, Ty::U32, IntOp::And, shape, STRIDE_MASK);
    }
    let (size, zero) = (read(cx, WORD_SIZE), cx.entry_u32(0));
    let numbered = spot.int(cx, Ty::U32, IntOp::And, shape, NUMBERED);
    let condition = spot.int(cx, Ty::BOOL, differs, numbered, 0);
    let bytes = spot.make(cx, Ty::U32, Op::Select { condition, yes: zero, no: size });
    if part == Part::Records {
        let stride = spot.int(cx, Ty::U32, IntOp::And, shape, STRIDE_MASK);
        return spot.make(cx, Ty::U32, Op::Host(HostOp::RecordCount { bytes, stride }));
    }
    let mut half = read(cx, WORD_ADDRESS + usize::from(part == Part::TitleHigh));
    if part == Part::TitleHigh && k_high != 0 {
        half = spot.int(cx, Ty::U32, IntOp::Sub, half, k_high);
    }
    let condition = spot.int(cx, Ty::BOOL, differs, bytes, 0);
    spot.make(cx, Ty::U32, Op::Select { condition, yes: half, no: zero })
}
