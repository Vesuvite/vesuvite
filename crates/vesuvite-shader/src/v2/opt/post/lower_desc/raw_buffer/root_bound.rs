//! Under records a root view is an address with no size. A read whose offset the title's data can carry anywhere is held inside the zeros that stand behind
//! every memory such a view lies in ([`ROOT_VIEW_TAIL`]): outside the card's memory it would lose the device.
use vesuvite_gpu_abi::graphics_heap;
use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;

use super::{BdaInputs, RawEmit};
use crate::v2::ir::{IntOp, Ty, ValueId};
use crate::v2::root_reach::end_of;

/// What an access may add behind its bounded offset: its constant and its own bytes. All parts of one record then share one bound, and stay neighbours
/// for whoever joins their loads.
const FIELDS: u32 = 4096;
/// The last offset of an open read, on 16 bytes, so it is aligned as well as any it stands for.
const LAST: u32 = ROOT_VIEW_TAIL as u32 - FIELDS;
const _: () = assert!(ROOT_VIEW_TAIL <= u32::MAX as u64 && LAST.is_multiple_of(16));
/// Of use only with an engine that has made the zeros: its graphics heap goes on that far behind the title's.
const _: () = assert!(graphics_heap::CARD_BYTES >= graphics_heap::CARD.len + ROOT_VIEW_TAIL);

impl RawEmit<'_> {
    /// The byte a read of a root view with no size names: as the title's, and never one that ends behind [`ROOT_VIEW_TAIL`].
    ///
    /// The sum of the offsets may wrap at 32 bits, on purpose as before: the small number it leaves is inside.
    pub(super) fn root_byte(&mut self, inp: &BdaInputs) -> ValueId {
        if !self.open([inp.offset, inp.soffset], inp) && !self.open(inp.twin, inp) {
            return self.unchecked_byte(inp);
        }
        let field = u32::try_from(inp.constant).ok().filter(|k| k.checked_add(inp.bytes).is_some_and(|end| end <= FIELDS));
        let byte = self.unchecked_byte(&BdaInputs { constant: if field.is_some() { 0 } else { inp.constant }, ..*inp });
        let last = self.const_u32(LAST);
        let held = self.int2(IntOp::Min { signed: false }, Ty::U32, byte, last, inp.owner);
        match field {
            None | Some(0) => held,
            Some(k) => {
                let k = self.const_u32(k);
                self.int2(IntOp::Add, Ty::U32, held, k, inp.owner)
            }
        }
    }

    /// Whether the access can end behind [`ROOT_VIEW_TAIL`] at these offsets, as far as the program itself says.
    fn open(&self, offsets: [Option<ValueId>; 2], inp: &BdaInputs) -> bool {
        end_of(self.cx.host, offsets.into_iter().flatten(), inp.constant, inp.bytes.max(4).into()) > ROOT_VIEW_TAIL
    }
}
