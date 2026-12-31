//! The records interface: words of push data by the sealed plan, and records read by address.
use super::*;
use crate::v2::host::plan_side;
use crate::v2::ir::{HostField, IntOp, PushKey};
use vesuvite_gpu_abi::interface::NULL_PLACE;
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, QUAD_MASK_AT, StagePlan};
use vesuvite_gpu_abi::view_record::{SLOT_MASK, VIEW_BYTES, WORD_SLOT};

const RECORD_SHIFT: u32 = VIEW_BYTES.trailing_zeros();
const _: () = assert!(VIEW_BYTES == 1 << RECORD_SHIFT);

/// Whose record a slot of set 0 was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordOf {
    /// A literal entry of the table at root `table`.
    Entry { table: u8, entry: u16 },
    /// The place `index` of the view heap.
    Pick { index: ValueId },
    /// One of several, or none.
    Join,
}

impl<'a> Ctx<'a> {
    /// Every module has a push plan of its own stage.
    pub(in crate::v2::emit_spirv) fn check_push_plan(&self) -> R<()> {
        self.push_plan().map(|_| ()).map_err(no)
    }

    pub(in crate::v2::emit_spirv) fn push_plan(&self) -> Result<&'a StagePlan, &'static str> {
        let side = plan_side(self.m.stage).ok_or("no push plan for this stage")?;
        let plan = self.plan.host().mem_meta.push_plan.as_ref().ok_or("no push plan under the records interface")?;
        if plan.side == side { Ok(plan) } else { Err("push plan of another stage") }
    }

    /// `PushWord`, `HostBlockAddress`, `TableWord` or `HeapWord`.
    pub(super) fn record_op(&mut self, op: HostOp) -> R<u32> {
        let u = self.s.u32();
        match op {
            HostOp::PushWord { key } => {
                let at = self.push_place(key)?;
                Ok(self.push_u32(4 * u32::from(at)))
            }
            HostOp::HostBlockAddress { field } => {
                let (ty, align) = if field == HostField::FaultRingSize { (u, 4) } else { (self.mem_u64t(), 8) };
                let block = self.push_u64(4 * u32::from(HOST_BLOCK_AT));
                let at = self.address_past(block, field.at());
                Ok(self.mem_readonly_load(ty, at, align))
            }
            HostOp::TableWord { slot, entry, word } => {
                let p = self.table_word_ptr(slot, entry, word)?;
                Ok(self.o(op::LOAD, u, &[p, MEMORY_ALIGNED, 4]))
            }
            HostOp::HeapWord { base, index, word } => {
                let (base, index, shift) = (self.val(base), self.val(index), self.uc(RECORD_SHIFT));
                // The highest place is the null table's, so the bytes fit 32 bits.
                let byte = self.uop(op::SHIFT_LEFT_LOGICAL, index, shift);
                let byte = self.mem_zext64(byte);
                let record = self.mem_add64(base, byte);
                let at = self.address_past(record, 4 * u32::from(word));
                Ok(self.mem_readonly_load(u, at, 4))
            }
            _ => Err(no("no read of records")),
        }
    }

    fn push_place(&self, key: PushKey) -> R<u8> {
        let plan = self.push_plan().map_err(no)?;
        match key {
            PushKey::QuadMask => Some(QUAD_MASK_AT),
            PushKey::Root { slot, dword } => plan.root(slot).and_then(|root| root.word(u32::from(dword))),
            PushKey::Plan { slot, entry, kind, half } => plan.place(slot, entry, kind).filter(|_| half < kind.words()).map(|at| at + half),
        }
        .ok_or_else(|| no("push word outside the push plan"))
    }

    /// Word `word` of the record of literal entry `entry` in the table at root `slot`: the one way to a table in memory.
    fn table_word_ptr(&mut self, slot: u8, entry: u16, word: u8) -> R<u32> {
        let k_high = self.plan.options().k_high;
        let low = self.table_root(slot)?;
        let table = if k_high == 0 {
            self.mem_zext64(low)
        } else {
            let (u2, t, high) = (self.s.uvec(2), self.mem_u64t(), self.uc(k_high));
            let pair = self.o(op::COMPOSITE_CONSTRUCT, u2, &[low, high]);
            self.o(op::BITCAST, t, &[pair])
        };
        let at = self.address_past(table, VIEW_BYTES as u32 * u32::from(entry) + 4 * u32::from(word));
        let u = self.s.u32();
        Ok(self.mem_readonly_ptr(u, at))
    }

    pub(super) fn address_past(&mut self, address: u32, bytes: u32) -> u32 {
        if bytes == 0 {
            return address;
        }
        let bytes = self.mem_u64c(u64::from(bytes));
        self.mem_add64(address, bytes)
    }

    /// Whose record slot value `slot` comes from: record word 4, its slot bits alone or whole, one more for a view's twin. A wrong answer is a wrong texel type, so whatever else the slot may be is refused.
    pub(super) fn record_of_slot(&self, slot: ValueId) -> R<RecordOf> {
        let of_literal = |v: ValueId, op: IntOp| match &self.value(v).op {
            Op::Int(o, args) if *o == op => match *args.as_slice() {
                [a, b] => self.mem_literal(b).map(|k| (a, k)).or_else(|| self.mem_literal(a).map(|k| (b, k))),
                _ => None,
            },
            _ => None,
        };
        let mut v = slot;
        if let Some((word, 1)) = of_literal(v, IntOp::Add) {
            v = word;
        }
        if let Some((word, SLOT_MASK)) = of_literal(v, IntOp::And) {
            v = word;
        }
        match self.value(v).op {
            Op::Host(HostOp::PushWord { key: PushKey::Plan { slot: table, entry, kind: Kind::Slot, .. } }) => Ok(RecordOf::Entry { table, entry }),
            Op::Host(HostOp::TableWord { slot: table, entry, word }) if usize::from(word) == WORD_SLOT => Ok(RecordOf::Entry { table, entry }),
            Op::Host(HostOp::HeapWord { index, word, .. }) if usize::from(word) == WORD_SLOT => Ok(RecordOf::Pick { index }),
            Op::Phi(_) | Op::Select { .. } | Op::Bits(_) => Ok(RecordOf::Join),
            _ => Err(no("view slot from neither a table entry nor the view heap")),
        }
    }

    /// The literal place a pick reads, behind the check that sends places outside the heap to the null record.
    pub(super) fn literal_pick(&self, index: ValueId) -> Option<u32> {
        match self.value(index).op {
            Op::Select { yes, no, .. } if self.mem_literal(no) == Some(NULL_PLACE) => self.mem_literal(yes),
            _ => self.mem_literal(index),
        }
    }
}
