//! Constant buffer loads by whole `vec4`s, none of which crosses a view's end: `vesuvite-gpu-vk`'s `cbv_ssbo_range` refuses a view off 16 bytes.
use super::MemEmitPlan;
use crate::ResourceType;
use crate::v2::ir::{Address, MemAccess, MemOp, MemSpace, Module, Op, ResourceProvenance, TableBounds, ValueId};
use crate::v2::schedule::{access_extent, every_descriptor_leaf};
use vesuvite_gpu_abi::push_plan::CONSTANT_END;

/// Above any constant buffer's 65,536 bytes: an offset past it is left to the general bounds check.
const ROW_BYTES_END: u32 = 1 << 24;

/// `a` loads raw dwords of declared constant buffers, whose slots have no shift; a guessed kind (`inferred_kind`) may be a shifted view.
pub(in crate::v2) fn unshifted_load(m: &Module, a: &MemAccess) -> bool {
    a.op == MemOp::Load
        && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
        && a.format.is_none()
        && !a.flags.inferred_kind
        && a.descriptor.is_some_and(|d| constant_view(m, d))
}

/// Every descriptor `d` can be is a table or heap entry read as a constant buffer.
pub(super) fn constant_view(m: &Module, d: ValueId) -> bool {
    every_descriptor_leaf(m, d, |p| {
        matches!(
            p,
            ResourceProvenance::Table { kind: ResourceType::Cbv, .. } | ResourceProvenance::Heap { kind: ResourceType::Cbv, .. }
        )
    })
}

/// The byte of its view a constant buffer load without an index starts at, if it is fixed.
pub(in crate::v2) fn fixed_byte(m: &Module, a: &MemAccess) -> Option<u32> {
    let Address::Offset { index: None, offset, soffset, constant } = a.address else { return None };
    if !unshifted_load(m, a) {
        return None;
    }
    let mut byte = u32::try_from(constant).ok()?;
    for v in [offset, soffset].into_iter().flatten() {
        let Op::Bits(k) = m.values[v.index()].op else { return None };
        byte = byte.checked_add(u32::try_from(k).ok()?)?;
    }
    Some(byte)
}

/// The dwords from byte `byte` on that a load reads, those nobody uses left out.
pub(in crate::v2) fn live_dwords(a: &MemAccess, live_word_mask: u32, byte: u32) -> impl Iterator<Item = u32> + use<> {
    let n = access_extent(a, None).0.div_ceil(4);
    let live = move |k: &u32| n < 2 || live_word_mask == 0 || live_word_mask >> k & 1 == 1;
    (0..n).filter(live).map(move |k| (byte >> 2) + k)
}

/// The table entry `d` names, if it is one entry of declared constants that lies inside its table.
pub(in crate::v2) fn constant_entry(m: &Module, d: ValueId) -> Option<(u8, u16)> {
    let Op::Descriptor(ResourceProvenance::Table { slot, index, kind: ResourceType::Cbv, bounds }) = m.values[d.index()].op else { return None };
    let Op::Bits(entry) = m.values[index.index()].op else { return None };
    let inside = match bounds {
        TableBounds::Static(n) => entry < u64::from(n),
        TableBounds::Header => true,
        TableBounds::Unknown => false,
    };
    u16::try_from(entry).ok().filter(|_| inside).map(|entry| (slot, entry))
}

/// Records interface: `a` reads constants a shader may take by address, as the host knows their entry and how far they are read.
pub(in crate::v2) fn addressable_constants(m: &Module, a: &MemAccess) -> bool {
    let plain = !a.flags.tfe && !a.flags.lwe && !a.flags.glc && !a.flags.dlc && !a.flags.non_uniform;
    plain
        && a.descriptor.is_some_and(|d| constant_entry(m, d).is_some())
        && fixed_byte(m, a).is_some_and(|byte| live_dwords(a, 0, byte).all(|dword| dword < CONSTANT_END / 4))
}

/// The byte of its view a load by address starts at.
pub(in crate::v2) fn addressed_byte(a: &MemAccess) -> Option<u32> {
    let Address::Pointer { offset: None, constant, .. } = a.address else { return None };
    u32::try_from(constant).ok().filter(|&byte| byte < CONSTANT_END)
}

/// The `vec4`s of its view that hold the live dwords of a load planned by rows at a constant offset, ascending.
pub(in crate::v2) fn constant_rows(m: &Module, a: &MemAccess, plan: MemEmitPlan) -> Option<Vec<u32>> {
    if !plan.rows {
        return None;
    }
    let byte = match a.address {
        Address::BufferSlot { byte, .. } => {
            let Op::Bits(byte) = m.values[byte.index()].op else { return None };
            u32::try_from(byte).ok().filter(|&b| plan.uses_rba2() && b < ROW_BYTES_END)?
        }
        _ => addressed_byte(a).filter(|_| plan.by_address)?,
    };
    let mut rows: Vec<u32> = live_dwords(a, plan.live_word_mask, byte).map(|dword| dword >> 2).collect();
    rows.dedup();
    Some(rows)
}
