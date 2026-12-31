//! Host ray-tracing structures, the only ones the title's structures are made as: `XboxBvhBuilder.dll` calls ([`crate::bvh`]) are answered and recorded as host work on the title's list, structure memory is the layer's sparse buffers named by card address, and prebuilt structures live in shared slabs ([`Slab`], [`Lease`]).

pub(crate) const SLOT_POOL: u8 = 254;
pub(crate) const SLOT_INSTANCES: u8 = vesuvite_shader::emit::sites::SLOT_RTAS;
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;

pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < vesuvite_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

mod linux;

pub(crate) use linux::{
    block, built, copied, counts_bda, counts_made, freed, log_stats, pool_bda, prebuild,
    rehydrated, released, show, show_on, size_copied, structure_bda, take_moves, top_at, traced, Top,
    walks_unbuilt,
    window_opened,
};
pub(crate) use linux::unrun::{OnList, Use, let_go, never_ran, refuse_lost, sent};
#[cfg(test)]
pub(crate) use linux::PostedSize;
#[cfg(test)]
pub(crate) use linux::stand;
#[cfg(feature = "diagnostics")]
pub(crate) use linux::report;
