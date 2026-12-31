#[allow(unused_imports)]
use super::*;
use crate::packets::check::views;

/// A table that a draw reads: where it is bound, and the entries its pipeline names.
pub(crate) struct ReadTable {
    pub(crate) slot: u32,
    pub(crate) handle: u64,
    pub(crate) entries: Vec<u32>,
    /// Of a persistent table that a draw of records reads: its bytes at the title's bind.
    pub(crate) version: Option<std::sync::Arc<crate::descriptor::cardrec::versions::TableVersion>>,
}

impl State {
    /// The card address of `room` bytes of the list's own: the `size` at title address `addr`, read when the list is submitted, and zeros behind. `read` gives their bytes for now. `None`: no room (said, the list is poisoned), or `read` could not.
    pub(super) fn stage_constants(&mut self, list: &HostList, arena: &BdaArena, addr: u64, size: u32, room: usize, read: impl FnOnce(&mut [u8]) -> bool) -> Option<u64> {
        let Ok((ptr, gpu)) = self.bda_local.alloc_bytes(arena, list, room) else {
            arena_oom(list, ArenaSite::CbvStaging);
            return None;
        };
        let copied = room.min(size as usize);
        crate::fixed::cpu_reads(addr, copied as u64);
        // SAFETY: `room` bytes of the arena, held by the list, that nobody else has.
        let read = unsafe {
            std::ptr::write_bytes(ptr, 0, room);
            read(std::slice::from_raw_parts_mut(ptr, copied))
        };
        if !read {
            return None;
        }
        let Some(into) = list.bda_destination(gpu) else {
            note_destination_missing();
            return None;
        };
        list.defer_fill_card(into, ptr, addr as *const u8, copied, crate::host::StepFrom::FillTable);
        Some(gpu)
    }

    /// Whether the pipeline set now is a compute one, and the tables bound that its stages read; none without a host pipeline.
    pub(crate) fn tables_read(&self) -> Option<(bool, Vec<ReadTable>)> {
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        Some((pipeline.compute, self.tables_of_records(pipeline, pipeline.layout.plan())))
    }

    /// The entries of the table of `plan` that its stage names.
    pub(in crate::draw::linux) fn entries_read(&self, compute: bool, plan: &crate::pipeline::host::TablePlan, samplers: bool) -> Vec<u32> {
        let used = plan.used.iter().map(|used| used.table_offset_dwords / if samplers { 4 } else { 8 });
        let indexed = plan.indexed.iter().map(|picked| {
            let constant = self.user_value(compute, picked.constant_slot, RootType::Constants, picked.constant_dword);
            picked.byte_offset.wrapping_add(constant << picked.shift) / 32
        });
        used.chain(indexed).chain(plan.halves.iter().copied()).collect()
    }

    pub(super) fn resolve_root_desc(
        &mut self,
        list: &HostList,
        compute: bool,
        kind: RootDescKind,
        slot: u8,
        biased: bool,
        writes: bool,
        zero_buf: BdaBuffer,
    ) -> Option<BdaBuffer> {
        let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return Some(zero_buf);
        };
        if is_null_root(address) {
            return Some(zero_buf);
        }
        let s = self.memo.find(address, 1);
        views::viewed(views::Use::Root, address, s.map(|s| &**s));
        let s = s?;
        let left = s.left(address);
        if left == 0 {
            return None;
        }
        Some(match kind {
            RootDescKind::Cbv => {
                let len = if size != 0 { size.min(left) } else { left.min(65536) };
                // With no size, 64 KiB may reach past the buffer.
                s.refresh(list, address, len, if size != 0 { Ask::sized(Who::RootCbv, len) } else { Ask::sizeless(Who::RootCbv) });
                BdaBuffer {
                    addr: s.gpu(address),
                    size_bytes: left.min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
            RootDescKind::Srv => {
                if size != 0 {
                    let len = size.min(left);
                    s.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
                } else {
                    s.refresh(list, address, left, Ask::sizeless(Who::RootSrv));
                }
                let bias = if biased { s.offset(address) & 15 } else { 0 };
                BdaBuffer {
                    addr: s.gpu(address).saturating_sub(bias),
                    size_bytes: left.saturating_add(bias).min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
            RootDescKind::Uav => {
                s.refresh(list, address, left, Ask::sizeless(Who::RootUav));
                if writes {
                    s.gpu_writes(list, address, left);
                }
                let bias = if biased { s.offset(address) & 15 } else { 0 };
                BdaBuffer {
                    addr: s.gpu(address).saturating_sub(bias),
                    size_bytes: left.saturating_add(bias).min(u64::from(u32::MAX)) as u32,
                    _pad: 0,
                }
            }
        })
    }
}

/// Whether `pipeline` is refused for `reason` for the first time, so each pipeline is named once per reason.
#[cold]
pub(super) fn first_refusal(reason: &'static str, pipeline: &str) -> bool {
    use std::collections::{BTreeMap, HashSet};
    static SEEN: std::sync::Mutex<BTreeMap<&'static str, HashSet<String>>> = std::sync::Mutex::new(BTreeMap::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let names = seen.entry(reason).or_default();
    !names.contains(pipeline) && names.insert(pipeline.to_owned())
}

/// A root view at address 0 or in the null page is the title's null view, which reads zeros.
fn is_null_root(address: u64) -> bool {
    address == 0 || crate::shadow::in_null_page(address)
}

#[cfg(test)]
mod root_view_tests {
    use super::*;
    use vesuvite_gpu_abi::CmdListHandle;

    const ZERO: BdaBuffer = BdaBuffer { addr: 0x5A5A_0000, size_bytes: 64, _pad: 0 };
    const UNMAPPED: u64 = 0x7e57_0000_0000;

    fn resolve(state: &mut State, kind: RootDescKind, slot: u8) -> Option<BdaBuffer> {
        let list = HostList::new(CmdListHandle::from_parts(0x7e57, 1));
        state.resolve_root_desc(&list, false, kind, slot, false, false, ZERO)
    }

    #[test]
    fn null_roots_are_the_zero_view() {
        assert!(is_null_root(0));
        assert!(is_null_root(0xFFFF));
        assert!(!is_null_root(0x1_0000));
        let mut state = State::default();
        state.set_view(false, 1, 0, 0);
        state.set_view(false, 2, 0x40, 256);
        for kind in [RootDescKind::Cbv, RootDescKind::Srv, RootDescKind::Uav] {
            assert_eq!(resolve(&mut state, kind, 0).map(|b| b.addr), Some(ZERO.addr), "unset slot");
            assert_eq!(resolve(&mut state, kind, 1).map(|b| b.addr), Some(ZERO.addr), "address 0");
            assert_eq!(resolve(&mut state, kind, 2).map(|b| b.addr), Some(ZERO.addr), "null page");
            assert_eq!(resolve(&mut state, kind, 9).map(|b| b.addr), Some(ZERO.addr), "slot past the roots");
        }
    }

    #[test]
    fn an_address_outside_every_copy_is_refused_for_each_kind() {
        let mut state = State::default();
        state.set_view(false, 0, UNMAPPED, 256);
        state.set_view(false, 1, UNMAPPED, 0);
        for kind in [RootDescKind::Cbv, RootDescKind::Srv, RootDescKind::Uav] {
            assert!(resolve(&mut state, kind, 0).is_none(), "{kind:?} sized");
            assert!(resolve(&mut state, kind, 1).is_none(), "{kind:?} unsized");
        }
    }
}
