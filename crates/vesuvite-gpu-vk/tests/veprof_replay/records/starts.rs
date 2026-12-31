//! Views that begin off the 16 bytes a storage descriptor starts on: the shader finds them by the start in word 4 of their record.

use std::collections::{BTreeMap, BTreeSet};

use vesuvite_gpu_abi::view_record::DESCRIPTOR_ALIGN;
use vesuvite_perf_format::v1::BindingSourceKind;

use super::super::types::ReplayPlan;

/// The views of a case that begin off 16.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Starts {
    /// Literal table entries of the programs: start and stride, and how many.
    pub entries: BTreeMap<(u64, u32), usize>,
    /// Places of the view heap the capture holds; whether the work picks them is not known.
    pub picks: BTreeMap<(u64, u32), usize>,
    /// Those of both that have an element format: start and Vulkan format.
    pub typed: BTreeMap<(u64, i32), usize>,
    /// Views that begin off 16 in the game, and on 16 here because the captured bytes begin with them: the replay says nothing of their start.
    pub lost: usize,
    slots: BTreeSet<u32>,
    typed_slots: BTreeSet<u32>,
}

impl Starts {
    /// Of the case under the lists. Constants begin on 16 and are left out.
    pub fn of(lists: &ReplayPlan) -> Self {
        let mut out = Self::default();
        for (place, slot) in &lists.guest.views {
            let Some(binding) = lists.set0_slots.iter().find(|b| b.slot == *slot) else { continue };
            let Some(shown) = binding.storage_buf_slice() else { continue };
            if place.source == BindingSourceKind::TableCbv {
                continue;
            }
            let from = shown.byte_offset + u64::from(lists.shifts[*slot as usize]);
            let title = lists.buffers[shown.buf_idx].title_gpu_va;
            let (here, game) = (from % DESCRIPTOR_ALIGN, (title + from) % DESCRIPTOR_ALIGN);
            if here != 0 {
                let kind = if place.source == BindingSourceKind::ResourceHeap { &mut out.picks } else { &mut out.entries };
                *kind.entry((here, lists.strides[*slot as usize])).or_default() += 1;
                if let Some(texel) = binding.uniform_texel_view {
                    *out.typed.entry((here, texel.vk_format_raw)).or_default() += 1;
                    out.typed_slots.insert(*slot);
                }
                out.slots.insert(*slot);
            }
            // Buffers lie on 256 bytes here, so only the title's own address can differ.
            out.lost += usize::from(title != 0 && here != game);
        }
        out
    }

    pub fn any(&self) -> bool {
        !self.slots.is_empty()
    }

    /// The case with these views null: where it then writes something else, it went through one of them.
    pub fn without(&self, lists: &ReplayPlan) -> ReplayPlan {
        let mut plan = lists.clone();
        plan.set0_slots.retain(|b| !self.slots.contains(&b.slot));
        plan
    }

    /// The case with only those of them null that have an element format.
    pub fn without_typed(&self, lists: &ReplayPlan) -> ReplayPlan {
        let mut plan = lists.clone();
        plan.set0_slots.retain(|b| !self.typed_slots.contains(&b.slot));
        plan
    }

    /// One line for the report; `None` where the case has no such view.
    pub fn note(&self) -> Option<String> {
        let list = |of: &BTreeMap<(u64, u32), usize>| {
            let each: Vec<String> = of.iter().map(|((start, stride), n)| format!("{n}x start {start} stride {stride}")).collect();
            format!("{} [{}]", of.values().sum::<usize>(), each.join(", "))
        };
        (self.any() || self.lost != 0)
            .then(|| {
                let typed: Vec<String> = self.typed.iter().map(|((start, format), n)| format!("{n}x start {start} {:?}", ash::vk::Format::from_raw(*format))).collect();
                let typed = if typed.is_empty() { "none".into() } else { typed.join(", ") };
                format!("views off 16: {} by table entry, {} among captured picks, typed of both: {typed}, {} not where the game has them", list(&self.entries), list(&self.picks), self.lost)
            })
    }
}

#[cfg(test)]
mod tests {
    use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, TableCbv, TableSrv};

    use super::super::super::types::StageRole;
    use super::super::fixture::Case;
    use super::*;

    const CS: StageRole = StageRole::Compute;

    #[test]
    fn views_off_sixteen_are_told_from_those_the_capture_moved() {
        let mut case = Case::compute();
        let kept = case.buffer(0x1_2000_0000, vec![0; 256]);
        let moved = case.buffer(0x1_3000_0008, vec![0; 64]);
        let off = case.bytes(kept, 64, 72, 12, 28);
        let on = case.bytes(kept, 32, 64, 0, 28);
        let constants = case.bytes(kept, 4, 16, 0, 0);
        let lost = case.bytes(moved, 0, 64, 0, 8);
        case.at(CS, TableSrv, 1, 0, off);
        case.at(CS, TableSrv, 1, 1, on);
        case.at(CS, TableCbv, 1, 2, constants);
        case.at(CS, TableSrv, 1, 3, lost);
        case.at(CS, ResourceHeap, 0, 9, off);
        let starts = Starts::of(&case.0);
        assert_eq!((starts.entries.clone(), starts.picks.clone(), starts.lost), (BTreeMap::from([((12, 28), 1)]), BTreeMap::from([((12, 28), 1)]), 1));
        let slots: Vec<u32> = starts.without(&case.0).set0_slots.iter().map(|b| b.slot).collect();
        assert_eq!(slots, [on, constants, lost]);
        assert!(starts.note().unwrap().contains("1 [1x start 12 stride 28] by table entry"));
        assert!(starts.typed.is_empty());
        assert_eq!(Starts::of(&Case::compute().0).note(), None);
    }
}
