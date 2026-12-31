//! What a stage's push plan starts from: whose end of the push data it takes and the root words of its layout.
use crate::v2::ir::{Module, UserDataEntry};
use crate::{HwStage, RootParam, RootType};
use vesuvite_gpu_abi::push_plan::{PlanFault, RootKind, RootWord, Side, place_roots};

pub(in crate::v2) const fn plan_side(stage: HwStage) -> Option<Side> {
    match stage {
        HwStage::Vs | HwStage::Ms => Some(Side::First),
        HwStage::Ps => Some(Side::Pixel),
        HwStage::Cs => Some(Side::Compute),
        HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs => None,
    }
}

/// The root parameters of `layout` that have words in push data, as `place_roots` takes them. Compiler and host both ask here. A
/// table with several ranges is one parameter; the host names the heaps and the samplers of the root signature itself.
pub fn root_params(layout: &[RootParam]) -> Vec<(u8, RootKind)> {
    with_words(layout.iter().map(|p| (p.slot, p.root, p.sgprs)))
}

fn with_words(params: impl Iterator<Item = (u8, RootType, u32)>) -> Vec<(u8, RootKind)> {
    let mut roots = Vec::new();
    for (slot, root, words) in params.filter(|&(_, _, words)| words > 0) {
        let kind = match root {
            RootType::Table => RootKind::Table,
            RootType::Descriptor => RootKind::View,
            // Too many words for a u8 are too many for the push data as well, and `place_roots` says so.
            RootType::Constants => RootKind::Constants(u8::try_from(words).unwrap_or(u8::MAX)),
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap | RootType::Other(_) => continue,
        };
        if !roots.contains(&(slot, kind)) {
            roots.push((slot, kind));
        }
    }
    roots
}

/// The root words of `m`'s layout, read or not, at their places in push data.
pub(in crate::v2) fn root_words(m: &Module) -> Result<Vec<RootWord>, &'static str> {
    let words = &m.interface.user_data;
    if words.iter().any(|u| matches!(u.root, RootType::Other(_))) {
        return Err("a root parameter of an unknown kind");
    }
    let last = |u: &&UserDataEntry| !words.iter().any(|v| (v.slot, v.root) == (u.slot, u.root) && v.dword > u.dword);
    place_roots(with_words(words.iter().filter(last).map(|u| (u.slot, u.root, u.dword + 1)))).map_err(plan_refusal)
}

pub(crate) const fn plan_refusal(fault: PlanFault) -> &'static str {
    match fault {
        PlanFault::RootOrder { .. } => "push plan: root parameters out of order",
        PlanFault::RootPlace { .. } => "push plan: a root parameter out of place",
        PlanFault::NoConstants { .. } => "push plan: a root parameter of no constants",
        PlanFault::RootsTooLong { .. } => "push plan: root parameters past the push data",
        PlanFault::TooManyWords { .. } => "push plan: more words than the stage has",
        PlanFault::WordOrder { .. } => "push plan: entries out of order",
        PlanFault::WordPlace { .. } => "push plan: a word out of place",
        PlanFault::End { .. } => "push plan: constants that end nowhere",
        PlanFault::NoTable { .. } => "push plan: an entry of no table",
        PlanFault::HalfInMemory { .. } => "push plan: a table both pushed and read in memory",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::ir::Width;
    use crate::v2::lift_io::user_data_map;
    use crate::v2::wave::build::Build;

    /// What the compiler works out from a module's user data is what the host works out from the root signature.
    #[test]
    fn a_module_places_the_roots_of_its_layout() {
        let param = |root, sgprs, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data, slot };
        let layout = vec![
            param(RootType::Constants, 5, 7, 4),
            param(RootType::Table, 1, 0, 0),
            param(RootType::Table, 1, 0, 0),
            param(RootType::ImmediateSampler, 0, 0, 1),
            param(RootType::ResourceHeap, 1, 12, 6),
            param(RootType::Table, 1, 1, 2),
            param(RootType::Descriptor, 2, 5, 3),
        ];
        for count in 0..=layout.len() {
            let part = &layout[..count];
            let mut m = Build::cs(Width::W32, [1, 1, 1]).m;
            m.interface.user_data = user_data_map(part);
            let placed = place_roots(root_params(part));
            assert_eq!(root_words(&m).ok(), placed.ok(), "the first {count}");
        }
        let at = |roots: Vec<RootWord>| roots.iter().map(|r| (r.slot, r.at)).collect::<Vec<_>>();
        assert_eq!(at(place_roots(root_params(&layout)).unwrap()), [(0, 4), (2, 5), (3, 6), (4, 8)]);
        let long = [param(RootType::Constants, 300, 0, 0)];
        assert_eq!(place_roots(root_params(&long)), Err(PlanFault::RootsTooLong { slot: 0 }));
        let two_kinds = [param(RootType::Table, 1, 0, 0), param(RootType::Descriptor, 2, 1, 0)];
        assert_eq!(place_roots(root_params(&two_kinds)), Err(PlanFault::RootOrder { slot: 0 }));
    }
}
