//! What the host can take of the records interface. Nothing here decides what the compiler emits or how a plan is read, so nothing here is part of a shader's identity.

use crate::layout::FINAL_VIEW_SLOTS;
use crate::push_plan::StagePlan;

/// Why a card has no final set 0 whose memory other programs hold: the CPU can write there, and no room is left.
pub const ONLY_RAM: &str = "only RAM has room for it, and the card would read every view over the bus";

/// Why a card has no graphics heap for the title: what stands behind it is the driver's or our own reason.
pub const NO_HEAP: &str = "the title's graphics heap was not made";

/// Constants with an end that all stages of a pipeline may ask for together ([`ends`]): each may be shorter than the shader reads, and a bind has room to set so many right. A pipeline with more keeps the slot lists.
pub const MOST_ENDS: usize = 32;

/// Constants the stage of `plan` reads up to an end, by address or in memory.
pub fn ends(plan: &StagePlan) -> usize {
    plan.words.iter().filter(|word| word.what.end().is_some()).count()
}

/// Why pipelines under [`ShaderInterface::Records`](crate::interface::ShaderInterface::Records) cannot run over the final set 0, by the rules of every backend; `None`: they can. `asked`: the slots the engine hands out; `made`: those of the set there is.
pub fn set_refusal(k_high: u32, asked: u32, made: Option<u32>) -> Option<String> {
    if k_high != 0 {
        return Some("card addresses are not the title's here (K is not 0)".into());
    }
    if asked != FINAL_VIEW_SLOTS {
        return Some(format!("the engine hands out {asked} slots of the final set 0, its layout has {FINAL_VIEW_SLOTS}"));
    }
    match made {
        None => Some("there is no final set 0".into()),
        Some(made) if made != FINAL_VIEW_SLOTS => Some(format!("the final set 0 has {made} slots, its layout {FINAL_VIEW_SLOTS}")),
        Some(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_set_or_an_engine_of_another_size_than_the_layout_is_refused_by_name() {
        const SLOTS: u32 = FINAL_VIEW_SLOTS;
        assert_eq!(set_refusal(0, SLOTS, Some(SLOTS)), None);
        for (k_high, asked, made, named) in [
            (1, SLOTS, Some(SLOTS), "K is not 0"),
            (0, SLOTS + 64, Some(SLOTS), "the engine hands out"),
            (0, SLOTS + 64, Some(SLOTS + 64), "the engine hands out"),
            (0, SLOTS, Some(SLOTS - 64), "the final set 0 has"),
            (0, SLOTS, None, "no final set 0"),
        ] {
            let why = set_refusal(k_high, asked, made).expect(named);
            assert!(why.contains(named), "{why}");
        }
    }
}
