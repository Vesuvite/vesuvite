//! What the tries say together: which offset K, and where the wish goes. No Vulkan here, so that it is tested without a card.

use crate::ranges::{RANGES, Range};

/// Where the wished address is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wish {
    Buffer,
    Memory,
    Both,
}

impl Wish {
    pub const fn words(self) -> &'static str {
        match self {
            Self::Buffer => "wish on the buffer",
            Self::Memory => "wish on the memory",
            Self::Both => "wish on both",
        }
    }
}

/// What came back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    At(u64),
    Refused(String),
}

impl Outcome {
    pub fn is_at(&self, asked: u64) -> bool {
        *self == Self::At(asked)
    }

    pub fn words(&self, asked: u64) -> String {
        match self {
            Self::At(at) if *at == asked => "yes, there".into(),
            Self::At(0) => "NO, the driver gives address 0".into(),
            Self::At(at) => format!("NO, it lies at {at:#x}"),
            Self::Refused(why) => format!("NO, {why}"),
        }
    }
}

/// K by the rule of SLICE-4K-PLAN.md: from where the driver puts replayable memory without a wish.
pub fn k_by_rule(own: u64) -> Option<u64> {
    let high = own >> 32;
    (high >= 0x2000).then(|| ((high & 0xffff_f000) - 0x1000) << 32)
}

/// Offsets nobody's rule gives, tried last: they show whether any K can work here.
pub const TRIAL_KS: [u64; 2] = [0x100 << 32, 0x2d5b << 32];

/// Tries every range at `k` and gives the first place for the wish by which every one with memory lies where asked: the wish on the buffer, then on the memory, and on both where neither does. `ask` makes one buffer with memory.
pub fn at_k(k: u64, mut ask: impl FnMut(&Range, u64, Wish) -> Outcome) -> Option<Wish> {
    let mut all = |wish| {
        // Every range is asked, also behind one that is refused.
        let met = RANGES.map(|r| ask(&r, k + r.at, wish).is_at(k + r.at) || !r.memory);
        met.into_iter().all(|met| met)
    };
    let single = [Wish::Buffer, Wish::Memory].map(|wish| all(wish).then_some(wish));
    single[0].or(single[1]).or_else(|| all(Wish::Both).then_some(Wish::Both))
}

/// The offsets to try once the title's own addresses are refused, and whether the rule gave each.
pub fn further(own: Option<u64>) -> Vec<(u64, bool)> {
    let rule = own.and_then(k_by_rule).map(|k| (k, true));
    rule.into_iter().chain(TRIAL_KS.map(|k| (k, false))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rule_gives_the_plans_number_for_radv_and_none_for_nvidia() {
        assert_eq!(k_by_rule(0xffff_bfff_ffbf_0000), Some(0xffff_a000_0000_0000));
        assert_eq!(k_by_rule(0x0400_0000), None);
        assert_eq!(further(None).len(), 2);
        assert_eq!(further(Some(0xffff_bfff_ffbf_0000))[0], (0xffff_a000_0000_0000, true));
    }

    #[test]
    fn a_driver_like_nvidias_has_the_wish_on_the_buffer() {
        let found = at_k(0, |_, asked, wish| if wish == Wish::Buffer { Outcome::At(asked) } else { Outcome::Refused("x".into()) });
        assert_eq!(found, Some(Wish::Buffer));
    }

    /// RADV: silent about a wish on the buffer, and the title's own addresses are not in its range.
    #[test]
    fn a_driver_like_radv_has_it_on_the_memory_at_k_alone() {
        let radv = |_: &Range, asked: u64, wish: Wish| match wish {
            Wish::Buffer => Outcome::At(0xffff_8001_0000_0000),
            _ if asked >> 47 == 0x1ffff => Outcome::At(asked),
            _ => Outcome::Refused("x".into()),
        };
        assert_eq!(at_k(0, radv), None);
        assert_eq!(at_k(0xffff_a000_0000_0000, radv), Some(Wish::Memory));
    }

    #[test]
    fn a_driver_that_wants_both_is_found_and_asked_so_only_then() {
        let mut both = 0;
        let strict = at_k(0, |_, asked, wish| if wish == Wish::Both { both += 1; Outcome::At(asked) } else { Outcome::At(1) });
        assert_eq!((strict, both), (Some(Wish::Both), RANGES.len()));
        assert_eq!(at_k(0, |_, asked, wish| { assert_ne!(wish, Wish::Both); Outcome::At(asked) }), Some(Wish::Buffer));
    }

    #[test]
    fn one_range_elsewhere_is_a_no_but_the_pools_memory_is_not_needed() {
        let but = |name: &'static str| move |r: &Range, asked: u64, _: Wish| Outcome::At(if r.name == name { 1 } else { asked });
        assert_eq!(at_k(0, but("list memory")), None);
        assert_eq!(at_k(0, but("alias pool")), Some(Wish::Buffer));
    }
}
