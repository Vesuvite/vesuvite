//! F: which wide Wave64 route runs when a module could take both, judged by the barriers the split exchange would add.
use super::super::cfg::{Dominance, Loops};
use super::super::contracts::{FloatContract, V2Error};
use super::super::ir::Module;
use super::barriers::positions;
use super::exchange::ExchangePlan;
use crate::HwStage;

/// Added barriers from which lane pairs ran faster on the RTX 4090 in a module without loops.
const MANY: u32 = 3;
/// The same for a module with loops, counting only the added barriers its loops repeat.
const MANY_LOOPED: u32 = 4;

/// Barriers the split exchange adds to a module, counted from its plan; the guest's own run on either route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddedBarriers {
    pub total: u32,
    /// Those of `total` in a loop, or `None` in a module without loops.
    pub looped: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteReason {
    /// Split: this stage or float contract has no timings that favour lane pairs.
    Unmeasured,
    /// Split: it adds too few barriers to outweigh running both halves in one invocation.
    FewBarriers,
    /// Lane pairs: a module without loops would gain many barriers.
    ManyBarriers,
    /// Lane pairs: the module's loops would repeat many barriers.
    LoopedBarriers,
    /// Split: lane pairs were preferred but refused, as `RoutePlan::refused_first` tells.
    PairsRefused,
}

/// Why a module both wide routes were open to runs the one it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteChoice {
    pub reason: RouteReason,
    pub added: AddedBarriers,
}

impl AddedBarriers {
    fn of(m: &Module, x: &ExchangePlan) -> Result<Self, V2Error> {
        let loops = Loops::new(m, &Dominance::forward(m))?.loops;
        let at = positions(m);
        let sites = x.sites.iter().filter(|s| s.exchange.uses_barrier()).map(|s| s.block.0);
        let ordered = x.ordered_lds.iter().filter_map(|v| at[v.index()]).flat_map(|(b, _)| (0..x.geometry.chunks).map(move |_| b));
        let votes = x.rendezvous.iter().map(|r| r.header.0).chain(x.rendezvous_loops.iter().map(|r| r.header.0));
        let (mut total, mut looped) = (0, 0);
        for block in sites.chain(ordered).chain(votes) {
            total += 1;
            looped += u32::from(loops.iter().any(|l| l.body.iter().any(|b| b.0 == block)));
        }
        Ok(Self { total, looped: (!loops.is_empty()).then_some(looped) })
    }

    fn reason(self) -> RouteReason {
        match self.looped {
            None if self.total >= MANY => RouteReason::ManyBarriers,
            Some(looped) if looped >= MANY_LOOPED => RouteReason::LoopedBarriers,
            _ => RouteReason::FewBarriers,
        }
    }
}

impl RouteChoice {
    pub(super) fn of(m: &Module, x: &ExchangePlan, float: FloatContract) -> Result<Self, V2Error> {
        let added = AddedBarriers::of(m, x)?;
        let measured = m.stage == HwStage::Cs && float == FloatContract::NvObservation;
        let reason = if measured { added.reason() } else { RouteReason::Unmeasured };
        Ok(Self { reason, added })
    }

    pub(super) fn prefers_pairs(self) -> bool {
        matches!(self.reason, RouteReason::ManyBarriers | RouteReason::LoopedBarriers)
    }
}

#[cfg(test)]
mod tests;
