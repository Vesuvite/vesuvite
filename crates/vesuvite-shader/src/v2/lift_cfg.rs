//! A: wave-level CFG, register and EXEC SSA skeleton with per-definition owners, and seal.
mod admit;
mod lifter_exec;
mod lifter_scan;
mod lifter_ssa;
mod masks;
mod materialize;
mod regions;
mod site_cx;
mod skeleton;
mod ssa_types;
#[cfg(test)]
mod tests;

pub use admit::{Admission, DefClass, DefClasses, DefSpec, Implicit, Operand, Owner, admit};
pub use site_cx::SiteCx;
pub use skeleton::{
    Def, Denorm, EffectSlot, ModeState, PatchSite, Site, SiteId, SiteSpec, Skeleton, Use,
};

use super::cfg::Graph;
use super::contracts::{LiftInput, LiftStage, Phase, Refusal, V2Error};
use super::ir::{Op, Ty, ValueId, Width};
use super::lift_io::{AbiReg, EntryAbi};
use lifter_scan::Lifter;
use materialize::Mat;
pub(in crate::v2) use masks::{MODE_CLAMP_IEEE, mode_denorm_bits, mode_round_bits};
use regions::Layout;
use std::rc::Rc;

impl Graph for Layout {
    fn node_count(&self) -> usize {
        self.blocks.len()
    }
    fn successors(&self, node: usize, out: &mut Vec<usize>) {
        out.extend(self.blocks[node].term.targets());
    }
}

/// Which slice fills a definition or effect.
/// Hardware-initialized entry registers. `Ok(None)` reads as zero; `Err` refuses.
pub trait EntryValues {
    fn value(
        &self,
        reg: AbiReg,
        place: &mut dyn FnMut(Ty, Op) -> ValueId,
    ) -> Result<Option<ValueId>, V2Error>;
}

impl EntryValues for EntryAbi {
    fn value(
        &self,
        reg: AbiReg,
        place: &mut dyn FnMut(Ty, Op) -> ValueId,
    ) -> Result<Option<ValueId>, V2Error> {
        Ok(EntryAbi::value(self, reg)?.map(|v| v.place(|ty, op| place(ty, op))))
    }
}

/// Lane A2–A4: wave-level blocks, regions and the register skeleton.
pub struct LiftCfg;

impl LiftCfg {
    /// Lift with an explicit entry-register source.
    pub fn lift_with(
        &self,
        raw: &LiftInput<'_>,
        entry: &dyn EntryValues,
    ) -> Result<Skeleton, V2Error> {
        let mut lifter = Lifter::new(raw.native, raw.instructions)?;
        let fields = Rc::unwrap_or_clone(std::mem::take(&mut lifter.fields));
        Mat::run(&lifter, fields, entry)
    }
}

impl LiftStage for LiftCfg {
    type Input = ();
    type Output = Skeleton;
    fn lift(&self, raw: &LiftInput<'_>, _input: ()) -> Result<Skeleton, V2Error> {
        let wave = if raw.native.wave64 {
            Width::W64
        } else {
            Width::W32
        };
        let abi = super::lift_io::entry_abi(raw.native, wave)?;
        self.lift_with(raw, &abi)
    }
}

fn refused(phase: Phase, offset: usize, obligation: &'static str) -> V2Error {
    V2Error::Refused(Refusal {
        phase,
        offset: Some(offset),
        obligation,
        pass: None,
    })
}

