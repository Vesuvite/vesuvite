//! What stands for a descriptor once it is numbers. Who makes them: [`RecordLeaves`](super::record_leaves::RecordLeaves).

use crate::v2::ir::{FxMap, ValueId};

/// A number a reader asks of a view beside its slot. Joins carry one only where some reader asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Part {
    Stride,
    Records,
    TitleLow,
    TitleHigh,
}

impl Part {
    pub(super) const ALL: [Self; 4] = [Self::Stride, Self::Records, Self::TitleLow, Self::TitleHigh];
}

/// The value that stands for a descriptor, in joins too. What it says, only [`RecordLeaves`](super::record_leaves::RecordLeaves) knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Carrier {
    pub(super) word: ValueId,
    /// By [`Part`], where [`RecordLeaves::carries`](super::record_leaves::RecordLeaves::carries) it.
    pub(super) parts: [Option<ValueId>; Part::ALL.len()],
}

impl Carrier {
    pub(super) const fn of(word: ValueId) -> Self {
        Self { word, parts: [None; Part::ALL.len()] }
    }

    pub(super) const fn part(&self, part: Part) -> Option<ValueId> {
        self.parts[part as usize]
    }
}

/// What a slot of set 0 is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SlotOf {
    View,
    /// A typed buffer read or written as 16-bit integers: the view's twin.
    Halves,
    Sampler,
}

/// The carriers of the guest's descriptors, and the high halves those had before the pass.
pub(super) struct Carriers {
    pub(super) of: Vec<Option<Carrier>>,
    pub(super) high: FxMap<ValueId, ValueId>,
}

impl Carriers {
    /// The high half of `desc`, if it has a carrier other than `low`.
    pub(super) fn twin(&self, desc: ValueId, low: Carrier) -> Option<(ValueId, Carrier)> {
        let high = *self.high.get(&desc)?;
        let carrier = self.of[high.index()]?;
        (carrier != low).then_some((high, carrier))
    }
}
