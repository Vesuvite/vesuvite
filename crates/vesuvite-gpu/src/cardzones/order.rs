//! A list's log for `crate::frameorder`: each command with the stretch of card time it lies in, and those stretches once read.

use vesuvite_gpu_abi::CardWork;

use super::*;
use crate::frameorder::{Entry, Landed, LayerLog, LogSlot, Work};

pub(crate) use super::work::work_name;

/// `VSV_FRAME_ORDER` needs the card's times, which an explicit `VSV_CARD_TIMES=0` keeps off.
pub(super) fn needed(times: bool, locked: bool) -> (bool, bool) {
    if !crate::frameorder::wanted() {
        return (times, locked);
    }
    if locked && !times {
        tracing::warn!("frame order: VSV_CARD_TIMES=0 keeps the card's times off; no frame is recorded");
    }
    if locked { (times, locked) } else { (true, true) }
}

impl OnList {
    pub(crate) fn order(&self) -> &LogSlot {
        &self.order
    }

    /// Whether the list holds a command.
    pub(crate) fn recorded(&self) -> bool {
        // One the backend does not report to has a mark from its start on.
        self.marks().marks.len() > usize::from(!self.watched())
    }

    #[inline(always)]
    pub(super) fn order_work(&self, work: CardWork) {
        if crate::frameorder::on() {
            let stretch = self.marks().marks.len().saturating_sub(1) as u32;
            self.order.add(Entry::Work(Work { work, stretch }));
        }
    }
}

/// Logs what one of the layer's own lists copies; it is timed as a whole.
struct LayerWatch(Arc<LogSlot>);

impl vesuvite_gpu_abi::CardWorkWatch for LayerWatch {
    fn begins(&self, work: CardWork) -> Option<(vesuvite_gpu_abi::QueryPoolHandle, u32)> {
        self.0.add(Entry::Work(Work { work, stretch: 0 }));
        None
    }

    fn asked(&self, ask: vesuvite_gpu_abi::BarrierAsk) {
        crate::frameorder::asked(&self.0, ask);
    }

    fn copies(&self, to: vesuvite_gpu_abi::CopyEnd, from: vesuvite_gpu_abi::CopyEnd) {
        self.0.add(Entry::Copies(to, from));
    }

    fn ends(&self) -> Option<(vesuvite_gpu_abi::QueryPoolHandle, u32)> {
        None
    }
}

/// The layer's own list is logged while frames are recorded.
pub(super) fn watch_layer(list: CmdRef<'_>, layer: &Layer) {
    if crate::frameorder::on()
        && let Some(backend) = crate::backend::backend()
    {
        layer.zones.order.begin(true);
        if !backend.cmd_watch_work(list, Arc::new(LayerWatch(Arc::clone(&layer.zones.order)))) {
            tracing::warn!("frame order: a list of the layer's own cannot be watched; its copies are missing from the file");
        }
    }
}

pub(super) fn layer_logs(layers: &[Layer]) -> Vec<LayerLog> {
    let one = |l: &Layer| LayerLog {
        before: l.at.unwrap_or(0),
        name: l.zones.marks().marks.first().map_or_else(|| Cow::Borrowed("layer"), |mark| mark.name.clone()),
        log: l.zones.order.take(),
    };
    layers.iter().map(one).collect()
}

fn ticks(m: &Marks) -> Option<&[u64]> {
    let n = m.marks.len().checked_add(1)?;
    (m.closed == n).then_some(())?;
    m.stamps.as_ref()?.values(n)
}

/// The timestamps of a submission that has run, in nanoseconds; empty where none could be read.
pub(super) fn landed(flight: &Flight) -> Landed {
    let period = live_timestamp_period_ns();
    let read = |m: &Marks| -> Vec<u64> {
        let (Some(t), Some(period)) = (ticks(m), period) else { return Vec::new() };
        t.iter().map(|&t| (t as f64 * f64::from(period)) as u64).collect()
    };
    let layers = flight.layers.iter().map(|l| read(&l.zones.marks()));
    Landed { lists: flight.lists.iter().map(|(run, m)| (*run, read(m))).collect(), layers: layers.collect() }
}
