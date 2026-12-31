//! Which device loads no device-ordering barrier owes a write, and so read through a view that is not `Coherent`.
use super::{HostModule, RelaxedView, backward::barrier_control, constant_load, mem_writes_buffer};
use crate::v2::ir::{ImageOp, MemAccess, MemOp, MemSpace, Module, Op, ValueId};
use crate::v2::wave::barriers::is_barrier;
use crate::v2::write_order::{OrderEvent, WriteOrder, entry_facts};
use std::cell::OnceCell;

/// A plain raw buffer load: neither GLC nor DLC asks it to see past its own caches.
pub(in crate::v2) fn plain_raw_load(a: &MemAccess) -> bool {
    a.op == MemOp::Load
        && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar)
        && a.format.is_none()
        && !a.flags.glc
        && !a.flags.dlc
}

/// A device atomic or a GLC, DLC or GDS read may observe that another workgroup wrote; a guest barrier syncs its own.
fn order_event(m: &Module, op: &Op) -> Option<OrderEvent> {
    let Op::Mem(a) = op else {
        return is_barrier(op).then_some(OrderEvent::Sync);
    };
    if matches!(a.space, MemSpace::Lds | MemSpace::Private | MemSpace::CodeConst) {
        return None;
    }
    let reads = !matches!(a.op, MemOp::Store | MemOp::Image(ImageOp::Store { .. }));
    if matches!(a.op, MemOp::Atomic { .. }) || (reads && (a.flags.glc || a.flags.dlc || a.space == MemSpace::Gds)) {
        return Some(OrderEvent::Acquire);
    }
    mem_writes_buffer(m, a).then_some(OrderEvent::Write)
}

/// The order each placed memory access runs under; any other value counts as `Ordered`.
fn access_orders(m: &Module) -> Vec<WriteOrder> {
    let events: Vec<Vec<OrderEvent>> = (m.blocks.iter())
        .map(|b| b.instructions.iter().filter_map(|id| order_event(m, &m.values[id.index()].op)).collect())
        .collect();
    let entry = entry_facts(
        m.blocks.len(),
        |b, visit| m.blocks[b].terminator.edges().for_each(|e| visit(e.to.0)),
        |b, order: WriteOrder| events[b].iter().fold(order, |order, &e| order.then(Some(e))),
    );
    let mut orders = vec![WriteOrder::Ordered; m.values.len()];
    for (block, mut order) in m.blocks.iter().zip(entry) {
        for id in &block.instructions {
            let op = &m.values[id.index()].op;
            if matches!(op, Op::Mem(_)) {
                orders[id.index()] = order;
            }
            order = order.then(order_event(m, op));
        }
    }
    orders
}

/// The module facts `RelaxedView`s rest on, each computed on first need.
pub(in crate::v2) struct ViewFacts {
    orders: OnceCell<Vec<WriteOrder>>,
    control: OnceCell<Vec<bool>>,
    /// `HostModule::vote_per_wave`.
    vote_per_wave: bool,
}

impl ViewFacts {
    pub(in crate::v2) fn of(host: &HostModule) -> Self {
        Self { orders: OnceCell::new(), control: OnceCell::new(), vote_per_wave: host.vote_per_wave() }
    }

    /// `load` meets the obligation of `view`, given that every binding it can name is read-only.
    ///
    /// `Coherent` only adds writes a barrier orders before the load, and invocations meet at one static barrier, so a write of
    /// this workgroup would lie on a CFG path to the load, while one of another workgroup needs a synchronizing read on it. An
    /// `Early` load has neither, whatever aliases it (F533). An `Unsynced` one may follow writes the guest never made visible to
    /// it; split halves then may not read the same bits, so it must not decide a barrier. A flag read by a plain load is a data
    /// race in the guest already.
    pub(in crate::v2) fn admits(&self, m: &Module, load: ValueId, a: &MemAccess, view: RelaxedView) -> bool {
        let order = || self.orders.get_or_init(|| access_orders(m))[load.index()];
        match view {
            RelaxedView::Constant => constant_load(m, a),
            RelaxedView::Early => plain_raw_load(a) && order() == WriteOrder::Clean,
            RelaxedView::Unsynced => {
                plain_raw_load(a)
                    && a.space == MemSpace::Scalar
                    && a.flags.unsynced
                    && order() < WriteOrder::Ordered
                    && !self.control.get_or_init(|| barrier_control(m, self.vote_per_wave))[load.index()]
            }
        }
    }
}
