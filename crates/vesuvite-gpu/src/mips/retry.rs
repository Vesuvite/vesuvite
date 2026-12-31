#[allow(unused_imports)]
use super::*;
use std::collections::BTreeSet;

/// An op with its place among those a drain took.
pub(crate) type Numbered = (usize, Op);

impl Op {
    /// The texture it fills or shows.
    pub(crate) fn target(&self) -> &Arc<Hosted> {
        match self {
            Op::Upload { into, .. } | Op::Copy { into, .. } => into,
            Op::Shows { hosted, .. } => hosted,
        }
    }

    /// What it would have done, for a line.
    pub(crate) fn said(&self) -> String {
        match self {
            Op::Upload { into, copies, .. } => format!("an upload of {} pieces into {}", copies.len(), into.said()),
            Op::Copy { from, into, subresources } => {
                format!("a card copy of {} pieces from {} into {}", subresources.len(), from.said(), into.said())
            }
            Op::Shows { handle, hosted } => format!("handle {handle:#x}'s exchange to {}", hosted.said()),
        }
    }

    /// Gives an upload its retile back, to be recorded again.
    pub(crate) fn with_retile(&mut self, job: crate::retile::RetileJob) {
        if let Op::Upload { retile, .. } = self {
            *retile = Some(job);
        }
    }

    /// Its texture is given up: a handle it was to be shown at shows it no more.
    fn give_up(&self) {
        if let Op::Shows { handle, hosted } = self {
            crate::texevents::give_up(*handle, hosted);
        }
    }
}

/// `ops` numbered, without the work of textures given up ([`refused`]) or to be filled from one: those are given up too, all their work with them, whatever of it stands before the copy that fills them.
pub(crate) fn without_given_up(ops: Vec<Op>) -> Vec<Numbered> {
    let mut filled_from: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut open = Vec::new();
    for (n, op) in ops.iter().enumerate() {
        if let Op::Copy { from, .. } = op {
            filled_from.entry(Arc::as_ptr(from) as usize).or_default().push(n);
            if from.given_up() {
                open.push(from.clone());
            }
        }
        if op.target().given_up() {
            open.push(op.target().clone());
        }
    }
    while let Some(texture) = open.pop() {
        for n in filled_from.remove(&(Arc::as_ptr(&texture) as usize)).unwrap_or_default() {
            let into = ops[n].target();
            if !into.given_up() {
                into.give_up();
                lost(Loss::GivenUp, || format!("{}: its source was never sent", ops[n].said()));
                open.push(into.clone());
            }
        }
    }
    let (given_up, kept): (Vec<_>, Vec<_>) = ops.into_iter().enumerate().partition(|(_, op)| op.target().given_up());
    given_up.iter().for_each(|(_, op)| op.give_up());
    kept
}

/// A drain did not send `ops`, `why` for the textures `at_fault`: what is to be tried again. A texture refused in [`crate::texevents::REFUSALS`] frames is given up, a named fault.
pub(crate) fn refused(ops: Vec<Numbered>, at_fault: &BTreeSet<usize>, why: &str) -> Vec<Numbered> {
    let mut counted = BTreeSet::new();
    for (_, op) in &ops {
        let texture = Arc::as_ptr(op.target()) as usize;
        if at_fault.contains(&texture) && counted.insert(texture) && op.target().refuse() {
            lost(Loss::GivenUp, || format!("{}: {why}", op.said()));
        }
    }
    let (given_up, again): (Vec<_>, Vec<_>) = ops.into_iter().partition(|(_, op)| op.target().given_up());
    given_up.iter().for_each(|(_, op)| op.give_up());
    again
}

/// A drain took `ops` and did not send them: the next one takes them again, ahead of what was queued since, in their order.
pub(crate) fn requeue(mut ops: Vec<Numbered>) {
    if ops.is_empty() {
        return;
    }
    ops.sort_by_key(|op| op.0);
    lost_n(Loss::WorkRetried, ops.len() as u64, || format!("first of them: {}", ops[0].1.said()));
    let mut ops: Vec<Op> = ops.into_iter().map(|(_, op)| op).collect();
    let mut queued = OPS.lock().unwrap_or_else(|e| e.into_inner());
    ops.append(&mut queued);
    *queued = ops;
}
