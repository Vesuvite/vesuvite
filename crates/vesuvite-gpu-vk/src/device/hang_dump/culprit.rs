//! Names the operation a hung queue is stuck in from its checkpoint markers.
//! A marker is recorded before its operation, so `BOTTOM_OF_PIPE = M` says that everything before `M` finished and the operation of `M` did not.

use std::fmt;

use crate::diag::{BoundSnap, OpKind};

/// Ids one search may visit; markers of parallel lists interleave, so a list's own markers are sparse.
const MAX_SCAN: u32 = 1 << 16;
const MAX_CANDIDATES: usize = 16;
const OPS: [OpKind; 8] = [
    OpKind::Draw,
    OpKind::DrawIndexed,
    OpKind::Dispatch,
    OpKind::DispatchMesh,
    OpKind::ExecIndirect,
    OpKind::IndirectDirect,
    OpKind::BuildAs,
    OpKind::DepthPlane,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Marker {
    pub id: u32,
    pub cmd: u64,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Begin,
    End,
    Op(OpKind),
    /// A name given to what follows, which proves nothing about it having been issued.
    Label,
}

impl Marker {
    fn kind(&self) -> Kind {
        if self.label.starts_with("cmd_begin(") {
            Kind::Begin
        } else if self.label.starts_with("cmd_end(") {
            Kind::End
        } else if let Some(&op) = OPS.iter().find(|&&op| BoundSnap::op_label(op) == self.label) {
            Kind::Op(op)
        } else {
            Kind::Label
        }
    }
}

/// The newest checkpoint of each pipeline end of one queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Window {
    pub queue: &'static str,
    pub bottom: Option<u32>,
    pub top: Option<u32>,
    /// The queue was locked, so its checkpoints were not read.
    pub busy: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Candidate {
    pub queue: &'static str,
    pub marker: Marker,
    /// The name recorded between the previous operation of the list and this one.
    pub shader: Option<String>,
}

impl fmt::Display for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shader = self.shader.as_deref().unwrap_or("<no shader label>");
        write!(f, "{}:{} `{}` of {shader} in cmd {:#x}", self.queue, self.marker.id, self.marker.label, self.marker.cmd)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Verdict {
    pub candidates: Vec<Candidate>,
    /// Why the candidates are not one certain culprit; empty when they are.
    pub doubts: Vec<String>,
    /// Shader names the front end read whose operation was never issued.
    pub not_started: Vec<String>,
}

impl Verdict {
    pub fn certain(&self) -> bool {
        self.doubts.is_empty() && self.candidates.len() == 1
    }

    fn doubt(&mut self, why: impl Into<String>) {
        let why = why.into();
        if !self.doubts.contains(&why) {
            self.doubts.push(why);
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list: Vec<String> = self.candidates.iter().map(ToString::to_string).collect();
        match list.as_slice() {
            [] => write!(f, "UNKNOWN")?,
            [one] if self.certain() => write!(f, "SUSPECT {one}")?,
            _ => write!(f, "AMBIGUOUS, candidates: {}", list.join("; "))?,
        }
        if !self.doubts.is_empty() {
            write!(f, " ({})", self.doubts.join("; "))?;
        }
        if !self.not_started.is_empty() {
            write!(f, " [named but not started: {}]", self.not_started.join(", "))?;
        }
        Ok(())
    }
}

type Lookup<'a> = &'a dyn Fn(u32) -> Option<Marker>;

/// The markers of `from`'s own recording that follow it, up to its end marker.
fn rest_of_list(from: &Marker, last_id: u32, at: Lookup<'_>) -> Vec<Marker> {
    let end = last_id.min(from.id.saturating_add(MAX_SCAN));
    let mut out = Vec::new();
    for m in (from.id.saturating_add(1)..=end).filter_map(at).filter(|m| m.cmd == from.cmd) {
        match m.kind() {
            Kind::Begin => break,
            Kind::End => {
                out.push(m);
                break;
            }
            Kind::Op(_) | Kind::Label => out.push(m),
        }
    }
    out
}

/// The markers of `to`'s own recording that precede it, oldest first.
fn start_of_list(to: &Marker, at: Lookup<'_>) -> Vec<Marker> {
    let mut out = Vec::new();
    if to.kind() == Kind::Begin {
        return out;
    }
    for m in (to.id.saturating_sub(MAX_SCAN).max(1)..to.id).rev().filter_map(at).filter(|m| m.cmd == to.cmd) {
        let begin = m.kind() == Kind::Begin;
        out.push(m);
        if begin {
            break;
        }
    }
    out.reverse();
    out
}

fn shader_of(op: &Marker, at: Lookup<'_>) -> Option<String> {
    start_of_list(op, at).pop().filter(|m| m.kind() == Kind::Label).map(|m| m.label)
}

fn judge_window(w: Window, last_id: u32, at: Lookup<'_>, v: &mut Verdict) {
    let known = |id: Option<u32>| id.filter(|&id| id != 0).and_then(at);
    let (bottom, top) = (known(w.bottom), known(w.top));
    for (name, id, found) in [("BOTTOM", w.bottom, &bottom), ("TOP", w.top, &top)] {
        match id {
            None | Some(0) => v.doubt(format!("{} queue has no {name} marker", w.queue)),
            Some(id) if found.is_none() => v.doubt(format!("{} {name} marker {id} is no longer in the ring", w.queue)),
            Some(_) => {}
        }
    }
    if let (Some(b), Some(t)) = (&bottom, &top)
        && b == t
        && b.kind() == Kind::End
    {
        return;
    }
    let mut span: Vec<Marker> = Vec::new();
    match (&bottom, &top) {
        (None, None) => return,
        (Some(b), None) => {
            span.push(b.clone());
            span.extend(rest_of_list(b, last_id, at));
        }
        (None, Some(t)) => {
            span = start_of_list(t, at);
            span.push(t.clone());
        }
        (Some(b), Some(t)) => {
            let rest = rest_of_list(b, last_id, at);
            span.push(b.clone());
            if let Some(end) = rest.iter().position(|m| m == t) {
                span.extend(rest.into_iter().take(end + 1));
            } else if b.id != t.id {
                v.doubt(format!("{} BOTTOM and TOP are in different command lists; lists between them are not known", w.queue));
                span.extend(rest);
                span.extend(start_of_list(t, at));
                span.push(t.clone());
            }
        }
    }
    let ops: Vec<&Marker> = span.iter().filter(|m| matches!(m.kind(), Kind::Op(_))).collect();
    if let Some(b) = &bottom
        && !matches!(b.kind(), Kind::Op(_))
    {
        v.doubt(format!("{} BOTTOM marker `{}` is not an operation; work without a marker may follow it", w.queue, b.label));
    }
    if ops.is_empty() {
        v.doubt(format!("{} queue recorded no operation marker in the unfinished range", w.queue));
    }
    if ops.len() > 1 {
        v.doubt(format!("{} unfinished operations on the {} queue", ops.len(), w.queue));
    }
    for op in &ops {
        match op.kind() {
            Kind::Op(OpKind::ExecIndirect) => v.doubt("an indirect operation shares its marker with the dispatch that clamps its arguments"),
            Kind::Op(OpKind::IndirectDirect) => v.doubt("an indirect operation holds several dispatches under one marker"),
            Kind::Op(OpKind::Draw | OpKind::DrawIndexed | OpKind::DispatchMesh | OpKind::DepthPlane) => {
                v.doubt("work in a render pass overlaps, so its markers do not order it");
            }
            _ => {}
        }
    }
    let skipped = ops.len().saturating_sub(MAX_CANDIDATES);
    if skipped > 0 {
        v.doubt(format!("{skipped} later candidates are not listed"));
    }
    v.candidates.extend(ops.into_iter().take(MAX_CANDIDATES).map(|op| Candidate {
        queue: w.queue,
        shader: shader_of(op, at),
        marker: op.clone(),
    }));
    if let Some(t) = top.filter(|t| t.kind() == Kind::Label) {
        v.not_started.push(format!("{} `{}`", t.id, t.label));
    }
}

/// `host` is the marker a transfer write left behind, the only evidence of a device without checkpoints.
pub(super) fn judge(windows: &[Window], host: u32, last_id: u32, at: Lookup<'_>) -> Verdict {
    let mut v = Verdict::default();
    for w in windows.iter().filter(|w| w.busy) {
        v.doubt(format!("{} queue was busy, its checkpoints are unread", w.queue));
    }
    for &w in windows.iter().filter(|w| w.bottom.is_some() || w.top.is_some()) {
        judge_window(w, last_id, at, &mut v);
    }
    if windows.iter().all(|w| w.bottom.is_none() && w.top.is_none()) {
        v.doubt("no queue checkpoints");
        if let Some(m) = Some(host).filter(|&id| id != 0).and_then(at) {
            v.doubt("the host marker is a transfer write, which waits for no shader");
            let mut span = start_of_list(&m, at);
            span.push(m.clone());
            span.extend(rest_of_list(&m, last_id, at).into_iter().take(2));
            let ops: Vec<Marker> = span.into_iter().filter(|m| matches!(m.kind(), Kind::Op(_))).collect();
            let from = ops.len().saturating_sub(MAX_CANDIDATES);
            v.candidates.extend(ops.into_iter().skip(from).map(|op| Candidate { queue: "host", shader: shader_of(&op, at), marker: op }));
        }
    }
    if v.candidates.len() > 1 {
        v.doubt("several candidates");
    }
    v
}

#[cfg(test)]
#[path = "culprit_tests.rs"]
mod tests;
