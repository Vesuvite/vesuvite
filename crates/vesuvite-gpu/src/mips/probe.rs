#[allow(unused_imports)]
use super::*;

/// What a handle's record says.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HandleSeen {
    pub(crate) kind: &'static str,
    /// The title's texinfo or texture object, and its name's path hash and index.
    pub(crate) texinfo: usize,
    pub(crate) content: Option<Content>,
    pub(crate) bytes: u64,
    /// The first level the title last asked for, and the first shown.
    pub(crate) asked: u32,
    pub(crate) shown: Option<u32>,
    /// Changes not complete, and their buffers still to land.
    pub(crate) changes: usize,
    pub(crate) open: u32,
}

/// The record of `handle`, counting nothing; `None`: released or never handed out.
pub(crate) fn handle_seen(handle: u64) -> Option<HandleSeen> {
    with_mips(|m| {
        let r = record(m, handle).ok()?;
        Some(HandleSeen {
            kind: match (&r.loaded, r.range.kind) {
                (Some(_), _) => "loaded",
                (None, Kind::Whole) => "whole",
                (None, Kind::InPlace) => "in_place",
            },
            texinfo: r.range.texinfo,
            content: r.range.content,
            bytes: r.range.size,
            asked: r.target,
            shown: r.shown.as_ref().map(|s| s.0),
            changes: r.changes.len(),
            open: r.changes.iter().map(|c| c.open).sum(),
        })
    })
}
