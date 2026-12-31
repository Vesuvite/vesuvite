//! Opt-in record of which pass created each IR value and which value each emitted word came from.
use super::ir::ValueId;
use std::cell::RefCell;

thread_local! {
    static BIRTHS: RefCell<Option<Births>> = const { RefCell::new(None) };
}

#[derive(Clone)]
pub(in crate::v2) struct Births {
    /// Creating pass per arena index; `None` for a value the lift made.
    born: Vec<Option<&'static str>>,
    pass: &'static str,
}

impl Births {
    fn settle(&mut self, len: usize) {
        self.born.resize(len, Some(self.pass));
    }
}

/// Records value creation on this thread until dropped; every arena change goes through a pass scope or `compacted`.
pub(in crate::v2) struct Recorder(());

impl Recorder {
    /// Start over an arena whose `len` values all come from the lift.
    pub fn start(len: usize) -> Self {
        BIRTHS.with_borrow_mut(|b| *b = Some(Births { born: vec![None; len], pass: "unscoped" }));
        Self(())
    }

    pub fn finish(self, len: usize) -> Vec<Option<&'static str>> {
        BIRTHS.with_borrow_mut(|b| {
            b.take().map_or_else(Vec::new, |mut b| {
                b.settle(len);
                b.born
            })
        })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        BIRTHS.with_borrow_mut(|b| *b = None);
    }
}

/// Run `f` as `pass`: values it appends to the arena of `t` are born there. Without a recorder it only runs `f`.
pub(in crate::v2) fn during<T, R>(
    pass: &'static str,
    t: &mut T,
    len: impl Fn(&T) -> usize,
    f: impl FnOnce(&mut T) -> R,
) -> R {
    let outer = enter(pass, len(t));
    let r = f(t);
    if let Some(outer) = outer {
        leave(outer, len(t));
    }
    r
}

/// Open a pass scope over an arena of `len` values; pass the result to [`leave`].
pub(in crate::v2) fn enter(pass: &'static str, len: usize) -> Option<&'static str> {
    BIRTHS.with_borrow_mut(|b| {
        let b = b.as_mut()?;
        b.settle(len);
        Some(std::mem::replace(&mut b.pass, pass))
    })
}

pub(in crate::v2) fn leave(outer: &'static str, len: usize) {
    BIRTHS.with_borrow_mut(|b| {
        if let Some(b) = b {
            b.settle(len);
            b.pass = outer;
        }
    });
}

/// The record so far, to return to with [`rewind`] when an attempt on a copy of the arena is given up.
pub(in crate::v2) fn mark() -> Option<Births> {
    BIRTHS.with_borrow(Clone::clone)
}

pub(in crate::v2) fn rewind(to: Option<Births>) {
    BIRTHS.with_borrow_mut(|b| *b = to);
}

/// The arena kept exactly the values whose `index` is not `u32::MAX`, in order.
pub(in crate::v2) fn compacted(index: &[u32]) {
    BIRTHS.with_borrow_mut(|b| {
        if let Some(b) = b {
            b.settle(index.len());
            let mut at = index.iter();
            b.born.retain(|_| at.next().is_some_and(|&n| n != u32::MAX));
        }
    });
}

/// What the emitter was lowering when it wrote a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Value(ValueId),
    /// Labels, merges, branches and returns.
    Control,
    /// Entry setup written before the first value.
    Prologue,
}

/// The words of a finished module each [`Mark`] starts at; words of the entry function before the first mark have none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmitOrigins {
    pub marks: Vec<(u32, Mark)>,
    /// First word of the entry function.
    pub entry_at: u32,
    /// First word of the shared helper functions.
    pub helpers_at: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn births_follow_appends_truncation_and_compaction() {
        let rec = Recorder::start(2);
        let mut arena = vec![0u8; 2];
        during("a", &mut arena, Vec::len, |v| {
            v.extend([1, 1, 1]);
            v.truncate(3);
            compacted(&[0, u32::MAX, 1]);
            v.remove(1);
            during("b", v, Vec::len, |v| v.push(2));
            v.push(1);
        });
        assert_eq!(rec.finish(arena.len()), [None, Some("a"), Some("b"), Some("a")]);
        during("c", &mut arena, Vec::len, |v| v.push(3));
        assert_eq!(Recorder::start(1).finish(1), [None], "a finished recorder leaves nothing behind");
    }

    #[test]
    fn a_dropped_recorder_stops_recording() {
        drop(Recorder::start(4));
        assert_eq!(enter("p", 4), None);
    }
}
