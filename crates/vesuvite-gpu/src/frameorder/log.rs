//! What one list recorded, in order.

use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::{CardWork, CopyEnd};

use super::touch::{Touch, Unknown};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProgramStage {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    pub(crate) name: Option<String>,
}

/// A pipeline as the file names it, once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Program {
    pub(crate) id: u64,
    pub(crate) name: String,
    pub(crate) stages: Vec<ProgramStage>,
}

/// One operation of the title: what it asked for, whatever the layer makes of it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Op {
    pub(crate) kind: &'static str,
    pub(crate) program: Option<Arc<Program>>,
    /// The launch size or the draw's arguments; for an indirect one its kind, stride and count.
    pub(crate) args: Vec<u32>,
    pub(crate) indirect: bool,
    pub(crate) touches: Vec<Touch>,
    pub(crate) unknown: Vec<Unknown>,
    /// Hash of its root constants and fixed state.
    pub(crate) constants: u64,
}

/// A command the backend recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Work {
    pub(crate) work: CardWork,
    /// The place among the list's stretches of card time it lies in.
    pub(crate) stretch: u32,
}

#[derive(Clone, Debug)]
pub(crate) enum Entry {
    Op(Op),
    Work(Work),
    /// The title's barrier call, by the resources it names.
    Barrier(Vec<Touch>),
    /// A barrier someone asked for: the next barrier command holds it, alone or merged. `own`: the backend itself asked.
    Asked { who: &'static str, own: bool, all_commands: bool },
    /// What the next command copies, by the host's names.
    Copies(CopyEnd, CopyEnd),
    /// A memory value written or waited for: which, where and its value.
    Value(&'static str, u64, u64),
}

#[derive(Debug, Default)]
pub(crate) struct Log {
    pub(crate) entries: Vec<Entry>,
}

/// A list's log, none while nothing is recorded; a list made during the recording has one from its first command.
pub(crate) struct LogSlot(Mutex<Option<Box<Log>>>);

impl Default for LogSlot {
    fn default() -> Self {
        Self(Mutex::new(super::on().then(Box::default)))
    }
}

impl LogSlot {
    fn slot(&self) -> std::sync::MutexGuard<'_, Option<Box<Log>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list begins anew.
    pub(crate) fn begin(&self, on: bool) {
        *self.slot() = on.then(Box::default);
    }

    /// Dropped for a list that began before the recording, whose log would lack its first part.
    pub(crate) fn add(&self, entry: Entry) {
        if let Some(log) = self.slot().as_mut() {
            log.entries.push(entry);
        }
    }

    pub(crate) fn take(&self) -> Option<Box<Log>> {
        self.slot().take()
    }
}
