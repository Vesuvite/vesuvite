//! Copies of title memory that run on the card where they are recorded in a list: what they read is what the card has there then, whoever wrote it.

use super::*;
use crate::askwhy::{Ask, Who};
use crate::barriers::{Wait, wait};

/// `len` bytes of title memory at `from` go to the buffer and offset `into`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardFill {
    pub(crate) into: (BufferId, u64),
    pub(crate) from: u64,
    pub(crate) len: u64,
}

impl HostList {
    /// Records `fills`, all of them behind the GPU work before and ahead of all that follows: two barriers, however many they are. Why not, if one could not be recorded: then none is.
    pub(crate) fn fills_on_card(&self, fills: &[CardFill]) -> Result<(), &'static str> {
        let Some(backend) = crate::backend::backend() else {
            return Err("no backend");
        };
        let mut sources = Vec::with_capacity(fills.len());
        for fill in fills {
            let Some(shadow) = crate::shadow::find(fill.from, fill.len) else {
                return Err("no host copy of the source");
            };
            if shadow.left(fill.from) < fill.len {
                return Err("the source reaches past its host copy");
            }
            sources.push(shadow);
        }
        if fills.is_empty() {
            return Ok(());
        }
        let rec = self.recording();
        for (fill, shadow) in fills.iter().zip(&sources) {
            shadow.refresh(self, fill.from, fill.len, Ask::sized(Who::CopySource, fill.len));
            #[cfg(feature = "diagnostics")]
            crate::copystat::l0_note_gpu_read(self.id(), fill.from, fill.len);
        }
        wait(self, Wait::CopyBefore);
        for (fill, shadow) in fills.iter().zip(&sources) {
            backend.cmd_copy_buffer_region(rec.cmd(), fill.into.0, fill.into.1, shadow.buffer, shadow.offset(fill.from), fill.len);
        }
        wait(self, Wait::CopyAfter);
        Ok(())
    }
}
